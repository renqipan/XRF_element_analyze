"""Read-only report audit: python scripts/audit_batch_results.py XRF_Analyze_results.

Checks every completed sample in a batch. This validates file consistency and
quantitative gating, not the correctness of an unknown sample's composition.
"""
from pathlib import Path
import hashlib
import json
import re
import sys
import numpy as np
import pandas as pd
from xrf_analyzer.batch import DENSITY_TEXT_FORMAT, _density_values, format_density_summary, format_max_spectrum_comparison
from xrf_analyzer.element_prior import LANTHANIDE_Z, NOBLE_GAS_REPORTING_Z, NOBLE_GAS_Z, supported_for_reporting
from xrf_analyzer.quantification import CONDITIONAL_AREA_STATUS, VALID_DENSITY_STATUSES


def same_value(a, b):
    missing=lambda value:pd.isna(value) or (isinstance(value,str) and value=='')
    if missing(a) and missing(b):
        return True
    if isinstance(a, (float, int, np.number)) and isinstance(b, (float, int, np.number)):
        return bool(np.isclose(a, b, rtol=1e-11, atol=1e-12))
    return str(a) == str(b)


def _legacy_density_summary(samples, records, include_errors):
    """Rebuild archived five- and six-line reports for exact comparison."""
    lines = []
    for sample in samples:
        ratios, errors, references = [], [], set()
        filename = sample['Spectrum_File']
        for row in records:
            if row['Spectrum_File'] != filename or not row.get('Element'):
                continue
            mean, error, _ = _density_values(row)
            if error.startswith('± '):
                error = error[2:]
            if mean != '暂不可估计' and row.get('Reference_Element'):
                references.add(str(row['Reference_Element']))
            status = '' if row['Element_Status'] == 'supported' else '（待定）'
            ratios.append(f"{row['Element']}{status}={mean}")
            errors.append(f"{row['Element']} {mean} (+- {error})")
        failed = sample['Fit_Status'] != 'success'
        identity = '无法判定' if failed else '无'
        density = '无法判定（分析失败）' if failed else '无'
        prefix = f'（{next(iter(references))}=1.0）' if len(references) == 1 else ''
        lines.extend([
            '文件名：'+' '.join(filename.splitlines()),
            '确定存在的元素：'+(sample.get('Supported_Elements', '').replace(',', ', ') or identity),
            '可能存在的元素：'+(sample.get('Possible_Elements', '').replace(',', ', ') or identity),
            '报告元素的相对质量面密度比值'+prefix+'：'+('；'.join(ratios) or density),
        ])
        if include_errors:
            lines.append('报告元素的相对质量面密度比值误差（1σ）：'+('；'.join(errors) or density))
        lines.append('')
    return '\n'.join(lines)+'\n' if lines else ''


def _table_cells(report):
    """Ignore column padding when checking tables with the previous status label."""
    rows = []
    for line in report.splitlines():
        cells = re.split(r' {2,}', line) if not line.startswith('文件名：') else [line]
        if len(cells) == 5:
            if cells[1] == '待定（弱峰）':
                cells[1] = '待定'
            if all(set(cell) == {'-'} for cell in cells):
                cells = ['-'] * 5
        rows.append(cells)
    return rows


def main(root):
    out = Path(root)
    manifest = json.loads((out/'batch_manifest.json').read_text())
    samples = pd.read_csv(out/'batch_summary.txt', sep='\t', encoding='utf-8-sig').fillna('')
    detail=json.loads((out/'density_details.json').read_text())
    aggregate=pd.DataFrame(detail['records'],columns=detail['columns'])
    actual = (out/'relative_areal_density_all.txt').read_text(encoding='utf-8-sig')
    text_format = manifest.get('text_format', '')
    has_old_tables = text_format == 'UTF-8 BOM; one five-column table per spectrum'
    has_percent_column = has_old_tables or text_format == 'UTF-8 BOM; element lists and a five-column table per spectrum'
    has_unsorted_four_columns = text_format == 'UTF-8 BOM; element lists and a four-column table per spectrum'
    current_format = text_format == DENSITY_TEXT_FORMAT
    has_tables = current_format or has_percent_column or has_unsorted_four_columns
    has_uncertainties = 'five content lines' in text_format
    has_confirmed_lines = has_uncertainties or 'four content lines' in text_format
    if has_tables:
        expected = format_density_summary(manifest['samples'], detail['records'],
                                          include_relative_error=has_percent_column, sort_by_ratio=current_format)
        if has_old_tables:
            expected = ''.join(line for line in expected.splitlines(keepends=True)
                               if not line.startswith(('确定存在的元素：', '其他可能存在的元素：')))
        if has_old_tables and '待定（弱峰）' in actual:
            assert _table_cells(actual) == _table_cells(expected)
        else:
            assert actual == expected
    else:
        if has_confirmed_lines:
            assert actual == _legacy_density_summary(manifest['samples'], detail['records'], has_uncertainties)
        block_size = 6 if has_uncertainties else 5 if has_confirmed_lines else 4
        lines = actual.splitlines()
        assert len(lines) == block_size*len(samples)
        assert all(line=='' for line in lines[block_size-1::block_size])
    if comparison_file := manifest.get('max_spectrum_comparison_txt'):
        actual_comparison = (out/comparison_file).read_text(encoding='utf-8-sig')
        assert actual_comparison == format_max_spectrum_comparison(manifest['samples'], detail['records'])
    errors, records = [], []
    for _, sample in samples.iterrows():
        name = sample.Spectrum_File
        destination = out/sample.Sample_Output_Directory
        summary = json.loads((destination/'fit_summary.json').read_text())
        sample_rows = aggregate.loc[aggregate.Spectrum_File == name]
        local = []
        def check(condition, message):
            if not condition:
                local.append(message)
        check(len(sample_rows)>0, 'Sample missing from aggregate TXT')
        check(summary['fit_status']==sample.Fit_Status, 'Fit status disagrees with sample summary')
        if sample.Fit_Status != 'success':
            check(sample_rows.Element.isna().all(), 'Failed sample has aggregate element rows')
            check(sample_rows.Relative_to_Reference.isna().all(), 'Failed sample has ratios')
            records.append({'sample':name, 'fit_status':sample.Fit_Status, 'errors':local})
            errors.extend(name+': '+message for message in local)
            continue
        spec = pd.read_csv(destination/'fit_spectrum.csv')
        components = pd.read_csv(destination/'fit_components.csv')
        candidates = pd.read_csv(destination/'element_candidates.csv')
        density = pd.read_csv(destination/'relative_areal_density.csv')
        check(np.isfinite(spec.to_numpy()).all(), 'Nonfinite spectrum model or residual values')
        count_cols = ['observed_counts','model_total_counts','background_counts',
                      'scatter_or_artifact_counts','element_total_counts']
        check((spec[count_cols].to_numpy()>=0).all(), 'Negative model component or counts')
        model_error = np.max(abs(spec.model_total_counts-(spec.background_counts+
                             spec.scatter_or_artifact_counts+spec.element_total_counts)))
        check(np.allclose(spec.model_total_counts, spec.background_counts+
                          spec.scatter_or_artifact_counts+spec.element_total_counts,
                          rtol=1e-11, atol=1e-9), 'Model total != background+scatter+elements')
        check(np.allclose(spec.energy_keV,components.energy_keV), 'Energy coordinates differ')
        check((components.drop(columns=['energy_keV']).to_numpy()>=0).all(), 'Negative elemental component')
        check(np.allclose(spec.element_total_counts,components.drop(columns=['energy_keV']).sum(axis=1),
                          rtol=1e-11,atol=1e-9),'Element total != sum of exported element components')
        supported = set(candidates.loc[supported_for_reporting(candidates), 'Element'])
        possible = set(summary['elements_need_confirmation'])
        if 'Reportable' in candidates:
            reportable = set(candidates.loc[candidates.Reportable, 'Element'])
            check(possible <= reportable, 'Suppressed candidates leaked into possible-elements report')
            noble_gas_group = (NOBLE_GAS_REPORTING_Z if summary.get('element_prior', {}).get('rhenium_uses_noble_gas_reporting')
                               else NOBLE_GAS_Z)
            for parameter, group in (('lanthanide_reporting', candidates.Z.isin(LANTHANIDE_Z)),
                                     ('noble_gas_reporting', candidates.Z.isin(noble_gas_group))):
                setting = summary['parameters'].get(parameter)
                symbols = set(candidates.loc[group, 'Element'])
                if isinstance(setting, bool) or setting == 'supported-only':
                    check(not possible & symbols, 'Unconfirmed element was reported under '+parameter)
                if setting is False:
                    check(not symbols, 'Disabled element was included as a candidate under '+parameter)
        includes_pending = summary.get('candidate_reporting', {}).get('reported_pending_elements_included_in_quantification')
        expected_elements = supported | possible if includes_pending else supported
        check(set(density.Element)==expected_elements, 'Density table disagrees with reported elements')
        check(set(sample_rows.Element.dropna())==expected_elements, 'Aggregate disagrees with reported elements')
        check(set(filter(None,sample.Supported_Elements.split(',')))==supported,
              'Supported elements in sample TXT do not match candidate statuses')
        check(set(filter(None,sample.Possible_Elements.split(',')))==possible,
              'Possible elements in sample TXT disagree with JSON')
        numeric = density.loc[density.Relative_to_Reference.notna()]
        check(numeric.Quantification_Status.isin(VALID_DENSITY_STATUSES).all(), 'Invalid quantitative status has numeric ratio')
        weak = numeric.loc[numeric.Quantification_Status.eq(CONDITIONAL_AREA_STATUS)]
        check(weak.Element_Status.eq('tentative').all() and np.isfinite(weak.Uncertainty_percent).all(),
              'Conditional weak-peak ratio lacks tentative identity or a finite uncertainty')
        check((numeric.Relative_to_Reference>0).all(), 'Reported numeric ratio is nonpositive')
        if includes_pending:
            check(numeric.loc[numeric.Element.isin(possible), 'Quality_Flags']
                  .str.contains('conditional_on_pending_element_identity').all(),
                  'Pending ratio lacks a conditional identity flag')
        else:
            check(not set(numeric.Element)&possible, 'Legacy density contains a pending ratio')
        if summary.get('quantification_method')=='local-peaks' and len(numeric):
            check(np.allclose(numeric.q_Area,numeric.Area_Counts/numeric.Sensitivity_Sum,
                              rtol=1e-10,atol=1e-12),'Primary-area density does not equal A/S')
            check(numeric.Quantification_Method.eq('local-peaks').all(),'Numeric ratios have the wrong measurement method')
            reference = summary['reference']['Element']
            denoms = numeric.loc[numeric.Element.eq(reference), 'q_Area']
            check(len(denoms)==1 and np.allclose(numeric.Relative_to_Reference, numeric.q_Area/denoms.iloc[0]),
                  'Numeric ratios do not match measured areas over the reference')
            local_fit=pd.read_csv(destination/'quantification_fit.csv')
            check(np.allclose(local_fit.model_counts,local_fit.background_counts+local_fit.primary_counts+local_fit.nuisance_counts,
                              rtol=1e-10,atol=1e-9),'Local model components do not sum to total')
            check(np.isfinite(local_fit.to_numpy()[:,1:].astype(float)).all(),'Nonfinite local measurement model')
        if len(numeric):
            check(np.isclose(numeric.Fraction_among_Reported_Elements.sum(),1.), 'Reported fractions do not sum to 1')
            if (has_tables or has_confirmed_lines) and summary['parameters'].get('reference_element') is None:
                check(numeric.Relative_to_Reference.max()==1., 'Largest automatic ratio is not 1.0')
            if current_format or has_unsorted_four_columns:
                reference_rows = numeric.loc[numeric.Element.eq(summary['reference']['Element'])]
                check(len(reference_rows) == 1, 'Expected one normalization reference')
                if len(reference_rows) == 1:
                    ref = reference_rows.iloc[0]
                    scale = ref.q_Area if ref.Quantification_Method == 'local-peaks' else ref.q_Fit
                    sigma = ref.q_Std/scale if (np.isfinite(scale) and scale > 0. and
                                              np.isfinite(ref.q_Std) and ref.q_Std > 0.) else np.nan
                    check(ref.Relative_to_Reference == 1. and np.isclose(ref.Uncertainty_percent/100., sigma, equal_nan=True),
                          'Reference error differs from its own normalized standard error')
        if not summary['quantitative_interpretation_valid']:
            check(density.Relative_to_Reference.isna().all(), 'Invalid quantitative sample has numeric ratios')
        for _, row in density.iterrows():
            matching = sample_rows.loc[sample_rows.Element==row.Element]
            check(len(matching)==1,'TXT row count differs for '+row.Element)
            if len(matching)==1:
                for col in density.columns:
                    check(same_value(row[col],matching.iloc[0][col]),'Detailed JSON differs: '+row.Element+'.'+col)
        hash_expected = summary['input_files']['sample_spectrum']['sha256']
        check(sample_rows.Spectrum_SHA256.eq(hash_expected).all(), 'Aggregate source hash differs')
        image = out/sample.Spectrum_Fit_Image
        check(image.is_file(), 'Root spectrum-fit image is missing')
        if image.is_file():
            check(hashlib.sha256(image.read_bytes()).digest()==hashlib.sha256((destination/(Path(name).stem+'_elements.png')).read_bytes()).digest(),
                  'Root fit image differs from sample image')
        errors.extend(name+': '+message for message in local)
        records.append({'sample':name,'channels':len(spec),'supported':sorted(supported),
                        'possible':sorted(possible),'numeric_ratio_count':len(numeric),
                        'max_model_sum_error':float(model_error),'errors':local})
    print(json.dumps({'batch_completed':manifest['completed'],'manifest_processed':manifest['processed_samples'],
                      'audited_samples':len(records),'aggregate_rows':len(aggregate),
                      'errors':errors,'samples':records},ensure_ascii=False,indent=2))
    return int(bool(errors))


if __name__=='__main__':
    raise SystemExit(main(sys.argv[1] if len(sys.argv)>1 else 'XRF_Analyze_results'))
