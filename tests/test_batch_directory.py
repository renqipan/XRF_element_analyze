import json
import os
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from xrf_analyzer.batch import discover_spectra, format_max_spectrum_comparison, main, run_batch

ROOT = Path(__file__).resolve().parents[1]


def read_details(out):
    data=json.loads((out/'density_details.json').read_text())
    return pd.DataFrame(data['records'],columns=data['columns'])



def test_directory_batch_spaces_case_collisions_and_failure_continuation(synthetic, tmp_path):
    spectrum, calibration, sensitivity, cfg, _, _ = synthetic({'Fe': 600.})
    cfg.elements = ('Fe',)
    source = tmp_path/'input spectra'
    source.mkdir()
    (source/'same.csv').write_bytes(spectrum.read_bytes())
    (source/'sample space.CSV').write_bytes(spectrum.read_bytes())
    counts = pd.read_csv(spectrum).counts.astype(int)
    mca = '<<PMCA SPECTRUM>>\nLIVE_TIME - 30\n<<DATA>>\n'+'\n'.join(map(str, counts))+'\n<<END>>\nMCAC=%d;\n' % len(counts)
    (source/'same.MCA').write_text(mca)
    (source/'00 bad.csv').write_text('counts\n-1\n')
    (source/'ignored.txt').write_text('not a sample')
    output = tmp_path/'results'
    manifest = run_batch(source, output, calibration, sensitivity, cfg)
    assert manifest['completed'] and manifest['sample_count'] == 4 and manifest['failures'] == 1
    assert manifest['successful_samples'] == 3
    summary = pd.read_csv(output/'batch_summary.txt', sep='\t')
    assert len(summary) == 4
    assert summary.loc[summary.Spectrum_File == '00 bad.csv', 'Fit_Status'].iloc[0] == 'failed'
    for name in ['same.csv', 'same.MCA', 'sample space.CSV']:
        image=output/(Path(name).stem+'_elements.png') if name=='sample space.CSV' else output/('elements_'+Path(name).suffix[1:].lower())/(Path(name).stem+'_elements.png')
        assert image.is_file()
        assert (output/'spectra'/name/'relative_areal_density.csv').is_file()
    aggregate = read_details(output)
    valid = aggregate.loc[aggregate.Record_Type == 'supported_element']
    assert set(valid.Element_Status) == {'supported'}
    assert set(valid.Spectrum_File) == {'same.csv', 'same.MCA', 'sample space.CSV'}
    assert valid.Relative_to_Reference.notna().all()
    assert np.allclose(valid.Relative_to_Reference, 1.)
    failure = aggregate.loc[aggregate.Record_Type == 'failed'].iloc[0]
    assert pd.isna(failure.Element) and pd.isna(failure.Relative_to_Reference)
    assert pd.notna(failure.Failure_Reason)
    assert not (output/'00 bad.csv.spectrum_fit.png').exists()
    saved = json.loads((output/'batch_manifest.json').read_text())
    assert saved['failures'] == 1 and saved['parameters']['tube_voltage_kv'] is None
    assert saved['aggregate_density_txt'] == 'relative_areal_density_all.txt'
    assert saved['max_spectrum_comparison_txt'] == 'compare_max_spectrums.txt'
    comparison = output/'compare_max_spectrums.txt'
    assert comparison.read_bytes().startswith(b'\xef\xbb\xbf')
    comparison_text = comparison.read_text(encoding='utf-8-sig')
    assert '|' not in comparison_text and '\t' not in comparison_text
    comparison_header, _, *comparison_rows = comparison_text.splitlines()
    assert comparison_header.split() == ['文件名', '最大质量元素', '质量相对值']
    batch_max = valid.q_Area.max()
    assert [line.rsplit(maxsplit=2) for line in comparison_rows] == [
        ['00 bad.csv', '—', '暂不可估计'],
        *([row.Spectrum_File, 'Fe', f'{row.q_Area / batch_max:.3f}'] for row in valid.itertuples()),
    ]
    assert (output/'relative_areal_density_all.txt').read_bytes().startswith(b'\xef\xbb\xbf')
    assert set(valid.Ratio_Status) == {'available'}
    assert 'Possible_Elements' in aggregate.columns
    text=(output/'relative_areal_density_all.txt').read_text(encoding='utf-8-sig')
    assert text.endswith('\n\n')
    blocks = [block.splitlines() for block in re.split(r'\n\n(?=文件名：)', text.rstrip('\n'))]
    assert len(blocks) == 4
    assert all(len(block) == 7 for block in blocks)
    assert {block[0] for block in blocks} == {'文件名：'+name for name in summary.Spectrum_File}
    assert blocks[0][1:3] == ['确定存在的元素：无法判定', '其他可能存在的元素：无法判定']
    assert all(block[1:3] == ['确定存在的元素：Fe', '其他可能存在的元素：无'] for block in blocks[1:])
    assert all(block[3] == '' for block in blocks)
    assert all(block[4].split() == ['元素', '状态', '质量相对值', '误差', '(1σ)'] for block in blocks)
    assert blocks[0][6].split() == ['—', '分析失败', '—', '—']
    for block in blocks[1:]:
        reference = valid.loc[valid.Spectrum_File == block[0].split('：', 1)[1]].iloc[0]
        *values, error = block[6].split()
        assert values == ['Fe', '确定', '1.0', '±']
        assert float(error) > 0.
        assert float(error) == pytest.approx(reference.q_Std/reference.q_Area, rel=5e-6)
    assert valid.groupby('Spectrum_File').Relative_to_Reference.max().eq(1.).all()
    assert not list(output.glob('*.spectrum_fit.png'))


def test_unsupported_or_unquantifiable_not_replaced_by_zero(synthetic, tmp_path):
    spectrum, calibration, sensitivity, cfg, _, _ = synthetic({'Fe': 600.})
    cfg.elements = ('Fe',)
    cfg.quantification_method = 'global-template'
    cfg.max_deviance_per_dof = .00001
    source = tmp_path/'input'
    source.mkdir()
    (source/'sample_40kv.CSV').write_bytes(spectrum.read_bytes())
    output = tmp_path/'results'
    manifest = run_batch(source, output, calibration, sensitivity, cfg)
    assert manifest['failures'] == 0  # Model mismatch is separate from optimizer failure.
    d = read_details(output)
    assert d.Record_Type.tolist() == ['supported_element']
    assert d.Relative_to_Reference.isna().all()
    assert d.Fraction_among_Reported_Elements.isna().all()
    assert d.Quantification_Status.tolist() == ['global_model_mismatch']
    assert d.Ratio_Status.tolist() == ['unavailable']
    assert d.Ratio_Unavailable_Reason.tolist() == ['global_model_mismatch']
    saved = json.loads((output/'spectra/sample_40kv.CSV/fit_summary.json').read_text())
    assert saved['parameters']['tube_voltage_kv'] is None  # Filename is not acquisition metadata.
    assert not pd.read_csv(output/'batch_summary.txt', sep='\t').Quantitative_Interpretation_Valid.any()
    comparison_rows = (output/'compare_max_spectrums.txt').read_text(encoding='utf-8-sig').splitlines()
    assert comparison_rows[-1].rsplit(maxsplit=2) == ['sample_40kv.CSV', '—', '暂不可估计']


def test_max_spectrum_comparison_normalizes_to_batch_max_without_reference():
    samples = [{'Spectrum_File': name} for name in ('local|test.csv', 'global.mca')]
    local = {'Spectrum_File': 'local|test.csv', 'Quantification_Method': 'local-peaks'}
    global_fit = {'Spectrum_File': 'global.mca', 'Quantification_Method': 'global-template'}
    records = [
        dict(local, Element='Fe', q_Area=10.0, q_Fit=800.0,
             Relative_to_Reference=1.0, Fraction_among_Reported_Elements=0.25),
        dict(local, Element='Cu', Element_Status='tentative', q_Area=30.0, q_Fit=20.0,
             Relative_to_Reference=3.0, Fraction_among_Reported_Elements=0.75),
        dict(local, Element='Zn', q_Area=600.0, Fraction_among_Reported_Elements=None),
        dict(global_fit, Element='Fe', q_Fit=31.3625,
             Relative_to_Reference=None, Fraction_among_Reported_Elements=0.2),
        dict(global_fit, Element='Pb', q_Fit=125.45,
             Relative_to_Reference=None, Fraction_among_Reported_Elements=0.8),
    ]
    rows = format_max_spectrum_comparison(samples, records).splitlines()[2:]
    assert [line.rsplit(maxsplit=2) for line in rows] == [
        [r'local\x7ctest.csv', 'Cu', '0.239'],
        ['global.mca', 'Pb', '1.000'],
    ]


def test_no_supported_rows_still_records_each_sample(synthetic, tmp_path):
    spectrum, calibration, sensitivity, cfg, _, _ = synthetic({}, background=0)
    cfg.elements = ('Fe',)
    source = tmp_path/'input'
    source.mkdir()
    (source/'empty.csv').write_bytes(spectrum.read_bytes())
    out = tmp_path/'output'
    run_batch(source, out, calibration, sensitivity, cfg)
    d = read_details(out)
    assert d.Record_Type.tolist() == ['no_supported_elements']
    assert d.Element.isna().all() and d.Relative_to_Reference.isna().all()
    assert (out/'empty_elements.png').is_file()


@pytest.mark.parametrize('target', [None, 'Cu'])
def test_shell_runs_from_other_directory_and_forwards_options(synthetic, tmp_path, target):
    spectrum, calibration, sensitivity, _, _, _ = synthetic({'Fe': 500.})
    source = tmp_path/'输入 with spaces'
    source.mkdir()
    (source/'a sample.csv').write_bytes(spectrum.read_bytes())
    output = tmp_path/'输出 batch'
    config = tmp_path/'config.json'
    config.write_text(json.dumps({'energy_range': [4, 8], 'elements': ['Fe']}))
    env = os.environ.copy()
    if target is None and Path(sys.prefix).resolve() == (ROOT/'.venv').resolve():
        env.pop('PYTHON_BIN', None)
    else:
        env['PYTHON_BIN'] = sys.executable
    bash = env.get('XRF_TEST_BASH', 'bash')
    result = subprocess.run([bash, (ROOT/'analyze_all_spectrums.sh').as_posix(), '--input-dir', source.as_posix(),
                             '--output-dir', output.as_posix(), '--calibration', calibration.as_posix(),
                             '--sensitivity', sensitivity.as_posix(), '--config', config.as_posix(),
                             '--find_peaks', '[6.4039, 7.058]'] + (['--tube-target', target] if target else []),
                            cwd=str(tmp_path), env=env, encoding='utf-8', capture_output=True)
    assert result.returncode == 0, result.stdout+result.stderr
    s = json.loads((output/'spectra/a sample.csv/fit_summary.json').read_text())
    assert s['parameters']['find_peaks'] == [6.4039, 7.058]
    assert s['parameters']['tube_target'] == (target or 'Ag')
    assert (output/'a sample_elements.png').exists()
    assert '批量处理完成' in result.stdout
    assert '统一面密度TXT' in result.stdout
    assert 'compare_max_spectrums.txt' in result.stdout
    comparison_rows = (output/'compare_max_spectrums.txt').read_text(encoding='utf-8-sig').splitlines()
    assert comparison_rows[-1].rsplit(maxsplit=2)[:2] == ['a sample.csv', 'Fe']


def test_empty_missing_and_same_directories_fail_cleanly(tmp_path):
    empty = tmp_path/'empty'
    empty.mkdir()
    with pytest.raises(ValueError, match='No MCA or CSV'):
        discover_spectra(empty)
    assert main(['--input-dir', str(tmp_path/'missing'), '--output-dir', str(tmp_path/'out')]) == 2
    with pytest.raises(ValueError, match='must differ'):
        run_batch(empty, empty, 'not needed', 'not needed')


def test_main_returns_nonzero_for_failed_sample(synthetic, tmp_path):
    _, calibration, sensitivity, _, _, _ = synthetic()
    source = tmp_path/'input'
    source.mkdir()
    (source/'bad.csv').write_text('counts\n-2\n')
    assert main(['--input-dir', str(source), '--output-dir', str(tmp_path/'out'),
                 '--calibration', str(calibration), '--sensitivity', str(sensitivity),
                 '--elements', 'Fe', '--energy-range', '4', '8']) == 1
