from pathlib import Path
import re
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest

from xrf_analyzer.batch import format_density_summary, run_batch
from xrf_analyzer.config import AnalysisConfig
from xrf_analyzer.pipeline import analyze
from xrf_analyzer.quantification import CONDITIONAL_AREA_STATUS
from xrf_analyzer.visualization import make_elements_plot, make_plots


def test_summary_table_includes_density_and_absolute_uncertainty():
    samples=[{'Spectrum_File':'sample.mca','Fit_Status':'success','Supported_Elements':'Fe,Ni,Cu','Possible_Elements':'Cr,Pm'}]
    records=[{'Spectrum_File':'sample.mca','Element':'Pm','Element_Status':'ambiguous',
              'Relative_to_Reference':None,'Reference_Element':'Fe'},
             {'Spectrum_File':'sample.mca','Element':'Fe','Element_Status':'supported',
              'Relative_to_Reference':1.,'Reference_Element':'Fe','Uncertainty_percent':4.},
             {'Spectrum_File':'sample.mca','Element':'Ni','Element_Status':'supported',
              'Relative_to_Reference':.25,'Reference_Element':'Fe','Uncertainty_percent':None},
             {'Spectrum_File':'sample.mca','Element':'Cr','Element_Status':'tentative',
              'Relative_to_Reference':.25,'Reference_Element':'Fe','Uncertainty_percent':10.,
              'Quantification_Status':CONDITIONAL_AREA_STATUS},
             {'Spectrum_File':'sample.mca','Element':'Cu','Element_Status':'supported',
              'Relative_to_Reference':.25000001,'Reference_Element':'Fe','Uncertainty_percent':4.}]
    lines=format_density_summary(samples,records).splitlines()
    assert lines[:3] == ['文件名：sample.mca', '确定存在的元素：Fe, Ni, Cu', '其他可能存在的元素：Cr, Pm']
    assert lines[-1] == ''
    assert lines[3] == ''
    assert re.split(r' {2,}', lines[4]) == ['元素', '状态', '质量相对值', '误差 (1σ)']
    assert len(lines[5].split()) == 4 and set(lines[5]) == {'-', ' '}
    assert [re.split(r' {2,}', row) for row in lines[6:-1]] == [
        ['Fe', '确定', '1.0', '± 0.04'],
        ['Cu', '确定', '0.25', '± 0.01'],
        ['Ni', '确定', '0.25', '暂不可估计'],
        ['Cr', '待定', '0.25', '± 0.025'],
        ['Pm', '待定', '暂不可估计', '暂不可估计'],
    ]


def test_elements_image_contains_raw_count_curve_and_black_supported_labels(synthetic,tmp_path,monkeypatch):
    s,c,t,cfg,_,_=synthetic({'Fe':600.,'Cu':500.})
    result=analyze(s,c,t,config=cfg)
    close=plt.close
    monkeypatch.setattr(plt,'close',lambda *args:None)
    make_elements_plot(result,tmp_path)
    fig=plt.gcf();ax=fig.axes[0]
    assert len(fig.axes)==1 and len(ax.lines)==1
    assert ax.lines[0].get_label()=='Observed raw count'
    labels={name for text in ax.texts if text.get_color()=='black' for name in text.get_text().split('/')}
    assert {'Fe','Cu'}<=labels
    supported=set(result['identification'].candidates.query("Status=='supported'").Element)
    assert labels<=supported
    assert (tmp_path/(Path(s).stem+'_elements.png')).is_file()
    close(fig)


@pytest.mark.parametrize('plot,filename', [
    (make_plots, 'spectrum_fit.png'),
    (make_elements_plot, 'sample_elements.png'),
])
def test_both_images_label_same_peaks_with_identity_colors(plot, filename, tmp_path, monkeypatch):
    energy = np.arange(5., 10.)
    counts = np.array([10., 100., 10., 80., 100.])
    symbols = ('Fe', 'Cu', 'Ni', 'As', 'Zn', 'Cd', 'Co')
    components = np.zeros((len(energy), len(symbols)))
    # At the first peak Ni explains less than 10% of the counts. At the second
    # peak it contributes substantially, but the peak significance is below 10.
    components[1] = [40., 20., 5., 20., 20., 0., 0.]
    components[3, 2] = 45.
    components[4, [0, 2]] = [90., 1.]
    fit = SimpleNamespace(symbols=symbols, components=components, t=components.sum(axis=0),
                          model=counts, background=np.full_like(energy, 10.), scatter=np.zeros_like(energy))
    candidates = pd.DataFrame({'Element': symbols,
                               'Status': ['supported', 'supported', 'tentative', 'ambiguous',
                                          'tentative', 'tentative', 'tentative'],
                               'Reportable': [True, True, True, True, False, True, True]})
    # Cd has no global fit contribution and belongs at its principal peak.
    # Co has no valid pairing and cannot receive a peak label.
    pairings = pd.DataFrame({'peak_id': [1]*len(symbols) + [2, 2, 3, 3],
                             'Element': [*symbols, 'Ni', 'Cd', 'Fe', 'Ni'],
                             'Branch': ['Kalpha1']*5 + ['Kbeta1', 'Kalpha1', 'Kalpha1', 'Kalpha1', 'Kalpha1', 'Kbeta1'],
                             'Group_Affinity': [1.] * 6 + [0., 1., .6, 1., 1.]})
    peaks = pd.DataFrame({'peak_id': [1, 2, 3], 'energy_keV': [6., 8., 9.],
                          'approx_significance': [20., 8., 20.]})
    calibration = SimpleNamespace(points=[{'channel': 0, 'energy_keV': 0.}],
                                  energy=lambda channels: channels, residuals_keV=[0.])
    result = dict(energy=energy, counts=counts, peaks=peaks, background0=fit.background,
                  identification=SimpleNamespace(fit=fit, candidates=candidates, pairings=pairings, fit_lines=[]),
                  calibration=calibration, requested_config=AnalysisConfig(pearson_residual_flag=True),
                  summary={'analysis_status': 'ok', 'input_files': {'sample_spectrum': {'path': 'sample.mca'}}})

    figures = {}
    savefig = Figure.savefig

    def capture(figure, path, **kwargs):
        figures[path.name] = figure
        savefig(figure, path, **kwargs)

    monkeypatch.setattr(Figure, 'savefig', capture)
    plot(result, tmp_path)

    labels = [text for text in figures[filename].axes[0].texts if hasattr(text, 'xy')]
    assert [(text.get_text(), to_rgba(text.get_color()), text.xy) for text in labels] == [
        ('Fe/Cu', to_rgba('black'), (6., 100.)),
        ('Ni', to_rgba('dimgray'), (6., 100.)),
        ('Ni/Cd', to_rgba('dimgray'), (8., 80.)),
        ('Fe', to_rgba('black'), (9., 100.)),
    ]
    assert labels[1].get_position()[1] > labels[0].get_position()[1]
    assert (tmp_path/filename).is_file()


@pytest.mark.parametrize('lanthanides,noble_gases,method,expected', [
    (False, False, 'local-peaks', {'Fe'}),
    (True, False, 'local-peaks', {'Fe', 'La'}),
    (False, True, 'local-peaks', {'Fe', 'Kr', 'Re'}),
    (True, True, 'global-template', {'Fe', 'La', 'Kr', 'Re'}),
])
def test_reporting_switches_filter_batch_reports_and_peak_labels(synthetic, tmp_path, monkeypatch,
                                                        lanthanides, noble_gases, method, expected):
    spectrum, calibration, sensitivity, config, _, _ = synthetic(
        {'Fe': 500., 'La': 650., 'Kr': 750., 'Re': 350.}, seed=43,
        branches={'La': {'Lalpha1': 9., 'Lalpha2': 1., 'Lbeta1': 4., 'Lbeta2': 2.},
                  'Kr': {'Kalpha1': 8., 'Kalpha2': 4., 'Kbeta1': 3.},
                  'Re': {'Lalpha1': 7., 'Lalpha2': .7, 'Lbeta1': 3., 'Lbeta2': 1.5}})
    config.elements = ('Fe', 'La', 'Kr', 'Re')
    config.fit_response = config.complete_atomic_lines = False
    config.element_selection = 'manual'
    config.quantification_method = method
    config.lanthanide_reporting, config.noble_gas_reporting = lanthanides, noble_gases
    source = tmp_path/'input'
    source.mkdir()
    (source/spectrum.name).write_bytes(spectrum.read_bytes())
    output = tmp_path/'out'
    figures = {}
    savefig = Figure.savefig

    def capture(figure, path, **kwargs):
        figures[path.name] = figure
        savefig(figure, path, **kwargs)

    monkeypatch.setattr(Figure, 'savefig', capture)
    manifest = run_batch(source, output, calibration, sensitivity, config)
    assert manifest['failures'] == 0
    assert set(manifest['samples'][0]['Supported_Elements'].split(',')) == expected
    sample_dir = output/'spectra'/spectrum.name
    candidates = pd.read_csv(sample_dir/'element_candidates.csv')
    assert set(candidates.Element) == expected
    assert set(candidates.loc[candidates.Status.eq('supported'), 'Element']) == expected
    assert set(pd.read_csv(sample_dir/'fit_components.csv').columns) == {'energy_keV'} | expected
    assert set(pd.read_csv(sample_dir/'peak_line_matches.csv').Element) <= expected
    density = pd.read_csv(sample_dir/'relative_areal_density.csv')
    assert set(density.Element) == expected
    assert set(density.Reference_Element) <= expected
    assert density.Fraction_among_Reported_Elements.sum() == pytest.approx(1.)
    assignments = pd.read_csv(sample_dir/'peak_assignments.csv')
    assert set(assignments.Elements.dropna().str.split(',').explode()) == expected

    fit_ax = figures['spectrum_fit.png'].axes[0]
    elements_ax = figures[spectrum.stem + '_elements.png'].axes[0]
    for ax in (fit_ax, elements_ax):
        assert {symbol for text in ax.texts if hasattr(text, 'xy') for symbol in text.get_text().split('/')} == expected
    assert {line.get_label().split()[0] for line in fit_ax.lines if line.get_label().endswith(' (supported)')} == expected


def test_disabled_group_only_whitelist_can_export_an_empty_candidate_report(synthetic, tmp_path):
    spectrum, calibration, sensitivity, config, _, _ = synthetic(
        {'Kr': 750.}, branches={'Kr': {'Kalpha1': 8., 'Kalpha2': 4., 'Kbeta1': 3.}})
    config.elements = ('Kr',)
    config.element_selection = 'manual'
    output = tmp_path/'out'
    result = analyze(spectrum, calibration, sensitivity, output, config)
    assert result['summary']['fit_status'] == 'success'
    assert result['identification'].candidates.empty
    assert not result['identification'].fit.symbols
    assert pd.read_csv(output/'peak_assignments.csv').Status.eq('unassigned').all()
    assert (output/'spectrum_fit.png').is_file()
    assert (output/(spectrum.stem + '_elements.png')).is_file()
