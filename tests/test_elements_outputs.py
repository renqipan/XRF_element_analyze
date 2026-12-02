from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest

from xrf_analyzer.batch import format_density_summary
from xrf_analyzer.config import AnalysisConfig
from xrf_analyzer.pipeline import analyze
from xrf_analyzer.visualization import make_elements_plot, make_plots


def test_compact_summary_excludes_pending_density_and_has_four_lines_with_blank_separator():
    samples=[{'Spectrum_File':'sample.mca','Fit_Status':'success','Possible_Elements':'Cr,Pm'}]
    records=[{'Spectrum_File':'sample.mca','Element':'Fe','Element_Status':'supported',
              'Relative_to_Reference':1.,'Reference_Element':'Fe'},
             {'Spectrum_File':'sample.mca','Element':'Cr','Element_Status':'tentative',
              'Relative_to_Reference':999.,'Reference_Element':'Fe'}]
    lines=format_density_summary(samples,records).splitlines()
    assert len(lines)==4
    assert lines[3]==''
    assert lines[0]=='文件名：sample.mca'
    assert 'Fe=1' in lines[1] and 'Cr' not in lines[1] and 'Pm' not in lines[1]
    assert lines[2]=='可能存在的元素：Cr, Pm'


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
    counts = np.array([10., 100., 10., 80., 10.])
    symbols = ('Fe', 'Cu', 'Ni', 'As', 'Zn', 'Cd', 'Co')
    components = np.zeros((len(energy), len(symbols)))
    # At the first peak Ni explains less than 10% of the counts. At the second
    # peak it contributes substantially, but the peak significance is below 10.
    components[1] = [40., 20., 5., 20., 20., 0., 0.]
    components[3, 2] = 45.
    fit = SimpleNamespace(symbols=symbols, components=components, t=components.sum(axis=0),
                          model=counts, background=np.full_like(energy, 10.), scatter=np.zeros_like(energy))
    candidates = pd.DataFrame({'Element': symbols,
                               'Status': ['supported', 'supported', 'tentative', 'ambiguous',
                                          'tentative', 'tentative', 'tentative'],
                               'Reportable': [True, True, True, True, False, True, True]})
    # Cd has no global fit contribution and belongs at its principal peak.
    # Co has no valid pairing and cannot receive a peak label.
    pairings = pd.DataFrame({'peak_id': [1]*len(symbols) + [2, 2], 'Element': [*symbols, 'Ni', 'Cd'],
                             'Branch': ['Kalpha1']*5 + ['Kbeta1', 'Kalpha1', 'Kalpha1', 'Kalpha1'],
                             'Group_Affinity': [1.] * 6 + [0., 1., .6]})
    peaks = pd.DataFrame({'peak_id': [1, 2], 'energy_keV': [6., 8.], 'approx_significance': [20., 8.]})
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
    ]
    assert labels[1].get_position()[1] > labels[0].get_position()[1]
    assert (tmp_path/filename).is_file()
