"""Pending reporting controls quantification scope while preserving the global fit."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest

from xrf_analyzer.atomic_lines import LineCandidate, load_sensitivity
from xrf_analyzer.candidate_reporting import filter_possible_candidates
from xrf_analyzer.config import AnalysisConfig
from xrf_analyzer.low_z import _calcium_overlap_review
from xrf_analyzer.peak_detection import detect_peaks
from xrf_analyzer.pipeline import analyze
from xrf_analyzer.response import gaussian_response, sigma_kev
from xrf_analyzer.visualization import _peak_element_labels


def _fixture(delta=6.5, anchored=True, status='tentative', branch=(), reviews=(), overlaps=()):
    cfg = AnalysisConfig(fit_response=False)
    candidates = pd.DataFrame([dict(Z=26, Element='Fe', Status=status, DeltaDeviance=delta,
        q_Fit=10., Reportable=True, Reporting_Reason='')])
    ident = SimpleNamespace(fit=SimpleNamespace(delta=0., energy_gain=0., resolution_scale=1.,
        center_axis='reference', line_centers={}), fit_lines=[LineCandidate(26, 'Fe', 'Kalpha1', 6.4039, 1.)],
        branch_evidence=branch, uncertainty_info={'low_z_counterfactual_reviews': reviews}, overlap_pairs=overlaps)
    peaks = pd.DataFrame([dict(energy_keV=6.4039 if anchored else 7.5,
                               approx_significance=12., quality_flags='')])
    return candidates, ident, peaks, cfg


@pytest.mark.parametrize('delta,anchored,reported', [(6.5,True,False), (15.,False,False), (15.,True,True)])
def test_pending_requires_stronger_evidence_and_observed_principal(delta, anchored, reported):
    args = _fixture(delta, anchored)
    original = args[0].copy(deep=True)
    out = filter_possible_candidates(*args)
    assert bool(out.loc[0, 'Reportable']) == reported
    pd.testing.assert_frame_equal(args[0], original)
    assert out.loc[0, 'Status'] == original.loc[0, 'Status']
    assert out.loc[0, 'q_Fit'] == original.loc[0, 'q_Fit']


def test_suppressed_global_area_can_still_have_robust_local_primary_evidence():
    branch = [dict(Element='Fe', Branches='Kalpha1', Branch_DeltaDeviance=40.,
                   Wide_Window_Branch_DeltaDeviance=35.)]
    out = filter_possible_candidates(*_fixture(delta=0., branch=branch))
    assert out.loc[0, 'Reportable']
    assert out.loc[0, 'Possible_Reporting_Evidence'] == 35.
    assert out.loc[0, 'Status'] == 'tentative'


@pytest.mark.parametrize('alpha_checks,reported', [({}, True), ({'Calibration_Anchored': False}, False),
                                                   ({'Kalpha_Share_vs_Strongest_Interferent': .51}, False),
                                                   ({'Wide_Kalpha_DeltaDeviance': 8.}, False)])
def test_calcium_tentative_reporting_uses_both_anchored_windows(alpha_checks, reported):
    candidates, ident, peaks, cfg = _fixture(delta=7.)
    candidates.loc[0, ['Element', 'Z']] = ['Ca', 20]
    ident.fit_lines = [LineCandidate(20, 'Ca', 'Kalpha1', 3.6917, 1.)]
    peaks.loc[0, 'energy_keV'] = 3.6917
    alpha = dict(Element='Ca', Calibration_Anchored=True, Kalpha_Response_Reliable=True,
                 Kalpha_Share_vs_Strongest_Interferent=.85, Kalpha_DeltaDeviance=10., Wide_Kalpha_DeltaDeviance=9.5)
    alpha.update(alpha_checks)
    ident.low_z_evidence = [alpha]
    out = filter_possible_candidates(candidates, ident, peaks, cfg)
    assert bool(out.loc[0, 'Reportable']) == reported
    assert out.loc[0, 'Status'] == 'tentative'
    if reported:
        assert out.loc[0, 'Possible_Reporting_Evidence'] == 9.5
        assert out.loc[0, 'Possible_Reporting_Evidence_Source'] == 'calcium_Kalpha_both_anchored_local_windows'


@pytest.mark.parametrize('rival_status,regions,wide_delta,expected', [
    ('not_supported', 0, 6., True), ('not_supported', 0, 1., False),
    ('supported', 0, 6., None), ('not_supported', 1, 6., None),
])
def test_calcium_conditional_overlap_review_keeps_independently_anchored_rivals(rival_status, regions, wide_delta, expected):
    fit = SimpleNamespace(symbols=['Ca', 'Te'], components=np.array([[40., 39.], [34., 36.]]))
    identification = SimpleNamespace(fit=fit, candidates=pd.DataFrame([
        {'Element': 'Ca', 'Status': 'tentative', 'NumIndependentEvidenceRegions': 1},
        {'Element': 'Te', 'Status': rival_status, 'NumIndependentEvidenceRegions': regions},
    ]))
    calls = []

    def profiles(*, excluded_interferent):
        calls.append(excluded_interferent)
        return ([{'delta': delta, 'deviance_per_dof': 1.} for delta in (36., 55.)],
                [{'delta': delta, 'deviance_per_dof': 1.} for delta in (7., wide_delta)])

    review = _calcium_overlap_review(identification, SimpleNamespace(OverlapElements='Te'), 3.8, .09,
                                     np.array([3.75, 3.83]), AnalysisConfig(), profiles)
    if expected is None:
        assert review is None and not calls
    else:
        assert calls == ['Te']
        assert review['Tentative_Match'] == expected
        assert review['Sample_Blank_DeltaDeviance'] == wide_delta


def test_counterfactual_interpretation_stays_possible_without_promotion():
    review = dict(Element='Fe', Recovered_Possible_Interpretation=True,
        Counterfactual_Element_DeltaDeviance=50.,
        Counterfactual_Kalpha_Evidence={'Kalpha_DeltaDeviance':35., 'Wide_Kalpha_DeltaDeviance':32.})
    out = filter_possible_candidates(*_fixture(delta=0., reviews=[review]))
    assert out.loc[0, 'Reportable']
    assert out.loc[0, 'Possible_Reporting_Evidence_Source'].startswith('counterfactual')
    assert out.loc[0, 'Status'] == 'tentative'


def test_exactly_unresolved_group_is_not_erased_by_zero_individual_deletion_gain():
    pair = {'elements':['Fe','Co'], 'weighted_cosine':1.}
    out = filter_possible_candidates(*_fixture(delta=0., status='unidentifiable', overlaps=[pair]))
    assert out.loc[0, 'Reportable']
    assert out.loc[0, 'Status'] == 'unidentifiable'


def test_supported_identity_is_unaffected_and_zero_restores_legacy_pending_policy():
    args = _fixture(delta=0., anchored=False, status='supported')
    assert filter_possible_candidates(*args).loc[0, 'Reportable']
    candidates, ident, peaks, cfg = _fixture(delta=0., anchored=False)
    assert filter_possible_candidates(candidates, ident, peaks,
        replace(cfg, possible_min_delta_deviance=0.)).loc[0, 'Reportable']


@pytest.mark.parametrize('value', [-1., np.nan, np.inf])
def test_invalid_possible_floor_fails_before_fitting(value):
    with pytest.raises(ValueError, match='possible_min_delta_deviance'):
        AnalysisConfig(possible_min_delta_deviance=value).validate()


def test_weak_peak_threshold_is_relaxed_only_in_high_energy_region():
    channels = np.arange(601)
    energy = channels*.075
    edges = np.r_[energy-.0375, energy[-1]+.0375]
    cfg = AnalysisConfig(fit_response=False, fwhm_ref_kev=.28)
    background = np.full_like(energy, 8.)
    counts = background + sum(36.*gaussian_response(edges, center, sigma_kev(center, cfg))
                              for center in (26., 36.))
    peaks = detect_peaks(channels, energy, edges, counts, background, cfg)
    assert list(peaks.energy_keV) == pytest.approx([36.], abs=.05)
    assert 3. <= peaks.iloc[0].approx_significance < cfg.candidate_threshold_sigma


@pytest.mark.parametrize('tube_voltage', [50., 35.])
def test_high_energy_ba_doublet_reporting_and_peak_labels(tmp_path, monkeypatch, tube_voltage):
    root = Path(__file__).resolve().parents[1]
    sensitivity = root/'data/xrf_relative_sensitivity.csv'
    energy = np.arange(601)*.075
    edges = np.r_[energy-.0375, energy[-1]+.0375]
    cfg = AnalysisConfig(energy_range=(3, 40), elements=('Ba',), fit_response=False,
                         quantification_method='global-template',
                         fwhm_ref_kev=.28, complete_atomic_lines=False, tube_voltage_kv=tube_voltage)
    expected = np.full_like(energy, 6.)
    for line in load_sensitivity(sensitivity).lines:
        if line.symbol == 'Ba' and line.branch.startswith('Kalpha'):
            expected += 2000.*line.sensitivity_cm2_g*gaussian_response(
                edges, line.energy_keV, sigma_kev(line.energy_keV, cfg))
    counts = np.random.default_rng(71).poisson(expected)
    spectrum = tmp_path/'sample.csv'
    pd.DataFrame({'counts': counts}).to_csv(spectrum, index=False)
    calibration = tmp_path/'calibration.csv'
    calibration.write_text('channel,energy_keV\n0,0\n500,37.5\n')
    labels = {}

    def capture(figure, path, **kwargs):
        labels[path.name] = [(text.get_text(), text.get_color(), text.xy[0])
                             for text in figure.axes[0].texts if hasattr(text, 'xy')]

    monkeypatch.setattr(Figure, 'savefig', capture)
    output = tmp_path/'report'
    result = analyze(spectrum, calibration, sensitivity, output_dir=output, config=cfg)
    candidate = result['identification'].candidates.set_index('Element').loc['Ba']
    evidence = result['summary']['high_energy_kalpha_evidence']
    if tube_voltage == 35.:
        assert result['density'].empty
        assert candidate.Status == 'not_supported'
        assert not evidence
        assert not labels['spectrum_fit.png'] and not labels['sample_elements.png']
        return

    assert candidate.Status == 'tentative'
    assert pd.isna(candidate.q_Fit)
    density, = result['density'].itertuples(index=False)
    assert density.Quantification_Method == 'local-peaks'
    assert density.Element_Status == 'tentative'
    assert set(density.Selected_Branches.split('+')) == {'Kalpha1', 'Kalpha2'}
    assert density.q_Area == pytest.approx(density.Area_Counts/density.Sensitivity_Sum)
    assert density.q_Area == pytest.approx(2000., rel=.15)
    assert density.Reference_Element == 'Ba' and density.Relative_to_Reference == 1.
    assert result['summary']['elements_need_confirmation'] == ['Ba']
    match, = evidence
    center = match['Observed_Centroid_keV']
    assert center == pytest.approx(32.1, abs=.12)
    assert match['Regional_Only'] and match['DeltaDeviance'] >= cfg.possible_min_delta_deviance
    assignments = pd.read_csv(output/'peak_assignments.csv').set_index('peak_id')
    assignment = assignments.loc[match['Peak_ID']]
    assert (assignment.Elements, assignment.Status, assignment.Branches) == ('Ba', 'tentative', 'Ba:Kalpha1;Ba:Kalpha2')
    assert labels['spectrum_fit.png'] == labels['sample_elements.png'] == [('Ba', 'dimgray', pytest.approx(center, abs=.0375))]


@pytest.mark.parametrize('blank_only', [False, True])
def test_low_z_review_separates_a_possible_sample_peak_from_a_blank_peak(tmp_path, monkeypatch, blank_only):
    root = Path(__file__).resolve().parents[1]
    sensitivity = root/'data/xrf_relative_sensitivity.csv'
    energy = np.arange(231)*.074
    edges = np.r_[energy-.037, energy[-1]+.037]
    cfg = AnalysisConfig(energy_range=(3., 15.), elements=('Ca',), fit_response=False,
                         complete_atomic_lines=False, estimate_resolution_from_peaks=False, fwhm_ref_kev=.17)
    alpha = sum(line.sensitivity_cm2_g*gaussian_response(edges, line.energy_keV, sigma_kev(line.energy_keV, cfg))
                for line in load_sensitivity(sensitivity).lines if line.symbol == 'Ca' and line.branch.startswith('Kalpha'))
    alpha /= alpha.sum()
    blank = 1.1 + 1200.*gaussian_response(edges, 12., .1)
    if blank_only:
        blank += 12.*alpha
    sample = 12. + 16.*blank + (0. if blank_only else 70.)*alpha
    rng = np.random.default_rng(71 if blank_only else 94)
    background = tmp_path/'blank.csv'
    spectrum = tmp_path/'sample.csv'
    calibration = tmp_path/'calibration.csv'
    pd.DataFrame({'counts': rng.poisson(blank)}).to_csv(background, index=False)
    pd.DataFrame({'counts': rng.poisson(sample)}).to_csv(spectrum, index=False)
    calibration.write_text('channel,energy_keV\n0,0\n200,14.8\n')
    labels = {}

    def capture(figure, path, **kwargs):
        labels[path.name] = [(text.get_text(), text.get_color(), text.xy[0])
                             for text in figure.axes[0].texts if hasattr(text, 'xy')]

    monkeypatch.setattr(Figure, 'savefig', capture)
    output = tmp_path/'report'
    result = analyze(spectrum, calibration, sensitivity, output, cfg, background_spectrum=background)
    review, = result['summary']['low_z_measured_background_kalpha_reviews']
    assert review['DeltaDeviance'] >= cfg.low_z_kalpha_min_delta
    assert review['Tentative_Match'] != blank_only
    if blank_only:
        assert result['density'].empty
        assert 'Ca' not in result['summary']['elements_need_confirmation']
        assert not labels['spectrum_fit.png'] and not labels['sample_elements.png']
        return

    assert review['Sample_Blank_DeltaDeviance'] < cfg.possible_min_delta_deviance
    assert result['summary']['elements_need_confirmation'] == ['Ca']
    density, = result['density'].itertuples(index=False)
    assert density.Element_Status == 'tentative'
    assert density.q_Area == pytest.approx(density.Area_Counts/density.Sensitivity_Sum)
    row = pd.read_csv(output/'peak_assignments.csv').set_index('peak_id').loc[review['Peak_ID']]
    assert (row.Elements, row.Status) == ('Ca', 'tentative')
    center = pytest.approx(review['Observed_Centroid_keV'], abs=.037)
    assert labels['spectrum_fit.png'] == labels['sample_elements.png'] == [('Ca', 'dimgray', center)]


def test_real_reporting_tightening_preserves_global_fit_and_limits_density_to_reported_elements():
    root = Path(__file__).resolve().parents[1]
    spectrum = root/'XRF_SDD/pos1_40keV_80uA.mca'
    if not spectrum.exists():
        pytest.skip('Optional local measurement was removed')
    cfg = AnalysisConfig(**json.loads((root/'configs/default.json').read_text()))
    args = (spectrum, root/'data/calibration.csv', root/'data/xrf_relative_sensitivity.csv')
    before = analyze(*args, config=replace(cfg, possible_min_delta_deviance=0.))
    after = analyze(*args, config=cfg)
    np.testing.assert_array_equal(before['identification'].fit.parameters, after['identification'].fit.parameters)
    pd.testing.assert_series_equal(before['identification'].candidates.Status, after['identification'].candidates.Status)
    assert set(after['summary']['elements_need_confirmation']) < set(before['summary']['elements_need_confirmation'])
    assert 'Ni' in after['summary']['elements_need_confirmation']
    assert 'Tc' not in after['summary']['elements_need_confirmation']
    assert set(after['density'].Element) == set(before['density'].Element) - {'Tc'}
    annotations = {symbol for label in _peak_element_labels(after)
                   for status in ('supported', 'tentative') for symbol in label[status]}
    assert 'Ni' in annotations
    assert annotations <= set(after['density'].Element)
