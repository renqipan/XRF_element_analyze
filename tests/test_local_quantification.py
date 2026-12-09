"""Independent net-area measurements must survive unrelated global mismatch."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from xrf_analyzer.atomic_lines import LineCandidate
from xrf_analyzer.config import AnalysisConfig
from xrf_analyzer import local_quantification
from xrf_analyzer.local_quantification import fit_local_quantification
from xrf_analyzer.quantification import CONDITIONAL_AREA_STATUS, compute_relative_areal_density
from xrf_analyzer.response import gaussian_response, sigma_kev


def _case(lines, truth, statuses=None, supplied_q=None, extra=None, config=None, seed=19, max_energy=16.):
    cfg = config or AnalysisConfig(fit_response=False)
    energy = np.arange(1., max_energy+.001, .02)
    edges = np.r_[energy-.01, energy[-1]+.01]
    mean = np.full(len(energy), 8.)
    for line in lines:
        mean += truth.get((line.symbol, line.branch), truth.get(line.symbol, 0.))*line.sensitivity_cm2_g*gaussian_response(
            edges, line.energy_keV, sigma_kev(line.energy_keV, cfg))
    if extra is not None:
        mean += extra(energy, edges)
    counts = np.random.default_rng(seed).poisson(mean)
    symbols = list(dict.fromkeys(l.symbol for l in lines))
    fit = SimpleNamespace(symbols=symbols, q=np.array([(supplied_q or {}).get(s, truth.get(s, 1.)) for s in symbols]),
                          auxiliary_lines=[], auxiliary_areas={}, delta=0., energy_gain=0.,
                          resolution_scale=1., line_centers={}, center_axis='reference')
    candidates = pd.DataFrame([{'Element': s, 'Z': next(l.Z for l in lines if l.symbol == s),
                                'Status': (statuses or {}).get(s, 'supported')} for s in symbols])
    identification = SimpleNamespace(fit=fit, fit_lines=lines, candidates=candidates)
    return identification, counts, energy, edges, cfg


def _fit(case):
    return fit_local_quantification(*case)


def test_primary_area_divided_by_sum_s_recovers_known_scale_despite_wrong_global_q():
    lines = [LineCandidate(26, 'Fe', 'Kalpha1', 6.4039, 8.),
             LineCandidate(26, 'Fe', 'Kalpha2', 6.3909, 4.),
             LineCandidate(26, 'Fe', 'Kbeta1', 7.058, 1.5)]
    # Beta does not follow the global scalar q, and a distant broad feature is
    # deliberately absent from the fluorescence model. Neither changes Ka/S.
    case = _case(lines, {'Fe': 500., ('Fe', 'Kbeta1'): 20.}, supplied_q={'Fe': 200.},
                 extra=lambda e, edges: 20000.*gaussian_response(edges, 13., .4))
    result = _fit(case)
    row = result['elements'].iloc[0]
    assert row.Quantification_Status == 'local_area_estimate'
    assert row.q_Area == pytest.approx(500., rel=.05)
    assert row.Area_Counts/row.Sensitivity_Sum == pytest.approx(row.q_Area)
    assert row.Sensitivity_Sum == pytest.approx(12.)
    assert row.q_Std > 0 and row.q_Stat_Std > 0
    assert case[0].fit.q[0] == 200.  # The joint identity model is not overwritten.


def test_resolved_kalpha_doublet_measures_one_common_q_with_total_sensitivity():
    import xraylib
    lines = [LineCandidate(51, 'Sb', 'Kalpha1', xraylib.LineEnergy(51, xraylib.KA1_LINE), 1.5),
             LineCandidate(51, 'Sb', 'Kalpha2', xraylib.LineEnergy(51, xraylib.KA2_LINE), .75),
             LineCandidate(51, 'Sb', 'Kbeta1', xraylib.LineEnergy(51, xraylib.KB1_LINE), .25)]
    # The two alpha lines are resolved at this SDD width; beta deliberately has
    # a different scale so it cannot be used to force the primary amplitude.
    result = _fit(_case(lines, {'Sb': 200., ('Sb', 'Kbeta1'): 20.}, max_energy=32.))
    row = result['elements'].iloc[0]
    assert row.Quantification_Status == 'local_area_estimate'
    assert row.q_Area == pytest.approx(200., rel=.12)
    assert row.Sensitivity_Sum == pytest.approx(2.25)
    assert set(row.Selected_Branches.split('+')) == {'Kalpha1', 'Kalpha2'}
    assert result['audit'][0]['Primary_Group_Policy'] == 'same_alpha_doublet_common_area_over_summed_sensitivity'
    assert not any('Sb:Kalpha' in name for name in result['audit'][0]['Wide']['Nuisance_Groups'])


def test_shared_channels_retain_covariance_between_overlapping_primary_windows():
    lines = [LineCandidate(26, 'Fe', 'Kalpha1', 6.4, 8.),
             LineCandidate(27, 'Co', 'Kalpha1', 6.58, 6.)]
    result = _fit(_case(lines, {'Fe': 500., 'Co': 350.}))
    values = result['elements'].set_index('Element')
    assert values.loc['Fe', 'q_Area'] == pytest.approx(500., rel=.06)
    assert values.loc['Co', 'q_Area'] == pytest.approx(350., rel=.06)
    covariance = result['stat_covariance']
    assert covariance[0, 1] < 0  # Deblending gives anti-correlated amplitudes.
    assert np.all(np.linalg.eigvalsh(covariance) > 0)
    assert result['covariance'][0, 1] != 0


@pytest.mark.parametrize('wide_delta,reported', [(8., True), (5., False)])
def test_fixed_response_retry_quantifies_supported_peak_using_wide_window(monkeypatch, wide_delta, reported):
    lines = [LineCandidate(26, 'Fe', 'Kalpha1', 6.4039, 8.), LineCandidate(30, 'Zn', 'Kalpha1', 8.6389, 7.)]
    case = _case(lines, {'Fe': 500., 'Zn': 250.}, config=AnalysisConfig(fit_response=True))
    identification = case[0]
    identification.candidates['q_Fit'] = identification.fit.q
    identification.candidates['Quantification_Status'] = 'supported'
    profile = local_quantification._profile

    def weak_zinc_window(target, groups, counts, energy, edges, cfg, radius, **kwargs):
        result = profile(target, groups, counts, energy, edges, cfg, radius, **kwargs)
        if result['Success'] and target['Element'] == 'Zn':
            result['DeltaDeviance'] = 4. if radius == 4. else wide_delta
            if cfg.fit_response and radius == 6.:
                result['q_Area'] *= .8  # Compare the selected area against a response-sensitive fit.
        return result

    monkeypatch.setattr(local_quantification, '_profile', weak_zinc_window)
    local = _fit(case)
    density, _ = compute_relative_areal_density(identification, 'Fe', local)
    zinc = density.set_index('Element').loc['Zn']
    assert bool(pd.notna(zinc.Relative_to_Reference)) == reported
    if reported:
        assert zinc.Relative_to_Reference == pytest.approx(.5, rel=.08)
        assert zinc.Quantification_Status == 'supported'
        assert 'fixed_response_wide_window_retry' in zinc.Quality_Flags
        assert zinc.q_Std > zinc.q_Stat_Std
        assert local['elements'].set_index('Element').loc['Zn', 'Area_Systematic_q'] > 25.
    else:
        assert zinc.Measurement_Failure_Reason == 'primary_area_not_detectable'


@pytest.mark.parametrize('scenario', ['stable', 'no_observed_peak', 'zero_area', 'sensitive_to_blank'])
def test_tentative_weak_peak_requires_positive_area_under_all_checks(monkeypatch, scenario):
    lines = [LineCandidate(26, 'Fe', 'Kalpha1', 6.4, 8.),
             LineCandidate(30, 'Zn', 'Kalpha1', 8.64, 7.)]
    identification, counts, energy, edges, cfg = _case(
        lines, {'Fe': 500., 'Zn': 250.}, statuses={'Zn': 'tentative'})
    identification.candidates['q_Fit'] = identification.fit.q
    identification.candidates['Quantification_Status'] = ['supported', 'not_estimable']
    if scenario != 'no_observed_peak':
        identification.pairings = pd.DataFrame({'Element': ['Zn'], 'Branch': ['Kalpha1'], 'Group_Affinity': [.9]})
    cfg._background_counts = np.full_like(counts, 3.)
    cfg._background_scale = 1.
    cfg._background_scale_std = .1
    original = local_quantification._profile

    def profile(target, groups, *args, background_scale=None, **kwargs):
        fit = original(target, groups, *args, background_scale=background_scale, **kwargs)
        if target['Element'] == 'Zn' and fit['Success']:
            at_boundary = scenario == 'zero_area' or (
                scenario == 'sensitive_to_blank' and background_scale is not None and background_scale > 1.)
            fit['DeltaDeviance'] = 0. if at_boundary else .5
            if at_boundary:
                fit['q_Area'] = 0.
        return fit

    monkeypatch.setattr(local_quantification, '_profile', profile)
    local = fit_local_quantification(identification, counts, energy, edges, cfg)
    density, _ = compute_relative_areal_density(identification, 'Fe', local)
    zinc = density.set_index('Element').loc['Zn']
    if scenario == 'stable':
        assert zinc.Quantification_Status == CONDITIONAL_AREA_STATUS
        assert zinc.Relative_to_Reference == pytest.approx(.5, rel=.08)
        assert np.isfinite(zinc.Uncertainty_percent) and zinc.Uncertainty_percent > 0
        assert 'low_significance_peak' in zinc.Quality_Flags
    else:
        assert pd.isna(zinc.Relative_to_Reference)
        assert zinc.Quantification_Status != CONDITIONAL_AREA_STATUS


def test_exact_unresolved_elemental_interference_is_not_falsely_quantified():
    lines = [LineCandidate(26, 'Fe', 'Kalpha1', 6.4, 8.),
             LineCandidate(27, 'Co', 'Kalpha1', 6.4, 6.)]
    case = _case(lines, {'Fe': 500., 'Co': 350.}, statuses={'Co': 'tentative'}, supplied_q={'Co': 0.})
    case[0].pairings = pd.DataFrame({'Element': ['Co'], 'Branch': ['Kalpha1'], 'Group_Affinity': [.9]})
    result = _fit(case)
    assert result['elements'].q_Area.isna().all()
    assert set(result['elements'].Failure_Reason) == {'primary_area_not_identifiable'}
    assert not np.isfinite(result['covariance']).any()


@pytest.mark.parametrize('scenario', ['bounded', 'conditional', 'sensitive_to_blank', 'reported_interferent'])
def test_measured_background_retry_preserves_overlap_and_requires_stable_blank_separation(monkeypatch, scenario):
    lines = [LineCandidate(20, 'Ca', 'Kalpha1', 3.6917, 8.),
             LineCandidate(52, 'Te', 'Lalpha1', 3.7697, 5.)]
    te_status = 'supported' if scenario == 'reported_interferent' else 'not_supported'
    case = _case(lines, {'Ca': 100., 'Te': 10.}, statuses={'Ca': 'tentative', 'Te': te_status})
    cfg = case[-1]
    cfg._background_counts = np.full_like(case[1], 3.)
    cfg._background_scale = 1.
    cfg._background_scale_std = .1
    review = {'Element': 'Ca', 'Branches': 'Kalpha1', 'DeltaDeviance': 20.,
              'Unconfirmed_Interferent_Review': {'Tentative_Match': True, 'Excluded_Interferent': 'Te'}
              if scenario in ('conditional', 'reported_interferent') else None}
    original_profile = local_quantification._profile

    def profile(target, groups, *args, background_scale=None, extend_interferent_window=True):
        result = original_profile(target, groups, *args, background_scale=background_scale,
                                  extend_interferent_window=extend_interferent_window)
        if target['Element'] != 'Ca' or not result['Success']:
            return result
        te_in_model = any(group['Element'] == 'Te' for group in groups)
        sufficient = not extend_interferent_window and (
            scenario == 'bounded' or not te_in_model
            or (scenario == 'sensitive_to_blank' and background_scale in (None, .9)))
        result['DeltaDeviance'] = 5. if sufficient else 1.
        return result

    monkeypatch.setattr(local_quantification, '_profile', profile)
    result = fit_local_quantification(*case, low_z_reviews=[review])
    calcium = result['elements'].set_index('Element').loc['Ca']
    attempts = [a for a in result['audit'] if a['Element'] == 'Ca']
    if scenario in ('bounded', 'conditional'):
        used = next(a for a in attempts if a['Accepted'])
        assert calcium.Area_Policy == 'fixed_response_bounded_window_retry'
        assert used['Excluded_Interferent'] == ('Te' if scenario == 'conditional' else None)
        assert calcium.q_Area == pytest.approx(calcium.Area_Counts/calcium.Sensitivity_Sum)
    elif scenario == 'sensitive_to_blank':
        assert calcium.Failure_Reason == 'primary_area_sensitive_to_background_scale'
    else:
        assert pd.isna(calcium.q_Area)
        assert all(not a['Excluded_Interferent'] for a in attempts)


def test_unconfirmed_nuisance_retains_same_shell_strong_anchor():
    # Fake L energies isolate the logical failure mode: a very weak competitor
    # gamma at Fe Ka cannot be amplified freely while ignoring its large beta.
    lines = [LineCandidate(26, 'Fe', 'Kalpha1', 6.4, 8.),
             LineCandidate(61, 'Pm', 'Lbeta1', 5.9, 8.),
             LineCandidate(61, 'Pm', 'Lgamma1', 6.45, .2)]
    case = _case(lines, {'Fe': 500., 'Pm': 50.}, statuses={'Pm': 'tentative'})
    result = _fit(case)
    assert result['elements'].Element.tolist() == ['Fe', 'Pm']
    assert result['elements'].set_index('Element').loc['Pm', 'Failure_Reason'] == 'no_primary_group_in_measurable_range'
    assert result['elements'].iloc[0].q_Area == pytest.approx(500., rel=.06)
    evidence = result['audit'][0]
    assert evidence['Accepted']
    assert any('Pm:L2' in x for x in evidence['Wide']['Interferent_Anchor_Extensions'])
    assert any('same_initial_shell_L2' in x for x in evidence['Wide']['Nuisance_Policies'])


def test_manual_reference_centers_remain_fixed_during_local_measurement():
    cfg = AnalysisConfig(find_peaks=(6.4,), fit_response=True)
    case = _case([LineCandidate(26, 'Fe', 'Kalpha1', 6.4, 8.)], {'Fe': 500.}, config=cfg)
    result = _fit(case)
    assert result['elements'].iloc[0].Quantification_Status == 'local_area_estimate'
    assert result['audit'][0]['Narrow']['Local_Shift_keV'] == 0.
    assert result['audit'][0]['Wide']['Local_Shift_keV'] == 0.


def test_suppressed_pending_element_returns_schema_correct_empty_measurement():
    case = _case([LineCandidate(26, 'Fe', 'Kalpha1', 6.4, 8.)], {'Fe': 500.}, statuses={'Fe': 'tentative'})
    case[0].candidates['Reportable'] = False
    result = _fit(case)
    assert result['elements'].empty
    assert {'Element', 'q_Area', 'q_Std', 'Quantification_Status'} <= set(result['elements'])
    assert result['covariance'].shape == (0, 0)


def test_reported_pending_peak_uses_net_area_even_with_zero_global_fit():
    lines = [LineCandidate(26, 'Fe', 'Kalpha1', 6.4, 8.),
             LineCandidate(30, 'Zn', 'Kalpha1', 8.64, 40.)]
    case = _case(lines, {'Fe': 500., 'Zn': 750.}, statuses={'Zn': 'tentative'}, supplied_q={'Zn': 0.})
    identification = case[0]
    identification.candidates['q_Fit'] = identification.fit.q
    identification.candidates['Quantification_Status'] = ['supported', 'not_estimable']
    local = _fit(case)
    density, reference = compute_relative_areal_density(identification, local_quantification=local)
    zinc = density.set_index('Element').loc['Zn']
    assert reference['Element'] == 'Zn'
    assert reference['fraction_denominator_elements'] == ['Fe', 'Zn']
    assert zinc.Element_Status == 'tentative' and zinc.q_Fit == 0.
    assert zinc.q_Area == pytest.approx(zinc.Area_Counts/zinc.Sensitivity_Sum)
    assert zinc.Relative_to_Reference == 1.
    assert zinc.Uncertainty_percent == pytest.approx(100*zinc.q_Std/zinc.q_Area)
    assert zinc.Fraction_among_Reported_Elements == pytest.approx(.6, rel=.08)
    assert 'conditional_on_pending_element_identity' in zinc.Quality_Flags
    assert density.set_index('Element').loc['Fe', 'Relative_to_Reference'] == pytest.approx(2/3, rel=.08)
    assert density.Quality_Flags.str.contains('conditional_on_pending_reference_identity').all()
    density, reference = compute_relative_areal_density(identification, 'Fe', local)
    assert reference['Element'] == 'Fe'
    assert density.set_index('Element').loc['Zn', 'Relative_to_Reference'] == pytest.approx(1.5, rel=.08)


def test_global_template_uses_largest_scale_as_auto_reference():
    lines = [LineCandidate(26, 'Fe', 'Kalpha1', 6.4, 8.),
             LineCandidate(30, 'Zn', 'Kalpha1', 8.64, 40.)]
    identification, *_ = _case(lines, {'Fe': 500., 'Zn': 750.})
    identification.fit.success = True
    identification.candidates['q_Fit'] = identification.fit.q
    identification.candidates['q_Std'] = [5., 50.]
    identification.candidates['Quantification_Status'] = 'supported'
    identification.candidates['Upper95_q'] = np.nan
    identification.qcov = np.diag(identification.candidates.q_Std**2)
    density, reference = compute_relative_areal_density(identification)
    assert reference['Element'] == 'Zn'
    assert density.Relative_to_Reference.tolist() == pytest.approx([2/3, 1.])
    expected_error = np.sqrt(5.**2 + (2/3)**2*50.**2)/750.
    assert density.Uncertainty_percent.tolist() == pytest.approx([100*expected_error/(2/3), 100*50./750.])


def test_fit_arrays_are_reviewable_and_add_up_to_total_model():
    result = _fit(_case([LineCandidate(26, 'Fe', 'Kalpha1', 6.4, 8.)], {'Fe': 500.}))
    assert len(result['fits']) == 1
    fit = result['fits'][0]
    assert np.allclose(fit['model'], fit['primary_counts']+fit['background']+fit['nuisance_counts'])
    assert len(fit['indices']) == len(fit['model'])
    assert np.all(fit['background'] > 0)
