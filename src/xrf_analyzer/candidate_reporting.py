"""Conservative pending-list selection, independent of the global fit.

The evidence sources are different conditional tests, not calibrated p-values.
An unresolved shared peak may support alternative interpretations.
No candidate status or globally fitted parameter is modified.
"""
import numpy as np

from .peak_detection import high_energy_mask, peak_candidate_threshold
from .response import FWHM_FACTOR, sigma_kev, line_model_center


PRIMARY = {'Kalpha1', 'Kalpha2', 'Lalpha1', 'Lalpha2', 'Malpha1'}
PENDING = {'tentative', 'ambiguous', 'unidentifiable'}


def pending_for_reporting(candidates):
    has_peak_evidence = (candidates.q_Fit.notna() if 'q_Fit' in candidates else candidates.Element.notna())
    return (candidates.Status.isin(PENDING) & candidates.get('Reportable', True)
            & (has_peak_evidence | candidates.get('Principal_Peak_Observed_For_Possibility', False)))


def review_high_energy_kalpha(identification, lines, peaks, counts, energy, edges, config):
    """Profile high-energy K-alpha doublets independently of the fitted L shell."""
    fit = identification.fit
    if not fit.success or config.find_peaks is not None:
        return []
    observed = peaks.loc[high_energy_mask(peaks.energy_keV)
                         & (peaks.approx_significance >= peak_candidate_threshold(peaks.energy_keV, config))
                         & ~peaks.quality_flags.str.contains('broad_structure|roi_truncated')]
    if observed.empty:
        return []

    alpha_by_symbol = {}
    for line in lines:
        if line.branch in ('Kalpha1', 'Kalpha2') and high_energy_mask(line.energy_keV):
            alpha_by_symbol.setdefault(line.symbol, []).append(line)
    if not alpha_by_symbol:
        return []
    from .local_quantification import _groups, _profile
    groups = _groups(identification, config, edges)
    matches = []
    status = identification.candidates.set_index('Element').Status
    for symbol, alpha in sorted(alpha_by_symbol.items()):
        if len(alpha) < 2 or symbol == config.tube_target or status.get(symbol) not in ('not_supported', 'tentative'):
            continue
        weights = np.array([line.sensitivity_cm2_g for line in alpha])
        strength = float(weights.sum())
        weights /= strength
        centers = np.array([line_model_center(line, fit) for line in alpha])
        sigmas = np.array([sigma_kev(line.energy_keV, config) for line in alpha])*fit.resolution_scale
        center = float(weights @ centers)
        width = FWHM_FACTOR*np.sqrt(weights @ (sigmas**2 + (centers-center)**2))
        nearby = observed.loc[abs(observed.energy_keV-center) <= .5*width]
        if nearby.empty:
            continue
        peak = nearby.loc[abs(nearby.energy_keV-center).idxmin()]
        target = {'Element': symbol, 'Z': alpha[0].Z, 'lines': alpha, 'weights': weights,
                  'centers': centers, 'sigmas': sigmas, 'S': strength,
                  'expected': float(peak.net_area_counts), 'confirmed': True, 'auxiliary': False,
                  'Branches': '+'.join(line.branch for line in alpha)}
        neighbours = [group for group in groups if group['Element'] != symbol]
        narrow, wide = (_profile(target, [target]+neighbours, counts, energy, edges, config, radius,
                                 background_scale=fit.background_scale or 0.) for radius in (4., 6.))
        if not narrow['Success'] or not wide['Success']:
            continue
        evidence = min(narrow['DeltaDeviance'], wide['DeltaDeviance'])
        if (evidence < max(9., config.possible_min_delta_deviance) or wide['Response_At_Boundary']
                or max(narrow['Deviance_per_dof'], wide['Deviance_per_dof']) > config.max_deviance_per_dof
                or abs(narrow['Area_Counts']-wide['Area_Counts']) > .5*wide['Area_Counts']):
            continue
        matches.append({'Element': symbol, 'Peak_ID': int(peak.peak_id), 'Observed_Centroid_keV': float(peak.energy_keV),
                        'Expected_Centroid_keV': center, 'Branches': target['Branches'], 'DeltaDeviance': evidence,
                        'Narrow_DeltaDeviance': narrow['DeltaDeviance'], 'Wide_DeltaDeviance': wide['DeltaDeviance'],
                        'Regional_Only': bool(status[symbol] == 'not_supported'),
                        'Method': 'local_high_energy_Kalpha_doublet_both_windows; tentative_only'})
    return matches


def regional_matches_by_peak(summary, tentative_symbols):
    by_peak = {}
    matches = summary.get('high_energy_kalpha_evidence', []) + [
        match for match in summary.get('low_z_measured_background_kalpha_reviews', []) if match['Tentative_Match']]
    for match in matches:
        if match['Element'] in tentative_symbols:
            by_peak.setdefault(match['Peak_ID'], []).append(match)
    return by_peak


def filter_possible_candidates(candidates, identification, peaks, config, regional_matches=()):
    result = candidates.copy()
    floor = config.possible_min_delta_deviance
    result['Possible_Reporting_Evidence'] = np.nan
    result['Possible_Reporting_Evidence_Source'] = ''
    result['Principal_Peak_Observed_For_Possibility'] = False
    regional = {match['Element']: match for match in regional_matches}
    if floor == 0 and not regional:
        return result
    fit = identification.fit
    usable = peaks.loc[~peaks.quality_flags.str.contains('broad_structure')].copy()
    observed = usable.get('observed_energy_keV', usable.energy_keV).to_numpy()
    if (config.find_peaks is not None and config.find_peaks_axis == 'reference'
            and 'observed_energy_keV' not in usable):
        observed = observed*(1+fit.energy_gain)+fit.delta
    scores = usable.approx_significance.to_numpy()
    thresholds = peak_candidate_threshold(observed, config)
    calcium_alpha = next((review for review in getattr(identification, 'low_z_evidence', ()) or ()
                          if review['Element'] == 'Ca'), {})
    for index, row in result.iterrows():
        if row.Status not in PENDING or not row.Reportable:
            continue
        if row.Element in regional:
            match = regional[row.Element]
            result.loc[index, 'Possible_Reporting_Evidence'] = match['DeltaDeviance']
            result.loc[index, 'Possible_Reporting_Evidence_Source'] = match.get(
                'Evidence_Source', 'high_energy_Kalpha_doublet_both_local_windows')
            result.loc[index, 'Principal_Peak_Observed_For_Possibility'] = True
            continue
        if floor == 0 or row.q_Fit is None or not np.isfinite(row.q_Fit):
            continue
        primary = [l for l in identification.fit_lines if l.symbol == row.Element and l.branch in PRIMARY]
        matched = np.zeros(len(usable), dtype=bool)
        for line in primary:
            radius = .5*FWHM_FACTOR*float(sigma_kev(line.energy_keV, config))*fit.resolution_scale
            matched |= abs(observed-line_model_center(line, fit)) <= radius
        anchored = bool(np.any(matched & (scores >= thresholds)))
        evidence = []
        if row.DeltaDeviance is not None and np.isfinite(row.DeltaDeviance):
            evidence.append((float(row.DeltaDeviance), 'global_element_deletion'))
        for item in identification.branch_evidence or []:
            if item['Element'] != row.Element or 'alpha' not in item['Branches']:
                continue
            values = [item.get('Branch_DeltaDeviance'), item.get('Wide_Window_Branch_DeltaDeviance')]
            if all(v is not None and np.isfinite(v) for v in values):
                evidence.append((min(values), 'principal_group_both_local_windows'))
        # A Kalpha comparison anchored by other peaks can be strong enough
        # for a tentative label before it reaches the supported threshold.
        if (row.Element == 'Ca' and row.Status == 'tentative' and calcium_alpha.get('Calibration_Anchored')
                and calcium_alpha.get('Kalpha_Response_Reliable') and not calcium_alpha.get('Local_Window_Shape_Mismatch')
                and not calcium_alpha.get('Kbeta_Strongly_Contradicted')
                and calcium_alpha.get('Kalpha_Share_vs_Strongest_Interferent', 0.) >= config.low_z_min_kalpha_share):
            values = [calcium_alpha.get(key) for key in ('Kalpha_DeltaDeviance', 'Wide_Kalpha_DeltaDeviance')]
            if all(v is not None and np.isfinite(v) for v in values):
                evidence.append((min(values), 'calcium_Kalpha_both_anchored_local_windows'))
        for review in identification.uncertainty_info.get('low_z_counterfactual_reviews', []):
            if review['Element'] != row.Element or not review.get('Recovered_Possible_Interpretation'):
                continue
            alpha = review['Counterfactual_Kalpha_Evidence']
            values = [review['Counterfactual_Element_DeltaDeviance'],
                      alpha.get('Kalpha_DeltaDeviance'), alpha.get('Wide_Kalpha_DeltaDeviance')]
            if all(v is not None and np.isfinite(v) for v in values):
                evidence.append((min(values), 'counterfactual_conditional_interpretation_only'))
        # Exactly collinear templates may each have zero deletion gain. A
        # strong shared *observed* primary still warrants an unresolved group.
        collinear = any(row.Element in pair['elements'] and pair.get('weighted_cosine', 0.) >= config.correlation_threshold
                        for pair in identification.overlap_pairs)
        if row.Status == 'unidentifiable' and collinear and anchored:
            evidence.append((float(np.max(scores[matched])**2), 'observed_primary_of_unresolved_group'))
        gain, source = max(evidence, key=lambda v: v[0]) if evidence else (0., 'no_valid_evidence')
        result.loc[index, 'Possible_Reporting_Evidence'] = gain
        result.loc[index, 'Possible_Reporting_Evidence_Source'] = source
        result.loc[index, 'Principal_Peak_Observed_For_Possibility'] = anchored
        if not anchored or gain < floor:
            result.loc[index, 'Reportable'] = False
            result.loc[index, 'Reporting_Reason'] = 'possible_requires_observed_principal_peak_and_evidence_floor; hypothesis_retained_in_diagnostics'
    return result
