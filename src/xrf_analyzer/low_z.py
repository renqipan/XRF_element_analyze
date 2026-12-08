"""K-alpha-dominant identification without treating weak K-beta as a veto."""
from copy import copy
from functools import partial

import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy
from .response import FWHM_FACTOR, gaussian_response, sigma_kev, line_model_center


SAMPLE_BLANK_MIN_DELTA_DEVIANCE = 2.71


def _refined_alpha_profile(symbol, alpha, lines, counts, energy, edges, fit, config, radius,
                           *, excluded_interferent=None):
    """Profile interference and local response under both identity hypotheses."""
    from types import SimpleNamespace
    import pandas as pd
    from .local_quantification import _groups, _profile
    provisional = []
    for j, other in enumerate(fit.symbols):
        component = fit.matrix[:, j]*fit.t[j]
        strong = np.sqrt(np.sum(component**2/fit.model)) >= np.sqrt(config.support_delta_deviance)
        anchored = other in getattr(config, '_branch_confirmed_symbols', set())
        provisional.append({'Element': other, 'Status': 'supported' if strong and anchored else 'tentative'})
    groups = _groups(SimpleNamespace(fit=fit, fit_lines=lines, candidates=pd.DataFrame(provisional)), config, edges)
    strength = sum(l.sensitivity_cm2_g for l in alpha)
    target = {'Element': symbol, 'Z': alpha[0].Z, 'lines': alpha,
              'weights': np.array([l.sensitivity_cm2_g/strength for l in alpha]), 'S': strength,
              'centers': np.array([line_model_center(l, fit) for l in alpha]),
              'sigmas': np.array([float(sigma_kev(l.energy_keV, config))*fit.resolution_scale for l in alpha]),
              'expected': fit.q[fit.symbols.index(symbol)]*strength,
              'confirmed': True, 'auxiliary': False, 'Branches': '+'.join(l.branch for l in alpha)}
    branches = {l.branch for l in alpha}
    neighbours = [g for g in groups if g['Element'] != excluded_interferent and not (
                  g['Element'] == symbol and any(l.branch in branches for l in g['lines']))]
    neighbours = [dict(g, confirmed=True) if g['Element'] == symbol and not g['auxiliary'] else g
                  for g in neighbours]
    result = _profile(target, [target]+neighbours, counts, energy, edges, config, radius,
                      background_scale=getattr(fit, 'background_scale', 0.) or 0.)
    if not result['Success']:
        return None
    return {'delta': result['DeltaDeviance'], 'area': result['Area_Counts'], 'S': strength,
            'area_std': result['q_Fisher_Std']*strength*np.sqrt(max(1., result['Deviance_per_dof'])),
            'local_shift': result['Local_Shift_keV'], 'width_scale': result['Local_Width_Scale'],
            'deviance_per_dof': result['Deviance_per_dof'],
            'response_at_boundary': result['Response_At_Boundary']}


def _alpha_profile(lines, counts, energy, edges, fit, index, config, radius):
    centers=[line_model_center(l,fit) for l in lines]
    sigmas=[float(sigma_kev(l.energy_keV,config))*fit.resolution_scale for l in lines]
    ids=np.flatnonzero((energy>=min(c-radius*s for c,s in zip(centers,sigmas))) &
                       (energy<=max(c+radius*s for c,s in zip(centers,sigmas))))
    if len(ids)<7:return None
    a,b=ids[0],ids[-1]+1; y=counts[a:b];e=energy[a:b]
    template=sum(l.sensitivity_cm2_g*gaussian_response(edges[a:b+1],c,s)
                 for l,c,s in zip(lines,centers,sigmas))
    total_s=sum(l.sensitivity_cm2_g for l in lines);p=template/total_s
    other=np.maximum(fit.model[a:b]-fit.background[a:b]-fit.components[a:b,index],0.)
    h=np.column_stack([np.ones(len(e)),(e-e.mean())/max(np.ptp(e),1e-9)])
    scale=max(float(y.sum()),10.)
    reference=getattr(fit,'background_observed_counts',None)
    reference=reference[a:b] if reference is not None else None
    alpha=getattr(fit,'background_scale',0.) or 0.
    def solve(null=False):
        def obj(v):
            bg=np.exp(h@v[1:]);mu=np.maximum(other+bg+v[0]*scale*p,1e-12);r=1-y/mu
            loss=float(np.sum(mu-xlogy(y,mu)))
            if reference is not None:
                from .measured_background import profile_background
                prof=profile_background(y,mu,alpha,reference)
                loss=prof['nll'];r=prof['signal_gradient']
            return loss,np.r_[scale*(p@r),(bg[:,None]*h).T@r]
        bounds=[(0.,0.) if null else (0.,None),(-8.,15.),(-4.,4.)]
        return minimize(obj,[0. if null else .5,np.log(max(np.percentile(y,30),.2)),0.],jac=True,
                        bounds=bounds,method='L-BFGS-B',options={'maxiter':700,'ftol':1e-12,'maxls':40})
    full,null=solve(),solve(True)
    if not full.success or not null.success:return None
    return {'delta':max(0.,2*(null.fun-full.fun)),'area':float(full.x[0]*scale),'S':total_s}


def _calibration_anchored(symbol, matched_ids, peaks, pairs, energy, fit, config):
    # Response must be fixed by an explicit calibration assumption or by other
    # observed strong branches; a single free-shift peak cannot confirm itself.
    anchor_points=[]
    for other in fit.symbols:
        if other==symbol:continue
        j=fit.symbols.index(other);component=fit.matrix[:,j]*fit.t[j]
        info=float(np.sqrt(np.sum(component**2/fit.model)))
        if info<config.candidate_threshold_sigma:continue
        candidate=pairs.loc[(pairs.Element==other)&(pairs.Group_Affinity>=.5)
                            & ~pairs.peak_id.isin(matched_ids)]
        if 'Strength_Source' in candidate:
            candidate=candidate.loc[candidate.Strength_Source!='unscaled_auxiliary_shell']
        anchors=peaks.loc[peaks.peak_id.isin(candidate.peak_id)
                          & ~peaks.quality_flags.str.contains('broad_structure')]
        for anchor in anchors.itertuples(index=False):
            radius=2*float(sigma_kev(anchor.energy_keV,config))*fit.resolution_scale
            roi=abs(energy-anchor.energy_keV)<=radius
            local_info=float(np.sqrt(np.sum(component[roi]**2/fit.model[roi])))
            if local_info>=config.candidate_threshold_sigma:
                anchor_points.append(float(anchor.energy_keV))
    return not config.fit_response or (len(set(anchor_points))>=2 and
           (not fit.gain_fitted or np.ptp(anchor_points)>=1.))


def _calcium_overlap_review(identification, row, center, sigma, energy, config, profiles):
    """Test Ca's conditional interpretation against its strongest unresolved rival."""
    fit = identification.fit
    core = abs(energy-center) <= 2.*sigma
    rivals = set(row.OverlapElements.split(','))
    contributions = {symbol: float(fit.components[core, index].sum())
                     for index, symbol in enumerate(fit.symbols) if symbol in rivals and symbol != 'Ca'}
    if not contributions or max(contributions.values()) <= 0.:
        return None
    rival = max(contributions, key=contributions.get)
    candidate = identification.candidates.set_index('Element').loc[rival]
    if (candidate.Status != 'not_supported' or candidate.NumIndependentEvidenceRegions != 0
            or rival in getattr(config, '_branch_confirmed_symbols', set())):
        return None

    sample, joint = profiles(excluded_interferent=rival)
    if any(profile is None for profile in sample+joint):
        return None
    shape_delta = min(profile['delta'] for profile in sample)
    blank_delta = min(profile['delta'] for profile in joint)
    passed = (shape_delta >= max(config.low_z_kalpha_min_delta, config.possible_min_delta_deviance)
              and blank_delta >= SAMPLE_BLANK_MIN_DELTA_DEVIANCE and all(profile['deviance_per_dof'] <= config.max_deviance_per_dof
                                             for profile in sample+joint))
    return {'Excluded_Interferent': rival, 'Sample_Profiles': sample, 'Sample_Blank_Profiles': joint,
            'DeltaDeviance': shape_delta, 'Sample_Blank_DeltaDeviance': blank_delta, 'Tentative_Match': bool(passed)}


def review_measured_background_kalpha(identification, peaks, counts, energy, edges, config):
    """Review weak sample/blank separation at a fixed, independently aligned response."""
    fit = identification.fit
    if (not config.low_z_kalpha or config.find_peaks is not None or not fit.success
            or fit.background_scale is None or fit.background_scale <= 0.):
        return []
    observed = peaks.loc[(peaks.approx_significance >= config.candidate_threshold_sigma)
                         & ~peaks.quality_flags.str.contains('broad_structure|roi_truncated')]
    if observed.empty:
        return []
    fixed = copy(config)
    fixed.fit_response = False
    sample_only = copy(fixed)
    sample_only._background_counts = None
    candidates = identification.candidates
    eligible = candidates.loc[(candidates.Z <= config.low_z_max_z)
                              & candidates.Status.isin(['not_supported', 'tentative'])
                              & candidates.Element.isin(fit.symbols)]
    contradicted = {row['Element'] for row in identification.low_z_evidence
                    if row.get('Kbeta_Strongly_Contradicted')}
    calcium_alpha = next((row for row in identification.low_z_evidence if row['Element'] == 'Ca'), {})
    pairs = identification.pairings
    lines = identification.fit_lines
    reviews = []
    for row in eligible.itertuples(index=False):
        if row.Element == config.tube_target or row.Element in contradicted:
            continue
        symbol = row.Element
        alpha = [line for line in lines if line.symbol == symbol and line.branch in ('Kalpha1', 'Kalpha2')]
        if not alpha:
            continue
        weights = [line.sensitivity_cm2_g for line in alpha]
        center = float(np.average([line_model_center(line, fit) for line in alpha], weights=weights))
        sigma = float(sigma_kev(center, config))*fit.resolution_scale
        nearby = observed.loc[abs(observed.energy_keV-center) <= .5*FWHM_FACTOR*sigma]
        if nearby.empty or not _calibration_anchored(symbol, set(nearby.peak_id), peaks, pairs, energy, fit, config):
            continue
        peak = nearby.loc[abs(nearby.energy_keV-center).idxmin()]
        # Keep at least nine channels available to the local profiler on
        # coarse MCA grids, where a four-sigma window can contain only seven.
        narrow = max(4., 4.5*float(np.median(np.diff(edges)))/sigma)
        radii = (narrow, max(6., narrow+1.))
        profile = partial(_refined_alpha_profile, symbol, alpha, lines, counts, energy, edges, fit)

        def profiles(*, excluded_interferent=None):
            return tuple([profile(settings, radius, excluded_interferent=excluded_interferent) for radius in radii]
                         for settings in (sample_only, fixed))

        sample_profiles, joint_profiles = profiles()
        successful = all(profile is not None for profile in sample_profiles+joint_profiles)
        if successful:
            shape_delta = min(profile['delta'] for profile in sample_profiles)
            blank_delta = min(profile['delta'] for profile in joint_profiles)
            good_shape = all(profile['deviance_per_dof'] <= config.max_deviance_per_dof
                             for profile in sample_profiles+joint_profiles)
        else:
            shape_delta = blank_delta = None
            good_shape = False
        # Require a strong resolved feature even under interference. The fixed
        # sample/blank comparison uses a weaker one-sided screening threshold;
        # a pass can only report a possible identity with uncertain origin.
        reportable = (good_shape and shape_delta >= max(config.low_z_kalpha_min_delta, config.possible_min_delta_deviance)
                      and blank_delta >= SAMPLE_BLANK_MIN_DELTA_DEVIANCE)
        alternative = None
        source = 'fixed_low_Z_Kalpha_shape_and_measured_blank'
        if (symbol == 'Ca' and row.Status == 'tentative' and good_shape
                and shape_delta >= config.possible_min_delta_deviance and blank_delta < SAMPLE_BLANK_MIN_DELTA_DEVIANCE
                and calcium_alpha.get('Kalpha_Share_vs_Strongest_Interferent', 1.) < config.low_z_min_kalpha_share):
            alternative = _calcium_overlap_review(identification, row, center, sigma, energy, config, profiles)
            if alternative and alternative['Tentative_Match']:
                reportable = True
                source = 'calcium_Kalpha_conditional_on_unconfirmed_interference'
        reviews.append({'Element': symbol, 'Peak_ID': int(peak.peak_id),
                        'Observed_Centroid_keV': float(peak.energy_keV), 'Expected_Centroid_keV': center,
                        'Branches': '+'.join(line.branch for line in alpha), 'DeltaDeviance': shape_delta,
                        'Sample_Blank_DeltaDeviance': blank_delta, 'Sample_Profiles': sample_profiles,
                        'Sample_Blank_Profiles': joint_profiles,
                        'Regional_Only': row.Status == 'not_supported' or bool(alternative and alternative['Tentative_Match']),
                        'Tentative_Match': bool(reportable), 'Evidence_Source': source,
                        'Unconfirmed_Interferent_Review': alternative,
                        'Method': 'fixed_response_low_Z_Kalpha; sample_blank_origin_uncertain'})
    return reviews


def assess_low_z_kalpha(symbol, lines, peaks, pairs, ranking, counts, energy, edges,
                         fit, config, branch_details, *, profile_response=True):
    own=[l for l in lines if l.symbol==symbol]
    if not own or own[0].Z>config.low_z_max_z or not config.low_z_kalpha:
        return {'Element':symbol,'Applicable':False,'Eligible':False}
    alpha=[l for l in own if l.branch in ('Kalpha1','Kalpha2')]
    result={'Element':symbol,'Z':own[0].Z,'Applicable':bool(alpha),'Eligible':False,
            'Method':'low_Z_Kalpha_dominant; weak_Kbeta_not_required','Reasons':[]}
    if not alpha or symbol not in fit.symbols:return result
    index=fit.symbols.index(symbol)
    matched=pairs.loc[(pairs.Element==symbol)&pairs.Branch.isin(['Kalpha1','Kalpha2'])&(pairs.Group_Affinity>=.5)]
    matched_ids=set(matched.peak_id.astype(int))
    usable=peaks.loc[peaks.peak_id.isin(matched_ids) & ~peaks.quality_flags.str.contains('broad_structure')]
    if usable.empty:
        result['Reasons'].append('No precise observed Kalpha match');return result
    anchored = _calibration_anchored(symbol, matched_ids, peaks, pairs, energy, fit, config)
    result['Calibration_Anchored']=bool(anchored)
    if not anchored:result['Reasons'].append('A lone Kalpha cannot identify its own free calibration')
    severe = (profile_response and getattr(fit, 'deviance', 0.)/max(len(counts)-getattr(fit, 'n_parameters', 0), 1)
              > config.max_deviance_per_dof)
    if severe:
        narrow = _refined_alpha_profile(symbol,alpha,lines,counts,energy,edges,fit,config,4.)
        wide = _refined_alpha_profile(symbol,alpha,lines,counts,energy,edges,fit,config,6.)
    else:
        narrow=_alpha_profile(alpha,counts,energy,edges,fit,index,config,4.)
        wide=_alpha_profile(alpha,counts,energy,edges,fit,index,config,6.)
    result['Local_Response_And_Interference_Profiled'] = severe
    if narrow is None or wide is None:
        result['Reasons'].append('Kalpha profile/background fitting failed');return result
    min_delta=min(narrow['delta'],wide['delta'])
    result.update(Kalpha_DeltaDeviance=narrow['delta'],Wide_Kalpha_DeltaDeviance=wide['delta'],
                  Kalpha_Area_Counts=narrow['area'])
    if severe:
        result['Local_Kalpha_Profiles'] = {'Narrow': narrow, 'Wide': wide}
    strong=min_delta>=config.low_z_kalpha_min_delta
    if not strong:result['Reasons'].append('Insufficient robust Kalpha evidence')
    # The wider continuum can include an acquisition-edge distortion or a
    # remote unmodelled structure. Require a good local fit and consistent
    # positive areas in both windows, rather than interpreting that remote
    # mismatch as absence of an otherwise well measured principal peak.
    area_consistent = not severe or abs(narrow['area']-wide['area']) <= max(
        .25*max(narrow['area'], wide['area']),
        3*np.hypot(narrow['area_std'], wide['area_std']))
    # Overdispersion is a model/quantitative warning, not proof that a stable
    # principal peak is absent. Its effect on area errors is retained above
    # and by local quantification. Do not reinstate a whole-window quality veto
    # on identity after measuring positive evidence in both windows.
    result['Local_Window_Shape_Mismatch'] = bool(severe and any(
        p['deviance_per_dof'] > config.max_deviance_per_dof for p in (narrow, wide)))
    shape_reliable = not severe or (area_consistent and
        all(not p['response_at_boundary'] for p in (narrow, wide)))
    result['Kalpha_Response_Reliable'] = bool(shape_reliable)
    if not shape_reliable:
        result['Reasons'].append('Local Kalpha areas are unstable or response reaches bounds')
    # Do not use single-region support if another fitted element contributes a
    # comparable amount within the Kalpha core. The multi-line route is unchanged.
    core=np.zeros(len(energy),bool)
    for l in alpha:
        core |= abs(energy-line_model_center(l,fit))<2*float(sigma_kev(l.energy_keV,config))*fit.resolution_scale
    own_signal=float(fit.components[core,index].sum())
    rival_signal=max([float(fit.components[core,j].sum()) for j in range(len(fit.symbols)) if j!=index]+[0.])
    share=own_signal/max(own_signal+rival_signal,1e-20)
    unique=share>=config.low_z_min_kalpha_share
    result['Kalpha_Share_vs_Strongest_Interferent']=share
    if not unique:result['Reasons'].append('Kalpha has a comparable fitted elemental interference')
    beta=[l for l in own if l.branch.startswith('K') and l not in alpha]
    predicted=np.zeros(len(energy));current=np.zeros(len(energy))
    q_alpha=.5*(narrow['area']/narrow['S']+wide['area']/wide['S'])
    for l in beta:
        response=gaussian_response(edges,line_model_center(l,fit),float(sigma_kev(l.energy_keV,config))*fit.resolution_scale)
        predicted+=q_alpha*l.sensitivity_cm2_g*response
        current+=fit.q[index]*l.sensitivity_cm2_g*response
    score=float(np.sqrt(np.sum(predicted**2/np.maximum(fit.model-current+predicted,1e-12))))
    beta_rows=[d for d in branch_details if d['Family']=='K' and 'Kalpha' not in d['Branches']]
    # A deletion test measures independent evidence, not absence. A beta hidden
    # under another element may have zero independent gain despite being there.
    # Claim a strong contradiction only if even the *raw* count budget cannot
    # accommodate its predicted beta area, without subtracting a fixed rival.
    beta_mask = np.zeros(len(energy), dtype=bool)
    for line in beta:
        beta_mask |= abs(energy-line_model_center(line,fit)) <= 2.5*float(sigma_kev(line.energy_keV,config))*fit.resolution_scale
    raw_beta = float(counts[beta_mask].sum())
    raw_budget = raw_beta+config.low_z_beta_visibility_sigma*np.sqrt(raw_beta+1.)
    expected_beta = float(predicted[beta_mask].sum())
    clearly_missing=bool(expected_beta > raw_budget and score>=config.low_z_beta_visibility_sigma and beta_rows and all(
        not d['Group_Observed'] and not d.get('Robust_Group_Observed',False)
        and d['Tied_vs_Free_DeltaDeviance']>=9 for d in beta_rows))
    result.update(Expected_Kbeta_Information_Score=score,Kbeta_Strongly_Contradicted=clearly_missing,
                  Expected_Kbeta_Counts_In_Observed_Region=expected_beta, Raw_Kbeta_Count_Budget=raw_budget,
                  Kbeta_Independently_Required=False)
    if clearly_missing:result['Reasons'].append('Kbeta should be detectable but its absence contradicts the family model')
    result['Eligible']=bool(anchored and strong and unique and shape_reliable and not clearly_missing)
    return result
