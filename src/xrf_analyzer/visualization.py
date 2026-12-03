import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .candidate_reporting import PRIMARY, high_energy_matches_by_peak
from .element_prior import supported_for_reporting
from .response import line_model_center


def _peak_element_labels(result):
    identification = result['identification']
    fit = identification.fit
    candidates = identification.candidates
    symbols_by_status = {
        'supported': set(candidates.loc[supported_for_reporting(candidates), 'Element']),
        'tentative': set(candidates.loc[(candidates.Status == 'tentative') & candidates.Reportable, 'Element']),
    }
    regional_matches = result.get('summary', {}).get('high_energy_kalpha_evidence', [])
    regional_by_peak = high_energy_matches_by_peak(regional_matches)
    regional_only = {match['Element'] for match in regional_matches if match['Regional_Only']}
    pairs = identification.pairings.loc[identification.pairings.Group_Affinity > 0]
    symbols_by_peak = pairs.groupby('peak_id').Element.agg(set).to_dict()
    principal_by_peak = pairs.loc[pairs.Branch.isin(PRIMARY)].groupby('peak_id').Element.agg(set).to_dict()
    component_indices = {symbol: index for index, symbol in enumerate(fit.symbols)}
    energy, counts = result['energy'], result['counts']
    config = result['requested_config']
    labels_by_peak = {}

    for peak in result['peaks'].itertuples(index=False):
        paired = symbols_by_peak.get(peak.peak_id, set()) - regional_only
        regional = regional_by_peak.get(peak.peak_id, [])
        if not paired and not regional:
            continue
        center = peak.energy_keV
        if config.find_peaks is not None and config.find_peaks_axis == 'reference':
            center = center*(1+fit.energy_gain)+fit.delta
        pos = int(np.argmin(abs(energy-center)))
        peak_height = max(float(counts[pos]), 1.)
        labels = {'xy': (energy[pos], peak_height), 'supported': [], 'tentative': []}
        labels_by_peak[peak.peak_id] = labels

        # Keep labels from either former rule: a strong peak or a substantial share of its counts.
        for status, symbols in symbols_by_status.items():
            contributions = {symbol: fit.components[pos, component_indices[symbol]]
                             for symbol in paired & symbols & component_indices.keys()}
            if status == 'tentative':
                # A weak secondary fit tail should not label a strong peak from another element.
                principal = principal_by_peak.get(peak.peak_id, ())
                contributions = {symbol: value for symbol, value in contributions.items()
                                 if symbol in principal or value >= .1*peak_height}
            strongest = max(contributions.values(), default=0.)
            if strongest <= 0:
                continue
            minimum = .1*strongest if peak.approx_significance >= 10 else .1*max(strongest, peak_height)
            labels[status] = sorted((symbol for symbol, value in contributions.items() if value >= minimum),
                                    key=lambda symbol: (-contributions[symbol], symbol))
        for match in regional:
            if match['Element'] not in labels['tentative']:
                labels['tentative'].append(match['Element'])

    # A reportable tentative identity can have local evidence even when its global fitted area is zero.
    labeled_tentative = {symbol for labels in labels_by_peak.values() for symbol in labels['tentative']}
    unlabeled = symbols_by_status['tentative'] - labeled_tentative
    if unlabeled:
        matches = pairs.loc[pairs.Element.isin(unlabeled) & pairs.peak_id.isin(labels_by_peak)]
        best = (matches.assign(principal=matches.Branch.isin(PRIMARY))
                .sort_values(['principal', 'Group_Affinity', 'peak_id'], ascending=[False, False, True])
                .drop_duplicates('Element'))
        for match in best.itertuples(index=False):
            labels_by_peak[match.peak_id]['tentative'].append(match.Element)
    return labels_by_peak.values()


def _annotate_peak_elements(ax, result, *, fontsize, offset):
    for labels in _peak_element_labels(result):
        y_offset = offset
        for status, color in (('supported', 'black'), ('tentative', 'dimgray')):
            names = labels[status]
            if names:
                ax.annotate('/'.join(names), labels['xy'], xytext=(0, y_offset),
                            textcoords='offset points', ha='center', fontsize=fontsize, color=color)
                y_offset += fontsize + 3


def make_plots(result, out):
    fit, e, y = result['identification'].fit, result['energy'], result['counts']
    show_residual = result['requested_config'].pearson_residual_flag
    if show_residual:
        fig, (ax, res) = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                                     gridspec_kw={'height_ratios': [3, 1]}, constrained_layout=True)
    else:
        fig, ax = plt.subplots(figsize=(13, 6), constrained_layout=True)
    ax.step(e, y, where='mid', color='0.45', lw=.8, label='Observed raw counts')
    ax.plot(e, fit.model, color='black', lw=1.2, label='Total Poisson model')
    ax.plot(e, result['background0'], '--', color='tab:orange', lw=.9, label='SNIP initial background')
    ax.plot(e, fit.background, ':', color='tab:brown', lw=1.3, label='Fitted continuous background')
    if getattr(fit,'background_scale',None) is not None:
        ax.plot(e,fit.measured_background_counts,'--',color='tab:purple',lw=.9,
                label='Measured background (scale=%.4g)' % fit.background_scale)
    if np.any(fit.scatter > 0):
        ax.plot(e, fit.scatter, '-.', color='tab:gray', lw=1., label='Instrument / scattering')
    candidates = result['identification'].candidates.set_index('Element')
    colors = plt.get_cmap('tab20')
    visible = candidates.loc[candidates.Reportable & candidates.Status.ne('not_supported')].index
    display = sorted((i for i, symbol in enumerate(fit.symbols) if symbol in visible),
                     key=lambda i: fit.t[i], reverse=True)[:8]
    for rank, i in enumerate(display):
        symbol = fit.symbols[i]
        status = candidates.loc[symbol, 'Status']
        if fit.t[i] < max(5, y.sum()*1e-4):
            continue
        color = colors(rank % 20)
        style = '-' if status == 'supported' else '--'
        ax.plot(e, np.maximum(fit.components[:, i], 1e-5), lw=.9, linestyle=style, color=color, label='%s (%s)' % (symbol, status))
        strongest = sorted([l for l in result['identification'].fit_lines if l.symbol == symbol],
                           key=lambda l: l.sensitivity_cm2_g, reverse=True)[:2]
        for l in strongest:
            ax.axvline(line_model_center(l,fit), color=color, alpha=.25, lw=.6, linestyle=':')
    _annotate_peak_elements(ax, result, fontsize=8, offset=12)
    ax.set_yscale('symlog', linthresh=1)
    ax.set_ylim(bottom=0, top=max(3., float(max(y.max(), fit.model.max()))*2.5))
    ax.set_ylabel('Counts / channel')
    quality = result['summary']['analysis_status']
    ax.set_title('XRF joint spectrum fit | apparent thin-sample model | ' + quality.upper())
    ax.text(.01, .02, 'Up to 8 largest candidate components shown; all components in CSV',
            transform=ax.transAxes, fontsize=7, bbox=dict(facecolor='white', alpha=.8, edgecolor='none'))
    ax.legend(fontsize=7, ncol=3, loc='upper right')
    residual = (y-fit.model)/np.sqrt(fit.model)
    if show_residual:
        res.axhline(0, color='black', lw=.6)
        res.axhspan(-3, 3, color='0.9')
        res.plot(e, residual, lw=.7)
        res.set_ylabel('Pearson residual')
        res.set_xlabel('Energy (keV)')
    else:
        ax.set_xlabel('Energy (keV)')
    fig.savefig(out/'spectrum_fit.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 3), constrained_layout=True)
    ax.plot(e, residual, lw=.7)
    ax.axhline(0, color='black', lw=.6)
    ax.set(xlabel='Energy (keV)', ylabel='Pearson residual', title='Signed residuals of original counts')
    fig.savefig(out/'residuals.png', dpi=140)
    plt.close(fig)
    cal = result['calibration']
    channels = np.array([p['channel'] for p in cal.points])
    energies = np.array([p['energy_keV'] for p in cal.points])
    fig, (ax, rax) = plt.subplots(2, 1, figsize=(7, 6), sharex=True, constrained_layout=True)
    ax.scatter(channels, energies, label='Calibration points')
    ax.plot(channels, cal.energy(channels), label='Linear calibration')
    ax.set_ylabel('Energy (keV)')
    ax.legend()
    rax.axhline(0, color='black', lw=.6)
    rax.scatter(channels, cal.residuals_keV)
    rax.set(xlabel='Channel', ylabel='Residual (keV)')
    fig.savefig(out/'calibration.png', dpi=140)
    plt.close(fig)


def make_calcium_plot(result,out):
    fit=result['identification'].fit
    if 'Ca' not in fit.symbols:
        (out/'calcium_region.png').unlink(missing_ok=True)
        return
    e,y=result['energy'],result['counts']; roi=(e>=3.25)&(e<=4.65)
    if roi.sum()<5:return
    c=result['identification'].candidates.set_index('Element').loc['Ca']
    fig,(ax,res)=plt.subplots(2,1,figsize=(9,6),sharex=True,gridspec_kw={'height_ratios':[3,1]},constrained_layout=True)
    ax.step(e[roi],y[roi],where='mid',color='.35',label='Observed raw counts')
    ax.plot(e[roi],fit.model[roi],color='black',label='Full model')
    ax.plot(e[roi],fit.background[roi],':',label='Full-model background')
    ax.plot(e[roi],fit.components[roi,fit.symbols.index('Ca')],color='tab:blue',label='Ca model contribution')
    for family,branch in [('K alpha','Kalpha1'),('K beta','Kbeta1')]:
        lines=[l for l in result['identification'].fit_lines if l.symbol=='Ca' and l.branch==branch]
        if lines:
            center=line_model_center(lines[0],fit)
            ax.axvline(center,color='tab:blue',alpha=.45,linestyle='--')
            ax.text(center,.9*max(y[roi]),family,rotation=90,va='top',ha='right',fontsize=9)
    ax.set_title('Calcium low-energy evidence | identity: '+c.Status+' | density: '+c.Quantification_Status)
    ax.set_ylabel('Counts / channel');ax.set_ylim(bottom=0);ax.legend(fontsize=8)
    residual=(y-fit.model)/np.sqrt(fit.model)
    res.plot(e[roi],residual[roi]);res.axhline(0,color='black',lw=.6)
    res.set(xlabel='Calibrated observed energy (keV)',ylabel='Pearson residual')
    fig.savefig(out/'calcium_region.png',dpi=160);plt.close(fig)


def make_quantification_plots(result,out):
    local=result.get('local_quantification')
    fits=local.get('fits',[]) if local is not None else []
    if not fits:
        (out/'quantification_regions.png').unlink(missing_ok=True)
        return
    ncols=min(2,len(fits));nrows=(len(fits)+ncols-1)//ncols
    fig,axes=plt.subplots(nrows,ncols,figsize=(7*ncols,4*nrows),squeeze=False,constrained_layout=True)
    for ax,profile in zip(axes.ravel(),fits):
        ids=np.asarray(profile['indices'],dtype=int)
        energy=result['energy'][ids]
        symbol=profile['Element']
        row=local['elements'].set_index('Element').loc[symbol]
        ax.step(energy,result['counts'][ids],where='mid',color='.4',label='Observed raw counts')
        ax.plot(energy,profile['model'],color='black',lw=1.1,label='Local Poisson fit')
        ax.plot(energy,profile['primary_counts'],color='tab:blue',label='Primary peak group')
        ax.plot(energy,profile['background'],':',color='tab:brown',label='Local background')
        ax.plot(energy,profile['nuisance_counts'],'--',color='tab:orange',label='Neighbouring groups')
        ax.set(title='%s: %s\nA/S = %.5g +/- %.2g' % (symbol,row.Selected_Branches,row.q_Area,row.q_Std),
               xlabel='Energy (keV)',ylabel='Counts / channel',ylim=(0,None))
        ax.legend(fontsize=7)
    for ax in axes.ravel()[len(fits):]:ax.set_visible(False)
    fig.suptitle('Primary peak area / sensitivity | apparent relative density',fontsize=13)
    fig.savefig(out/'quantification_regions.png',dpi=150)
    plt.close(fig)


def make_elements_plot(result,out):
    """Observed raw counts with supported and tentative elemental labels."""
    from pathlib import Path
    e,y=result['energy'],result['counts']
    fig,ax=plt.subplots(figsize=(13,6),constrained_layout=True)
    ax.step(e,y,where='mid',color='.25',lw=.9,label='Observed raw count')
    _annotate_peak_elements(ax, result, fontsize=9, offset=9)
    ax.set_yscale('symlog',linthresh=1)
    ax.set_ylim(0,max(3.,float(np.max(y))*3.))
    ax.set(xlabel='Energy (keV)',ylabel='Counts / channel')
    ax.legend(loc='upper right')
    name=Path(result['summary']['input_files']['sample_spectrum']['path']).stem
    fig.savefig(out/(name+'_elements.png'),dpi=160)
    plt.close(fig)
