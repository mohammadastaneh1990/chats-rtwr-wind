"""Figure 8. Recalculate both ensemble spectra from the half-hour sonic spectra."""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from chats_data import read_records, save_figure
from anisotropy import half_hours, threshold

def stationary_ratio_bootstrap(numerator, weight, block_length, draws, rng):
    """Exact stationary-bootstrap ratios using circular run prefix sums.

    A bootstrap series has len(numerator) regularly spaced calendar slots.
    Each run has a uniform start and geometric length with mean block_length.
    The final run is truncated to the original series length. Prefix sums give
    precisely the same sums as explicitly indexing every resampled slot.
    Missing observations contribute zero to both sums, not zero spectral power.
    Chunk size is a memory setting only and imposes no scientific restriction.
    """
    size = len(numerator)
    b = max(1.0, float(block_length))  # Geometric lengths must be at least one.
    px = np.r_[0.0, np.cumsum(np.tile(numerator, 2))]
    pw = np.r_[0.0, np.cumsum(np.tile(weight, 2))]
    result = np.empty(draws)
    for first in range(0, draws, 200):
        count = min(200, draws-first)
        # This allocation estimate does not truncate any replicate: unfinished
        # series are extended below until they reach size calendar slots.
        runs = min(size, int(np.ceil(size/b + 8*np.sqrt(size/b) + 16)))
        lengths = rng.geometric(1/b, size=(count, runs))
        starts = rng.integers(0, size, size=(count, runs))
        before = lengths.cumsum(axis=1) - lengths
        used = np.minimum(lengths, np.maximum(size-before, 0))
        sx = (px[starts+used]-px[starts]).sum(axis=1)
        sw = (pw[starts+used]-pw[starts]).sum(axis=1)
        remaining = np.maximum(size-lengths.sum(axis=1), 0)
        while np.any(remaining):
            active = np.flatnonzero(remaining)
            start = rng.integers(0, size, len(active))
            length = np.minimum(rng.geometric(1/b, len(active)), remaining[active])
            sx[active] += px[start+length]-px[start]
            sw[active] += pw[start+length]-pw[start]
            remaining[active] -= length
        result[first:first+count] = np.divide(
            sx, sw, out=np.full(count, np.nan), where=sw>0)
    return result



def spectral_statistics(recompute_intervals=False):
    w = half_hours().set_index('window_time').sort_index()
    native = read_records('spectrum')
    curves = native.pivot(index='window_time', columns='frequency_n', values='variance_spectrum').sort_index()
    w = w.loc[curves.index]
    variance = native.groupby('window_time').sonic_variance.first().reindex(w.index)
    summary = read_records('spectral_summary').rename(columns={'frequency_n':'n', 'spectral_mean':'mean'})
    seeds = np.random.SeedSequence(20261116).spawn(4 * curves.shape[1])
    calendar = pd.date_range(w.index.min(), w.index.max(), freq='30min')
    results = []
    for norm in ('variance', 'ustar2'):
        y = curves if norm == 'variance' else curves.mul(variance / w.ustar**2, axis=0)
        for group in ('higher', 'lower'):
            group_rows = w.group.eq(group)
            part = summary.loc[(summary.normalization==norm) & (summary.group==group)].sort_values('n').copy()
            subset = y.loc[group_rows]
            np.testing.assert_array_equal(part.n, subset.columns)
            np.testing.assert_array_equal(part.contributing_windows, subset.count())
            mean = subset.mean().to_numpy()
            np.testing.assert_allclose(part['mean'], mean, rtol=2e-12, atol=1e-14, equal_nan=True)
            part['mean'] = mean
            if recompute_intervals:
                slots = subset.reindex(calendar)
                for j, (i, row) in enumerate(part.iterrows()):
                    if pd.isna(row.used_block_halfhours):
                        continue
                    values = slots.iloc[:,j].to_numpy()
                    finite = np.isfinite(values)
                    rng = np.random.default_rng(seeds[len(results)*len(part) + j])
                    draws = stationary_ratio_bootstrap(np.where(finite, values, 0.), finite.astype(float),
                                                       row.used_block_halfhours, 10000, rng)
                    bounds = np.nanquantile(draws, [.025,.975])
                    np.testing.assert_allclose(bounds, [row.ci_lower, row.ci_upper], rtol=2e-10, atol=1e-12)
                    part.loc[i, ['ci_lower','ci_upper']] = bounds
            results.append(part)
    data = pd.concat(results, ignore_index=True)
    minimum = data.groupby(['normalization','n']).contributing_windows.transform('min')
    for k in (25,50,75):
        data[f'keep_{k}'] = minimum >= k
    return data, threshold(w.median_ratio), w.group.value_counts().to_dict()

COLORS = {'higher':'tab:blue', 'lower':'tab:orange'}
def slope_reference(ax,part,mask):
    x=part.n.to_numpy();y=part['mean'].to_numpy()
    good=np.isfinite(y)&(y>0)&(x>0)
    xx,yy=x[good],y[good]
    start=int(np.floor((1-.45)*len(xx)))
    xx,yy=xx[start:],yy[start:]
    anchor=np.exp(np.mean(np.log(xx)))
    height=yy[np.argmin(abs(xx-anchor))]
    left=max(xx[0],x[mask].min());right=min(xx[-1],x[mask].max())
    if left<right:
        ends=np.array([left,right])
        ax.loglog(ends,height*(ends/anchor)**(-2/3),'--',lw=3,color='0.3',label=r'$-2/3$')


def draw(ax,data,minimum,threshold,totals):
    for group,symbol in [('higher',r'\geq'),('lower','<')]:
        part=data[data.group.eq(group)].sort_values('n')
        x=part.n.to_numpy();y=part['mean'].to_numpy();mask=part[f'keep_{minimum}'].to_numpy()
        label=rf'$r {symbol} {threshold:.3f}$'+f' ($N={totals[group]}$)'
        line,=ax.loglog(x,np.where(mask,y,np.nan),color=COLORS[group],lw=2.2,label=label)
        ax.fill_between(x,part.ci_lower,part.ci_upper,where=mask,color=COLORS[group],alpha=.18,linewidth=0)
        np.testing.assert_array_equal(line.get_ydata()[mask],y[mask])
        if group=='higher':reference=(part,mask)
    slope_reference(ax,*reference)


def main(recompute_intervals=False):
    d, threshold, totals = spectral_statistics(recompute_intervals)
    plt.rcdefaults()
    plt.rcParams.update({'font.size':30, 'axes.labelsize':30, 'xtick.labelsize':30,
                         'ytick.labelsize':30, 'legend.fontsize':28, 'font.family':'DejaVu Sans'})
    previous,aa=plt.subplots(2,3,sharex=True,sharey='row')
    for row,norm in enumerate(('variance','ustar2')):
        for col,k in enumerate((25,50,75)):
            draw(aa[row,col],d[d.normalization.eq(norm)],k,threshold,totals)
    old_xlim=aa[0,1].get_xlim();old_ylim=[aa[r,1].get_ylim() for r in (0,1)]
    plt.close(previous)

    fig,axes=plt.subplots(1,2,figsize=(21,6.7),sharex=True)
    for row,norm in enumerate(('variance','ustar2')):
        ax=axes[row];draw(ax,d[d.normalization.eq(norm)],50,threshold,totals)
        ax.set_xlim(old_xlim);ax.set_ylim(old_ylim[row])
        ax.set_ylabel(r'$fS_u(f)/\sigma_u^2$' if row==0 else r'$fS_u(f)/u_*^2$',labelpad=12)
        ax.text(.025,.97,f'({chr(97+row)})',transform=ax.transAxes,va='top',fontsize=30)
        ax.legend(loc='lower left',frameon=False,handlelength=2,handletextpad=.65,
                  borderpad=.25,labelspacing=.35)
        ax.tick_params(axis='both',which='major',labelsize=30,pad=7,length=7)
        ax.tick_params(axis='both',which='minor',length=4)
        assert ax.get_title()==''
        assert all('guide' not in t.get_text() for t in ax.get_legend().get_texts())
    for ax in axes:
        ax.set_xlabel(r'$n=fz/\overline{U}_{\mathrm{SONIC}}$',labelpad=12)
    fig.subplots_adjust(left=.07,right=.99,bottom=.21,top=.97,wspace=.22)

    save_figure(fig, 8)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap', action='store_true', help='Recalculate the 10,000-resample intervals')
    main(parser.parse_args().bootstrap)
