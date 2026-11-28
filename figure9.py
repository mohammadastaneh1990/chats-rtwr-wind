import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
from chats_data import read_records, save_figure

DAY = '2007-04-27'
SCENARIOS = ['S1', 'S2', 'S3', 'S4', 'S5']
COUNTS = [57, 67, 68, 72, 70]
NAMES = ['Lidar only', r'S1 + $w$ + sensible heat flux + temperature',
         r'S2 + sign($\zeta$)', 'S2 + five stability classes',
         r'S2 + $\zeta$ + $II$ + $III$']

def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return dict(n=len(y), rmse=float(np.sqrt(np.mean(e*e))),
                mae=float(np.mean(abs(e))), bias=float(np.mean(e)),
                r=float(np.corrcoef(y, p)[0, 1]),
                r2=float(1-np.sum(e*e)/np.sum((y-y.mean())**2)))

def intervals(ax):
    for k in range(48):
        if k % 2 == 0:
            ax.axvspan(k/2, (k+1)/2, facecolor='#f4f4f4', edgecolor='none', zorder=0)
    for x in np.arange(.5, 24, .5):
        ax.axvline(x, color='#dcdcdc', linewidth=.3, zorder=.1)

def make():
    data = read_records('model', ['time','cutoff','day','window_time','target','raw_streamwise','qc_streamwise',*SCENARIOS])
    day = data.loc[data.day.eq(DAY)].rename(columns={'raw_streamwise':'Raw','qc_streamwise':'QC'})
    g = day.dropna(subset=['Raw','QC']).sort_values('time').reset_index(drop=True)
    assert len(day) == 2540 and len(g) == 2434
    assert g[['target', 'QC']+SCENARIOS].notna().all().all()
    assert g.time.is_unique and (g.cutoff-g.time).eq(pd.Timedelta(seconds=30)).all()
    start = pd.Timestamp(DAY, tz='UTC')
    g['hour_UTC_interval_end'] = (g.cutoff-start).dt.total_seconds()/3600
    stats = pd.DataFrame([dict(model=c, **metrics(g.target, g[c]))
                          for c in ['Raw', 'QC']+SCENARIOS]).set_index('model')
    wind = read_records('wind_direction').rename(columns={'window_time':'time','sonic_yaw':'yaw'}).sort_values('time')
    wind['hour_midpoint'] = (wind.time-start).dt.total_seconds()/3600+.25
    wind['unit_east'] = np.cos(wind.yaw)
    wind['unit_north'] = np.sin(wind.yaw)
    wind['direction_from_degrees'] = (270-np.degrees(wind.yaw)) % 360
    plt.rcParams.update({'font.family': ['Arial','DejaVu Sans'], 'font.size': 8.5,
        'axes.titlesize': 8.8, 'axes.labelsize': 9, 'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5, 'legend.fontsize': 8.4, 'axes.linewidth': .55,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'mathtext.fontset': 'dejavusans', 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(5, 1, figsize=(7.2, 8.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.97, bottom=.072, top=.864, hspace=.64)
    texts, series_counts = [], []
    for i, (ax, scenario, count, name) in enumerate(zip(axes, SCENARIOS, COUNTS, NAMES)):
        intervals(ax)
        ax.axhline(0, color='#b8b8b8', linewidth=.4, zorder=.2)
        handles = {}
        # Original manuscript's filled circles and exact black/red/default-blue palette.
        for label, column, color, zorder in [
            ('Reference sonic (12.5 m)', 'target', '#000000', 2),
            ('Uncorrected lidar', 'QC', '#ff0000', 3),
            ('XGBoost', scenario, '#1f77b4', 4)]:
            handles[label] = ax.scatter(g.hour_UTC_interval_end, g[column],
                s=3.2, marker='o', c=color, linewidths=0, alpha=1, zorder=zorder, label=label)
        title = ax.set_title(f'({chr(97+i)}) {scenario}: {name}  ({count} predictors)',
                             loc='left', pad=19, fontweight='normal')
        q = stats.loc[scenario]
        summary = ax.text(0, 1.035,
            f'RMSE = {q.rmse:.3f}    MAE = {q.mae:.3f}    Bias = {q.bias:+.3f}  '+r'm s$^{-1}$',
            transform=ax.transAxes, ha='left', va='bottom', fontsize=8, color='#333333')
        texts.extend([title, summary])
        ax.set_ylim(-2.7, 6.6)
        ax.set_yticks([-2, 0, 2, 4, 6])
        ax.tick_params(axis='both', which='major', length=3, width=.55)
        ax.tick_params(axis='x', which='minor', length=1.4, width=.35)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for coll in ax.collections:
            values = np.asarray(coll.get_offsets())
            assert len(values) == len(g)
            assert np.all((values[:, 1] > ax.get_ylim()[0]) & (values[:, 1] < ax.get_ylim()[1]))
            series_counts.append(len(values))
    axes[-1].set_xlim(0, 24)
    axes[-1].xaxis.set_major_locator(MultipleLocator(3))
    axes[-1].xaxis.set_minor_locator(MultipleLocator(.5))
    axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{int(x):02d}:00'))
    xlabel = axes[-1].set_xlabel('Time (UTC) on 27 April 2007', labelpad=5)
    ylabel = fig.supylabel(r'Streamwise velocity (m s$^{-1}$)', x=.016, fontsize=10)
    order = ['Reference sonic (12.5 m)', 'Uncorrected lidar', 'XGBoost']
    legend = fig.legend([handles[n] for n in order], order, loc='upper center',
        bbox_to_anchor=(.53, .998), ncol=3, frameon=False, markerscale=2.3,
        columnspacing=1.65, handletextpad=.45, handlelength=1.1, borderaxespad=.2)

    # One shared direction strip: one vector at the midpoint of every half-hour.
    # angles='uv' preserves geographical arrow orientation in display coordinates,
    # despite the very different horizontal/time and vertical/strip scales.
    strip = fig.add_axes([.09, .920, .88, .024])
    strip.set_xlim(0, 24)
    strip.set_ylim(-1, 1)
    intervals(strip)
    arrows = strip.quiver(wind.hour_midpoint, np.zeros(len(wind)),
        wind.unit_east, wind.unit_north, angles='uv', scale_units='inches', scale=9,
        pivot='middle', width=.00125, headwidth=3.5, headlength=4,
        headaxislength=3.6, minlength=0, color='#303030', zorder=2)
    strip.set_xticks([]); strip.set_yticks([])
    for spine in strip.spines.values():
        spine.set_color('#c9c9c9'); spine.set_linewidth(.35)
    striplabel = fig.text(.09, .947, '30-min sonic wind direction (arrows point downwind)',
                         ha='left', va='bottom', fontsize=7.8, color='#333333')
    compass = fig.text(.97, .947, r'N $\uparrow$   E $\rightarrow$', ha='right', va='bottom', fontsize=7.8, color='#333333')

    save_figure(fig, 9)


if __name__ == '__main__':
    make()
