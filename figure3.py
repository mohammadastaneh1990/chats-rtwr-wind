from matplotlib.transforms import offset_copy
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from chats_data import read_records, save_figure

FEATURES=[
 ('zeta',r'$\zeta=(z-d)/L$',np.linspace(-4,4,21)),
 ('ustar',r'$u_*$ (m s$^{-1}$)',np.arange(0,10.0001,.1)),
 ('H_proxy',r'Sensible heat (W m$^{-2}$)',np.arange(-1000,1000.001,50)),
 ('Rrot02',r"$\overline{u'w'}$ (m$^2$ s$^{-2}$)",np.arange(-10,10.0001,.2)),
 ('Rrot12',r"$\overline{v'w'}$ (m$^2$ s$^{-2}$)",np.arange(-.2,.16001,.02)),
 ('Rrot01',r"$\overline{u'v'}$ (m$^2$ s$^{-2}$)",np.arange(-10,10.0001,.2))]
COLOR_LIMITS = {'zeta': [0.03621054452157793, 1.5435998202722374], 'ustar': [0.10621901455894091, 11.475551766273675], 'H_proxy': [0.3606866907301379, 6.050294631597969], 'Rrot02': [0.3646558188965061, 11.475551766273675], 'Rrot12': [0.4088862764585699, 7.783202978381328], 'Rrot01': [0.6372344540248095, 3.3573225846505674]}

PANEL_AXES = {'zeta': {'xlim': [-4.2, 4.2],
          'ylim': [-0.071118, 2.033371],
          'xticks': [-5.0, -2.5, 0.0, 2.5, 5.0],
          'yticks': [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]},
 'ustar': {'xlim': [-0.111, 1.961],
           'ylim': [-0.228674, 1.635279],
           'xticks': [-0.6, 0.0, 0.6, 1.2, 1.8, 2.4],
           'yticks': [-0.4, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0]},
 'H_proxy': {'xlim': [-220.0, 620.0],
             'ylim': [-0.169635, 1.749907],
             'xticks': [-250.0, 0.0, 250.0, 500.0, 750.0],
             'yticks': [-0.4, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0]},
 'Rrot02': {'xlim': [-3.504, 0.304],
            'ylim': [-0.240572, 1.577227],
            'xticks': [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0],
            'yticks': [-0.4, 0.0, 0.4, 0.8, 1.2, 1.6]},
 'Rrot12': {'xlim': [-0.2092, 0.1492],
            'ylim': [-0.144622, 1.807015],
            'xticks': [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2],
            'yticks': [-0.4, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0]},
 'Rrot01': {'xlim': [-1.032, 1.432],
            'ylim': [-0.176028, 1.963091],
            'xticks': [-1.6, -0.8, 0.0, 0.8, 1.6],
            'yticks': [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0]}}


def plot_binned_ratio(data, x_key, edges, ax):
    X = data[x_key]
    Y_ratio = data['rtwr_streamwise'] / data['U_ROT']
    C = data['Rrot00']
    xmax = 0.15 if x_key == 'Rrot12' else edges[-1]
    mask = X.between(edges[0], xmax) & np.isfinite(Y_ratio) & C.notna()
    df = pd.DataFrame({'X': X[mask], 'Y': Y_ratio[mask], 'C': C[mask]})
    df['bin'] = pd.cut(df.X, bins=edges, right=False)
    bins = df.groupby('bin', observed=True)
    grouped = bins.agg(Y_val=('Y','median'), C_val=('C','median'), n=('Y','size'))
    grouped['X_mid'] = grouped.index.categories.mid[grouped.index.codes]
    grouped['low'] = bins.Y.quantile(.25)
    grouped['high'] = bins.Y.quantile(.75)
    fig = ax.figure
    vmin, vmax = COLOR_LIMITS[x_key]
    sc = ax.scatter(grouped['X_mid'], grouped['Y_val'],
                    c=grouped['C_val'], cmap='seismic', s=200, vmin=vmin, vmax=vmax, zorder=3)
    ax.errorbar(grouped.X_mid, grouped.Y_val,
                yerr=np.vstack([grouped.Y_val-grouped.low, grouped.high-grouped.Y_val]),
                fmt='+', color='k', elinewidth=1, capsize=2, alpha=.3)
    ax.axvline(0, color='maroon', linestyle=':')
    ax.axhline(1, color='.5', linestyle='--', linewidth=.8)
    x_offset_pts, y_offset_pts = 2, 15
    for j, (xi, yi, cnt) in enumerate(zip(grouped["X_mid"], grouped["Y_val"], grouped["n"])):
        # flip vertical offset every other point
        alt_y_offset = y_offset_pts if j % 2 == 0 else -y_offset_pts
        text_tr = offset_copy(ax.transData, fig=fig,
                              x=x_offset_pts, y=alt_y_offset, units='points')
        ax.text(xi, yi, str(int(cnt)), transform=text_tr,
                ha="center", va="center",
                fontsize=6, color="k", fontweight="bold")



    return grouped, sc


def main():
    data = read_records('comparison')
    plt.rcdefaults()
    plt.rcParams.update({'font.size': 18})
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    tables = []
    for ax, (key, label, edges) in zip(axes.flat, FEATURES):
        grouped, sc = plot_binned_ratio(data, key, edges, ax)
        tables.append(grouped.assign(feature=key))
        ax.set(xlabel=label, ylabel='Median( Lidar/Sonic ratio )')
        view = PANEL_AXES[key]
        ax.set(xlim=view['xlim'], ylim=view['ylim'])
        ax.xaxis.set_major_locator(FixedLocator(view['xticks']))
        ax.yaxis.set_major_locator(FixedLocator(view['yticks']))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'{v:.2g}'))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'{v:.2g}'))
        cbar = fig.colorbar(sc, ax=ax, shrink=.75, pad=.02, extend='both')
        cbar.set_label(r"Median $\overline{u'^2}$ (m$^2$ s$^{-2}$)")
        cbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    save_figure(fig, 3)
    return pd.concat(tables)


if __name__ == '__main__':
    main()
