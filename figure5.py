import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from chats_data import read_records, save_figure

def plot_quadrants(
    data: pd.DataFrame,
    x_var: str,            # e.g., "sensible_heat_flux"
    y_var: str,            # e.g., "U_STAR"
    x_thr: float,          # e.g., 0.0
    y_thr: float,          # e.g., 1.0
    ratio_num: str = "u_rot_LIDAR",
    ratio_den: str = "U_ROT",
    ratio_name: str = "ratio",
    agg_stat: str = "median",   # "median" or "mean"
    s: float = 8,               # scatter size
    alpha: float = 0.4,         # scatter alpha
    colors: tuple = ("#1f77b4", "#2ca02c", "#d62728", "#9467bd"),
    figsize=(7, 6),
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple | None = None,  # (xmin, xmax)
    ylim: tuple | None = None,  # (ymin, ymax)
    ax: plt.Axes | None = None
):
    """
    Scatter in quadrants split by x_thr (vertical) and y_thr (horizontal),
    with counts and median/mean of 'ratio' in each quadrant.

    Returns: (fig, ax, summary_df)
    """
    # --- Build ratio and clean ---
    needed = {x_var, y_var, ratio_num, ratio_den}
    if not needed.issubset(data.columns):
        missing = needed - set(data.columns)
        raise ValueError(f"Missing required columns: {missing}")

    df = data[[x_var, y_var, ratio_num, ratio_den]].copy()
    df[ratio_name] = df[ratio_num] / df[ratio_den]
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=[x_var, y_var, ratio_name], inplace=True)

    if df.empty:
        raise ValueError("No valid rows after cleaning (NaN/Inf removal).")

    X = df[x_var].values
    Y = df[y_var].values
    R = df[ratio_name].values

    # --- Quadrant masks ---
    q1 = (X > x_thr) & (Y > y_thr)        # x>thr & y>thr
    q2 = (X > x_thr) & (Y <= y_thr)       # x>thr & y<=thr
    q3 = (X <= x_thr) & (Y <= y_thr)      # x<=thr & y<=thr
    q4 = (X <= x_thr) & (Y > y_thr)       # x<=thr & y>thr

    quads = [
        ("x>thr & y>thr",  q1, colors[0]),
        ("x>thr & y<=thr", q2, colors[1]),
        ("x<=thr & y<=thr",q3, colors[2]),
        ("x<=thr & y>thr", q4, colors[3]),
    ]

    # --- Aggregation choice ---
    if agg_stat not in {"median", "mean"}:
        raise ValueError("agg_stat must be 'median' or 'mean'")
    agg_fn = np.median if agg_stat == "median" else np.mean

    # --- Plot ---
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    for label, mask, c in quads:
        if mask.any():
            ax.scatter(X[mask], Y[mask], s=s, alpha=alpha, color=c, label=label, rasterized=True)

    # Threshold lines
    ax.axvline(x_thr, color="k", linestyle="--", linewidth=1.0)
    ax.axhline(y_thr, color="k", linestyle="--", linewidth=1.0)

    ax.set_xlabel(xlabel or x_var)
    ax.set_ylabel(ylabel or y_var)
    if title:
        ax.set_title(title)

    # --- Axis limits (with padding if not provided) ---
    if xlim is not None:
        ax.set_xlim(xlim)
    else:
        xmin, xmax = np.nanmin(X), np.nanmax(X)
        xpad = 0.05 * (xmax - xmin if xmax > xmin else 1.0)
        ax.set_xlim(xmin - xpad, xmax + xpad)

    if ylim is not None:
        ax.set_ylim(ylim)
    else:
        ymin, ymax = np.nanmin(Y), np.nanmax(Y)
        ypad = 0.05 * (ymax - ymin if ymax > ymin else 1.0)
        ax.set_ylim(ymin - ypad, ymax + ypad)

    # Centers for each quadrant based on the final axis limits
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    quad_centers = {
        "x>thr & y>thr":  ((x_thr + xmax) / 2, (y_thr + ymax) / 2),
        "x>thr & y<=thr": ((x_thr + xmax) / 2, (ymin + y_thr) / 2),
        "x<=thr & y<=thr":((xmin + x_thr) / 2, (ymin + y_thr) / 2),
        "x<=thr & y>thr": ((xmin + x_thr) / 2, (y_thr + ymax) / 2),
    }

    # --- Summary + annotations ---
    rows = []
    for label, mask, _ in quads:
        n = int(mask.sum())
        stat_val = float(agg_fn(R[mask])) if n > 0 else np.nan
        rows.append({"quadrant": label, "n": n, f"{agg_stat}_{ratio_name}": stat_val})

        cx, cy = quad_centers[label]
        txt = f"n = {n}\n{agg_stat}({ratio_name}) = {stat_val:.3f}" if n > 0 else "n = 0"
        ax.text(cx, cy, txt, ha="center", va="center",
                fontsize=9, fontweight="bold", color="k",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.6, boxstyle="round,pad=0.3"))


    # Nice tick formatting
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.2g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.2g}"))

    if fig is None:
        fig = ax.figure
    return fig, ax, pd.DataFrame(rows)



def panels(t):
    return [
        ('A', 'H_proxy', 'ustar', 0., 1., 'SHF (0) vs u* (1)', (-200, 600), (0, 2)),
        ('B', 'H_proxy', 'Rrot02', 0., -1., r"SHF (0) vs $\overline{u'w'}$ (-1)", (-200, 600), (-4, .5)),
        ('C', 'H_proxy', 'Rrot01', t['H_proxy'], t['Rrot01'],
         f"SHF ({t['H_proxy']:.3g}) vs "+r"$\overline{u'v'}$"+f" ({t['Rrot01']:.3g})", (-200, 600), (-1, 1)),
        ('D', 'zeta', 'Rrot01', t['zeta'], t['Rrot01'],
         r'$\zeta$'+f" ({t['zeta']:.3g}) vs "+r"$\overline{u'v'}$"+f" ({t['Rrot01']:.3g})", (-5, 5), (-1, 1)),
    ]



def main():
    data = read_records('comparison')
    windows = data.groupby('window_time').agg(median_ratio=('ratio','median'),
        H_proxy=('H_proxy','first'), Rrot01=('Rrot01','first'), zeta=('zeta','first'))
    thresholds = {}
    for key in ['H_proxy','Rrot01','zeta']:
        tree = DecisionTreeRegressor(criterion='absolute_error', max_depth=1, random_state=200,
                                     min_samples_leaf=max(30, int(np.ceil(.05*len(windows)))))
        tree.fit(windows[[key]], windows.median_ratio)
        thresholds[key] = tree.tree_.threshold[0]
    labels = {'H_proxy': r'Sensible heat flux (W m$^{-2}$)', 'ustar': r'$u_*$ (m s$^{-1}$)',
              'Rrot01': r"$\overline{u'v'}$ (m$^2$ s$^{-2}$)",
              'Rrot02': r"$\overline{u'w'}$ (m$^2$ s$^{-2}$)", 'zeta': r'$\zeta=(z-d)/L$'}

    plt.rcdefaults()
    plt.rcParams.update({'font.size':12})
    fig, axes = plt.subplots(2, 2, figsize=(14,10), constrained_layout=True)
    summaries = []
    for ax, (tag, x, y, tx, ty, title, xl, yl) in zip(axes.flat, panels(thresholds)):
        _, _, summary = plot_quadrants(data, x, y, tx, ty, ratio_num='rtwr_streamwise',
            title=title, xlabel=labels[x], ylabel=labels[y], xlim=xl, ylim=yl, ax=ax)
        summaries.append(summary.assign(panel=tag))
    save_figure(fig, 5)
    return pd.concat(summaries, ignore_index=True)


if __name__ == '__main__':
    main()
