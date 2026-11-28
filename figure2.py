import numpy as np
import matplotlib.pyplot as plt
from chats_data import save_figure

def invariants(eigenvalues):
    v = np.asarray(eigenvalues)
    assert np.allclose(v.sum(axis=-1), 0, atol=1e-14)
    return np.prod(v, axis=-1), np.sum(v*v, axis=-1)/2


def main():
    a = np.linspace(0, 1/6, 500)
    left = np.column_stack([a, a, -2*a])
    a = np.linspace(0, 1/3, 600)
    right = np.column_stack([2*a, -a, -a])
    p = np.linspace(.5, 1, 600)
    upper = np.column_stack([p-1/3, 2/3-p, np.full_like(p, -1/3)])
    curves = {name: invariants(eig) for name, eig in
              [('axisymmetric_left', left), ('axisymmetric_right', right), ('two_component', upper)]}
    plt.rcParams.update({
        'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 24, 'font.weight': 'normal',
        'mathtext.fontset': 'dejavusans', 'axes.labelweight': 'normal',
        'axes.linewidth': 1.2, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'savefig.facecolor': 'white',
    })
    fig, ax = plt.subplots(figsize=(11, 8))
    fig.subplots_adjust(left=.09, right=.985, bottom=.12, top=.965)
    for name, (x, y) in curves.items():
        ax.plot(x, y, color='#66bb66' if name == 'two_component' else '#6666ff',
                linewidth=3.0, solid_capstyle='round', zorder=3)
    ax.plot([0, 0], [0, 1/9], color='.55', linewidth=1.15, zorder=1)
    ax.set(xlim=(-.05/3, .30/3), ylim=(0, .35),
           xlabel=r'$\mathrm{III}_{b_r}$', ylabel=r'$-\mathrm{II}_{b_r}$')
    ax.spines[['top', 'right']].set_visible(False)
    # Retain the original schematic's unlabeled tick marks.
    ax.set_xticks(np.array([-.05, 0, .05, .10, .15, .20, .25, .30])/3)
    ax.set_yticks(np.arange(0, .71, .10)/2)
    ax.tick_params(labelbottom=False, labelleft=False, length=5, width=1.05)
    ax.xaxis.label.set_size(32); ax.yaxis.label.set_size(32)
    ax.xaxis.labelpad = 10; ax.yaxis.labelpad = 10
    def note(text, xy, pos, color='black', size=24, rad=.10):
        ax.annotate(
            text, xy=xy, xytext=pos, color=color, fontsize=size,
            ha='left', va='center', linespacing=1.15, annotation_clip=False,
            arrowprops=dict(arrowstyle='->', connectionstyle=f'arc3,rad={rad}',
                            color='.15', lw=1.15, mutation_scale=15,
                            shrinkA=7, shrinkB=1.5),
        )
    note('One-component limit', (2/27, 1/3), (-.0015, .327), size=24, rad=.08)
    note('Two-component\naxisymmetric limit', (-1/108, 1/12), (.040, .102), size=24, rad=.12)
    note('Isotropic limit', (0, 0), (.018, .014), size=24, rad=.08)
    note(r'$-\mathrm{II}_{b_r}\leq\frac{1}{9}+3\mathrm{III}_{b_r}$',
         (.044, 1/9+3*.044), (.0055, .276), color='#329932', size=24, rad=.12)
    equation = r'$-\mathrm{II}_{b_r}=3\left(\frac{1}{4}\mathrm{III}_{b_r}^{\,2}\right)^{1/3}$'
    x = .027
    note(equation, (x, 3*np.cbrt(x*x/4)), (.050, .174), color='#5555ff', size=23, rad=.10)
    x = -.005
    note(equation, (x, 3*np.cbrt(x*x/4)), (.030, .054), color='#5555ff', size=23, rad=.10)
    save_figure(fig, 2)

if __name__ == '__main__':
    main()
