import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm
from scipy.stats import gaussian_kde
from chats_data import read_records, save_figure

REPS = 2000
SEED = 200

def classes(z):
    a=np.full(len(z),-1,dtype=int)
    for i,(lo,hi) in enumerate(zip([-4,-.25,0,.25],[-.25,0,.25,4])):
        mask=(z>=lo)&((z<hi) if i<3 else (z<=hi))
        a[np.asarray(mask)]=i
    return a


def half_hours():
    data = read_records('comparison', ['window_time','day','II','III','zeta','ustar','H_proxy','ratio'])
    w = data.groupby('window_time').agg(day=('day','first'), II=('II','first'), III=('III','first'),
        zeta=('zeta','first'), ustar=('ustar','first'), H_proxy=('H_proxy','first'),
        median_ratio=('ratio','median'), n_pairs=('ratio','size')).reset_index()
    w['minus_II'] = -w.II
    w['class_id'] = classes(w.zeta)
    w['group'] = np.where(w.median_ratio >= threshold(w.median_ratio), 'higher', 'lower')
    return w

def threshold(a):
    # Preserve the manuscript's 5--95% trimmed-median definition. Trimming
    # estimates only this threshold; it never removes points from a figure.
    lo,hi=np.quantile(a,[.05,.95])
    return float(np.median(a[(a>=lo)&(a<=hi)]))

def centroid_analysis(w,key='median_ratio',name='main'):
    valid=np.isfinite(w[key].to_numpy())
    a=w.loc[valid].reset_index(drop=True).copy()
    value=a[key].to_numpy();xy=a[['III','minus_II']].to_numpy()
    k=threshold(value);high=value>=k
    days=np.array(sorted(a.day.unique()))
    day_indices=[np.flatnonzero(a.day.to_numpy()==day) for day in days]
    rng=np.random.default_rng(SEED)
    samples=np.empty((REPS,2,2))
    for b in range(REPS):
        ix=np.concatenate([day_indices[i] for i in rng.integers(0,len(days),len(days))])
        vb=value[ix];xb=xy[ix];kb=threshold(vb);group=vb>=kb
        samples[b]=[xb[~group].mean(axis=0),xb[group].mean(axis=0)]
    groups=[]
    for i,mask in enumerate([~high,high]):
        g=a[mask];mean=xy[mask].mean(axis=0);ci=np.quantile(samples[:,i,:],[.025,.975],axis=0)
        groups.append({'variant':name,'metric':key,'group':'higher' if i else 'lower','threshold':k,
            'n_windows':len(g),'n_pairs':int(g.n_pairs.sum()),'days':int(g.day.nunique()),
            'mean_III':mean[0],'mean_minus_II':mean[1],
            'III_low':ci[0,0],'III_high':ci[1,0],'minus_II_low':ci[0,1],'minus_II_high':ci[1,1],
            'median_ustar':g.ustar.median(),'mean_H':g.H_proxy.mean(),
            'ustar_outside_inset':int((~g.ustar.between(.1,1)).sum()),
            'H_outside_inset':int((~g.H_proxy.between(-100,1000)).sum())})
    return pd.DataFrame(groups)

def style(size=18,serif=False):
    plt.rcdefaults()
    plt.rcParams.update({'font.family':'DejaVu Serif' if serif else 'DejaVu Sans',
        'font.size':size,'font.weight':'normal','axes.labelsize':size,'axes.titlesize':size,
        'xtick.labelsize':size,'ytick.labelsize':size,'legend.fontsize':size,
        'axes.linewidth':.8,'lines.linewidth':1.5,'mathtext.fontset':'dejavusans',
        'savefig.facecolor':'white','figure.facecolor':'white'})

def lumley(ax,lw=1.5,color='k',alpha=1,figure=6):
    # For eigenvalues (2a,-a,-a): x=2a^3, y=3a^2.
    # For (a,a,-2a): x=-2a^3, y=3a^2.
    a=np.linspace(0,1/6,400);ax.plot(-2*a**3,3*a**2,color=color,lw=lw,alpha=alpha)
    a=np.linspace(0,1/3,500);ax.plot(2*a**3,3*a**2,color=color,lw=lw,alpha=alpha)
    x=np.linspace(-1/108,2/27,500);ax.plot(x,1/9+3*x,color=color,lw=lw,alpha=alpha)
    ax.plot([0,0],[0,1/9],color=color,lw=lw,alpha=alpha)
    # Original display limits, converted from the trace convention.
    ax.set(xlim=(-.03/3,.23/3) if figure==6 else (-.028/3,.30/3),ylim=(0,.70/2),
           xlabel=r'$\mathrm{III}$',ylabel=r'$-\mathrm{II}$')
    ax.set_xticks([0,.02,.04,.06] if figure==6 else [0,.025,.05,.075,.10])
    ax.set_yticks([0,.1,.2,.3])

def figure6(w,summary):
    style(18)
    fig,axs=plt.subplots(2,2,figsize=(12.4,11.6))
    normu=Normalize(.1,1);normh=TwoSlopeNorm(vmin=-100,vcenter=0,vmax=1000)
    histaxes=[[],[]]
    for col,group in enumerate(['lower','higher']):
        g=w[w.group.eq(group)]
        stat=summary[summary.group==group].iloc[0]
        for row,key,norm,cmap in [(0,'ustar',normu,'hot'),(1,'H_proxy',normh,'seismic')]:
            ax=axs[row,col];lumley(ax)
            sc=ax.scatter(g.III,g.minus_II,c=g[key],cmap=cmap,norm=norm,s=22,edgecolors='k',linewidths=.2)
            if row==0:
                scu=sc
                cx,cy=stat.mean_III,stat.mean_minus_II
                # Black outlines keep the inherited white centroid/intervals legible.
                for color,width in [('black',2.5),('white',1.4)]:
                    ax.hlines(cy,stat.III_low,stat.III_high,color=color,lw=width,zorder=6)
                    ax.vlines(cx,stat.minus_II_low,stat.minus_II_high,color=color,lw=width,zorder=6)
                ax.scatter([cx],[cy],c='white',edgecolors='k',marker='X',s=90,linewidths=.5,zorder=7)
            else:sch=sc
            relation='<' if group=='lower' else r'\geq'
            ax.text(.98,.02,rf'$r_{{30\,\mathrm{{min}}}} {relation} {stat.threshold:.3f}$',
                transform=ax.transAxes,ha='right',va='bottom',fontsize=12,
                bbox={'facecolor':'white','alpha':.7,'edgecolor':'none','pad':2})
            hx=ax.inset_axes([.08,.62,.33,.33]);histaxes[row].append(hx)
            if row==0:
                hx.hist(g[key],bins=20,range=(.1,1),color='darkorange',edgecolor='k',lw=.5,alpha=.85)
                hx.axvline(g[key].mean(),c='k',lw=1.2);hx.set_xlim(.1,1)
                outside=int(stat.ustar_outside_inset)
            else:
                counts,edges=np.histogram(g[key],bins=20,range=(-100,1000));centers=(edges[:-1]+edges[1:])/2
                hx.bar(centers,counts,width=np.diff(edges)*.98,color=np.where(centers<0,'royalblue','indianred'),edgecolor='k',lw=.5)
                hx.axvline(0,c='k',lw=1.2);hx.set_xlim(-100,1000)
                outside=int(stat.H_outside_inset)
            hx.set_title(r'$u_*$' if row==0 else r'$H$',fontsize=6,pad=2)
            hx.tick_params(labelsize=6)
            hx.text(.98,.98,f'N={len(g)}\noutside={outside}',transform=hx.transAxes,
                    ha='right',va='top',fontsize=6,bbox={'facecolor':'white','alpha':.6,'edgecolor':'none','pad':1})
            for spine in hx.spines.values():spine.set_linewidth(1)
    for hxs in histaxes:
        limit=max(a.get_ylim()[1] for a in hxs)
        for a in hxs:a.set_ylim(0,limit)
    fig.subplots_adjust(bottom=.34,hspace=.28,wspace=.22)
    c1=fig.colorbar(scu,cax=fig.add_axes([.16,.22,.68,.018]),orientation='horizontal',extend='both')
    c1.set_label(r'Friction velocity, $u_*$ (m s$^{-1}$)',labelpad=6);c1.set_ticks(np.linspace(.1,1,6))
    c2=fig.colorbar(sch,cax=fig.add_axes([.16,.10,.68,.018]),orientation='horizontal',extend='both')
    c2.set_label(r'Sensible heat flux, $H$ (W m$^{-2}$)',labelpad=6)
    c2.set_ticks([-100,-75,-50,-25,0,200,400,600,800,1000])
    save_figure(fig,6)

def figure7(w):
    style(14,serif=True)
    fig,axs=plt.subplots(2,2,figsize=(13,13))
    titles=[r'$\zeta\in[-4,-0.25)$ (strongly unstable)',r'$\zeta\in[-0.25,0)$ (weakly unstable)',
            r'$\zeta\in[0,0.25)$ (weakly stable)',r'$\zeta\in[0.25,4]$ (stable)']
    groups=[w[w.class_id.eq(i)].copy() for i in range(4)]
    densities=[]
    for i,g in enumerate(groups):
        xy=g[['III','minus_II']].to_numpy().T
        # No arbitrary minimum count: all four groups have full-rank covariance.
        assert xy.shape[1]>xy.shape[0] and np.linalg.matrix_rank(np.cov(xy))==2
        kde=gaussian_kde(xy,bw_method='scott')
        dens=kde(xy);densities.append(dens)
    maxhist=max(np.histogram(g.median_ratio,bins=50,range=(-3.5,3.5))[0].max() for g in groups)
    for i,(ax,g,dens) in enumerate(zip(axs.ravel(),groups,densities)):
        lumley(ax,lw=1,color='.25',alpha=.7,figure=7)
        order=np.argsort(dens)
        # Panel-relative colors reveal each distribution without changing the KDE.
        relative_density=dens/dens.max()
        assert np.isclose(relative_density.max(),1) and np.all(relative_density>=0)
        ax.scatter(g.III.iloc[order],g.minus_II.iloc[order],c=relative_density[order],cmap='jet',
            vmin=0,vmax=1,s=6,marker=['o','s','^','d'][i],edgecolors='none',alpha=.9)
        ax.set_title(titles[i],fontsize=16);ax.tick_params(labelsize=14)
        ax.text(.03,.95,rf'$\overline{{\zeta}}$ = {g.zeta.mean():.2f}   (n = {len(g)})',
            transform=ax.transAxes,va='top',fontsize=13)
        hx=ax.inset_axes([.63,.06,.32,.32])
        hx.hist(g.median_ratio,bins=50,range=(-3.5,3.5),color='.2',alpha=.85)
        hx.set(xlim=(-3.5,3.5),ylim=(0,maxhist*1.05))
        hx.set_title(r'$r_{30\,\mathrm{min}}$',fontsize=10,pad=2);hx.tick_params(labelsize=8)
        for spine in hx.spines.values():spine.set_alpha(.5)
    fig.subplots_adjust(wspace=.20,hspace=.23,bottom=.13)
    save_figure(fig,7)


def main():
    windows = half_hours()
    figure6(windows, centroid_analysis(windows))
    figure7(windows)


if __name__ == '__main__':
    main()
