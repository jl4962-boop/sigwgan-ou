"""Publication-sized Part 4 figures from saved evaluation outputs, no resampling."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sigwgan_ou.data import OU_CONFIGS

COLORS={'test':'#273746','tuned':'#007C91','ar1':'#D07721','exact_ou':'#677884','default_loss':'#B64B61'}
LABELS={'test':'Held-out test','tuned':'LSTM tuned','ar1':'Fitted AR(1)','exact_ou':'Exact OU control','default_loss':'Default loss'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,
                     'axes.axisbelow':True,'savefig.dpi':180,'axes.titlesize':11,
                     'legend.frameon':False,'figure.facecolor':'white'})


def diagnostic(config,root,out):
    d=np.load(root/f'{config}_plot_data.npz');p=OU_CONFIGS[config]
    t=d['times'];bins=d['bins'];centres=(bins[:-1]+bins[1:])/2
    names=[n for n in ('test','tuned','ar1','default_loss') if n+'_mean' in d]
    fig,axes=plt.subplots(2,3,figsize=(13,7.8),layout='constrained')
    for ax,idx in zip(axes[0],(0,25,50)):
        for n in names:
            ax.stairs(d[n+f'_hist_{idx}'],bins,label=LABELS[n],color=COLORS[n],lw=1.7,alpha=.9)
        density=np.exp(-.5*((centres-p.mu)/p.stationary_std)**2)/(p.stationary_std*np.sqrt(2*np.pi))
        ax.plot(centres,density,'--',color='black',lw=1.2,label='OU theory')
        ax.set(title=f'Marginal distribution at t = {t[idx]:g}',xlabel='Value',ylabel='Density')
    axes[0,0].legend(fontsize=8)
    for n in names:
        axes[1,0].plot(t,d[n+'_variance'],label=LABELS[n],color=COLORS[n])
        axes[1,1].plot(t,d[n+'_acf'],label=LABELS[n],color=COLORS[n])
    axes[1,0].axhline(p.stationary_var,color='black',ls='--',lw=1.2,label='OU theory')
    axes[1,0].set(title='Variance across paths',xlabel='Time',ylabel='Variance')
    axes[1,1].plot(t,np.exp(-p.theta*t),'--',color='black',lw=1.2)
    axes[1,1].set(title='Autocorrelation across lags',xlabel='Time lag',ylabel='Correlation')
    diff=d['tuned_correlation']-d['test_correlation'];bound=max(abs(diff).max(),1e-5)
    im=axes[1,2].imshow(diff,origin='lower',extent=(0,1,0,1),vmin=-bound,vmax=bound,cmap='RdBu_r',aspect='equal')
    axes[1,2].grid(False);axes[1,2].set(title='LSTM minus test correlation',xlabel='Time',ylabel='Time')
    fig.colorbar(im,ax=axes[1,2],shrink=.8,label='Correlation difference')
    fig.suptitle(f'{config.capitalize()} OU  |  theta = {p.theta:g}  |  held-out test diagnostics',fontsize=15,fontweight='bold')
    fig.supxlabel('Illustrations use training seed 0, sampling repeat 0; all seeds are reported in the tables.',fontsize=9)
    fig.savefig(out/f'{config}_test_diagnostics.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,3.5),layout='constrained',sharey=True)
    for ax,n in zip(axes,('test','tuned')):
        ax.plot(t,d[n+'_paths'].T,alpha=.35,lw=.8,color=COLORS[n])
        ax.axhline(p.mu,color='black',ls='--',lw=1)
        ax.set(title=LABELS[n]+' | 40 paths',xlabel='Time',ylabel='Value')
    fig.suptitle(f'{config.capitalize()} OU paths | independent samples, not paired forecasts',fontsize=13)
    fig.savefig(out/f'{config}_test_paths.png');plt.close(fig)


def comparison(root,out):
    records=json.loads((root/'records.json').read_text())
    models=[n for n in ('tuned','default_loss','ar1','exact_ou') if any(r['model']==n for r in records)]
    fig,axes=plt.subplots(2,3,figsize=(12,7.4),layout='constrained')
    metrics=[('marginal_w1_ratio','Marginal W1 / noise floor'),('corr_mae_ratio','Correlation MAE / noise floor'),('ar1_theta','Implied mean-reversion speed')]
    for row,config in enumerate(('main','slow')):
        for ax,(metric,title) in zip(axes[row],metrics):
            for j,model in enumerate(models):
                rr=[r for r in records if r['config']==config and r['model']==model]
                if model in ('tuned','default_loss'):
                    values=[np.mean([r[metric] for r in rr if r['train_seed']==s]) for s in sorted({r['train_seed'] for r in rr})]
                else:values=[r[metric] for r in rr]
                ax.errorbar(j,np.mean(values),yerr=np.std(values,ddof=1),fmt='o',color=COLORS[model],capsize=4,ms=7)
                ax.scatter(j+np.linspace(-.08,.08,len(values)),values,color=COLORS[model],s=18,alpha=.65)
            ax.axhline(OU_CONFIGS[config].theta if metric=='ar1_theta' else 1,color='black',ls='--',lw=1)
            ax.set_xticks(range(len(models)),[LABELS[n] for n in models],rotation=16,ha='right',fontsize=8)
            ax.set(title=f'{config.capitalize()} | {title}',ylabel='Theta' if metric=='ar1_theta' else 'Ratio')
            if metric!='ar1_theta':ax.set_ylim(bottom=0)
    fig.suptitle('Held-out test performance | frozen checkpoints',fontsize=15,fontweight='bold')
    fig.supxlabel('LSTM: mean and SD across 3 training-seed means (3 sampling draws each). Controls: SD across sampling draws. Error bars are not confidence intervals.',fontsize=8)
    fig.savefig(out/'test_model_comparison.png');plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',default='results/part4');p.add_argument('--out',default='figures/part4')
    a=p.parse_args(argv);root=Path(a.results);out=Path(a.out)
    if not (root/'complete.json').exists():raise ValueError('evaluation is incomplete')
    out.mkdir(parents=True,exist_ok=True)
    for c in ('main','slow'):diagnostic(c,root,out)
    comparison(root,out)
    print(out)
    return 0

if __name__=='__main__':raise SystemExit(main())
