"""Improve log tick readability using saved predictions; preserve original PNG."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FuncFormatter,NullLocator
import numpy as np
from human_fly.short_predictor import digest
from scripts.plot_short_predictor_review import cdf


def polish(root):
    out=root/'evidence';image=out/'native-action-effects.png';archive=out/'native-action-effects-v1.png'
    assert image.exists() and not archive.exists()
    native=json.loads((root/'native-review/report.json').read_text())
    with np.load(root/'native-review/comparison.npz') as a:arrays={k:a[k].copy() for k in a.files}
    pg=arrays['predicted_gain'];ag=arrays['actual_gain'];ratio=arrays['effect_error_ratio']
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    low=min(pg.min(),ag.min());high=max(pg.max(),ag.max())
    axes[0].plot([low,high],[low,high],color='gray',linestyle='--');axes[0].scatter(pg,ag,s=13,alpha=.7)
    axes[0].axhline(0,color='gray',linewidth=.5);axes[0].axvline(0,color='gray',linewidth=.5)
    axes[0].set(xlabel='Predicted objective improvement',ylabel='Native objective improvement',title=f"Paired effects: Spearman {native['improvement_spearman']:.3f}")
    cdf(axes[1],ratio,color='#b64b24');axes[1].axvline(.8,color='gray',linestyle='--')
    axes[1].set(xscale='log',xlabel='Normalized effect error / actual effect',ylabel='Fraction of 96 alternatives',title='Zero-effect prediction would give 1')
    cdf(axes[2],100*arrays['heel_error'][:,0],label='Recorded commands',color='#2774a4')
    cdf(axes[2],100*arrays['heel_error'][:,1:],label='Modified commands',color='#b64b24')
    axes[2].set(xscale='log',xlabel='Mean heel-position error (cm)',ylabel='Fraction of native outcomes',title='Overall prediction error');axes[2].legend()
    for ax in axes[1:]:
        lo,hi=ax.get_xlim();ticks=[t for t in (.01,.03,.1,.3,1,3,10,30,100) if lo<=t<=hi]
        ax.xaxis.set_major_locator(FixedLocator(ticks));ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'));ax.xaxis.set_minor_locator(NullLocator())
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('Fixed native interventions, 200 ms only\nObjective is squared root-velocity error to [1,0,0] m/s; not sustained balance')
    image.rename(archive);fig.savefig(image,dpi=140);plt.close(fig)
    report=dict(completed=True,new_inference=0,new_physical_decisions=0,original_sha256=digest(archive),reformatted_sha256=digest(image),
        comparison_sha256=digest(root/'native-review/comparison.npz'),source_sha256=digest(__file__))
    (out/'formatting-report.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();print(json.dumps(polish(a.root)),flush=True)
