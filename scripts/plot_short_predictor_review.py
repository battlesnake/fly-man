"""Plot completed offline/native predictor evidence without new inference or physics."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from human_fly.short_predictor import ROOT as PREDICTOR,digest

NATIVE=Path('artifacts/dynamics/short-predictor-native-20261105')


def cdf(ax,values,**style):
    values=np.sort(np.asarray(values).ravel());assert np.isfinite(values).all()
    ax.plot(values,np.arange(1,len(values)+1)/len(values),**style)


def main():
    out=PREDICTOR/'evidence';out.mkdir(exist_ok=False)
    report=json.loads((PREDICTOR/'review/report.json').read_text());assert report['completed']
    with np.load(PREDICTOR/'review/predictions.npz') as a:
        prediction=a['prediction'].copy();target=a['target'].copy();baseline=a['baseline'].copy();strata=a['stratum'].copy()
    def errors(p):
        delta=p-target
        return np.c_[100*np.linalg.norm(delta[:,:6].reshape(-1,2,3),axis=2).mean(1),np.linalg.norm(delta[:,6:],axis=1)]
    learned,base=errors(prediction),errors(baseline)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for name,color in [('calm','#2774a4'),('motor-noise','#298459'),('post-pulse','#b64b24')]:
        mask=strata==name;label='Pulse onset or later' if name=='post-pulse' else name
        for column,ax in enumerate(axes):
            cdf(ax,learned[mask,column],color=color,label=label)
            cdf(ax,base[mask,column],color=color,linestyle='--',alpha=.5)
    for ax,limit,title in zip(axes,[2,.2],['Mean heel-position error (cm)','Root-velocity error (m/s)']):
        ax.axvline(limit,color='gray',linewidth=1);ax.set(xlabel=title,ylabel='Fraction of held-out windows',xscale='log');ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle('200 ms recorded-sequence forecasts: solid model, dashed constant velocity\n1,791 windows from three held-out seeds; future command sequence supplied')
    fig.savefig(out/'offline-accuracy.png',dpi=140);plt.close(fig)
    evidence=dict(offline_report_sha256=digest(PREDICTOR/'review/report.json'),new_physical_decisions=0,new_inference=0,plots=['offline-accuracy.png'])
    if (NATIVE/'report.json').exists():
        native=json.loads((NATIVE/'report.json').read_text())
        if native['completed']:
            with np.load(NATIVE/'comparison.npz') as a:arrays={k:a[k].copy() for k in a.files}
            ratio=arrays['effect_error_ratio'];pg=arrays['predicted_gain'];ag=arrays['actual_gain']
            assert all(np.isfinite(a).all() for k,a in arrays.items() if k not in ('stratum','case_id'))
            fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
            low=min(pg.min(),ag.min());high=max(pg.max(),ag.max())
            axes[0].plot([low,high],[low,high],color='gray',linestyle='--');axes[0].scatter(pg,ag,s=13,alpha=.7)
            axes[0].axhline(0,color='gray',linewidth=.5);axes[0].axvline(0,color='gray',linewidth=.5)
            axes[0].set(xlabel='Predicted objective improvement',ylabel='Native objective improvement',title=f"Paired effects: Spearman {native['improvement_spearman']:.3f}")
            cdf(axes[1],ratio,color='#b64b24');axes[1].axvline(.8,color='gray',linestyle='--')
            axes[1].set(xscale='log',xlabel='Normalized paired-effect error / actual effect',ylabel='Fraction of 96 alternatives',title='Zero-effect prediction would give 1')
            cdf(axes[2],100*arrays['heel_error'][:,0],label='Recorded commands',color='#2774a4')
            cdf(axes[2],100*arrays['heel_error'][:,1:],label='Modified commands',color='#b64b24')
            axes[2].set(xscale='log',xlabel='Mean heel-position error (cm)',ylabel='Fraction of native outcomes',title='Overall prediction error');axes[2].legend()
            for ax in axes:ax.grid(alpha=.2)
            fig.suptitle('Fixed native interventions, 200 ms only\nObjective is squared root-velocity error to [1,0,0] m/s; not sustained balance')
            fig.savefig(out/'native-action-effects.png',dpi=140);plt.close(fig);evidence['plots'].append('native-action-effects.png')
            case_index,alternative=np.unravel_index(np.argmax(ratio),ratio.shape);variant=alternative+1;case=native['cases'][case_index]
            streams=[]
            for v in (0,variant):
                branch=case['branches'][v];path=Path(branch['path']);assert digest(path/'measurements.json')==branch['measurements_sha256']
                frames=json.loads((path/'measurements.json').read_text());streams.append(frames)
            # Aligned sampler's explicit timestamps keep loads separate from current geometry.
            fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
            for side,column in [('r',0),('l',1)]:
                for frames,label,color in zip(streams,['Recorded','Modified'],['#2774a4','#b64b24']):
                    origin=frames[0]['time']-.02
                    times=np.array([f['time']-origin for f in frames])
                    contact_times=np.array([f['contact_solver']['time']-origin for f in frames])
                    gap=np.array([f['feet'][side]['clearance_m'] for f in frames])
                    load=np.array([f['contact_solver']['feet_normal_force_newtons'][side] for f in frames])
                    axes[0,column].plot(times,100*gap,label=label,color=color);axes[1,column].plot(contact_times,load,label=label,color=color)
                axes[0,column].set(title=f'{side.upper()} lowest foot capsule',ylabel='Gap above floor (cm)')
                axes[1,column].set(title=f'{side.upper()} measured foot load',ylabel='Normal force (N)',xlabel='Seconds from saved state')
                axes[0,column].axhline(0,color='gray',linewidth=.5);axes[0,column].legend()
            for ax in axes.flat:ax.grid(alpha=.2)
            fig.suptitle(f"Largest normalized effect-error case: {case['id']}, alternative {variant}\nCurrent geometry and 2 ms-earlier loads; short window does not qualify a step/recovery")
            fig.savefig(out/'native-contact-window.png',dpi=140);plt.close(fig);evidence['plots'].append('native-contact-window.png')
            evidence.update(native_report_sha256=digest(NATIVE/'report.json'),selected_case=case['id'],selected_variant=int(variant),native_gate_passed=native['passed'])
    (out/'report.json').write_text(json.dumps(evidence,indent=2)+'\n')
    (out/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Short predictor evidence</title><style>body{font:17px/1.5 system-ui;max-width:1500px;margin:2rem auto;padding:1rem}img{width:100%}</style><h1>Short predictor evidence</h1><p>Recorded-sequence accuracy and native intervention effects are separate tests. No policy optimization or sustained recovery is shown.</p>'+''.join(f'<p><img src="{p}" alt="{p}"></p>' for p in evidence['plots'])+'<p><a href="report.json">Evidence and source hashes</a></p></html>')
    print(json.dumps(evidence),flush=True)


if __name__=='__main__':main()
