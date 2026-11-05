"""Frozen endpoint fitting errors versus already saved development predictions."""
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from human_fly.foot_predictor import ROOT,FootPredictor,dataset
from human_fly.intervention_predictor import COLLECTION
from human_fly.short_predictor import digest
from scripts.train_foot_predictor import qualification,verify_runtime


def errors(prediction,target):
    delta=prediction-target
    return np.c_[np.linalg.norm(delta[:,:6].reshape(-1,2,3),axis=2).mean(1),np.linalg.norm(delta[:,6:],axis=1)]


def main():
    torch.set_num_threads(1);started=time.monotonic();out=ROOT/'fit-gap';out.mkdir(exist_ok=False)
    report=dict(completed=False,new_physical_decisions=0,optimizer_updates=0,actor_updates=0)
    try:
        qualified=qualification();r=json.loads((ROOT/'training/result.json').read_text())
        assert r['completed_endpoint'] and r['iterations']==20000 and not (ROOT/'training/failure.json').exists()
        verify_runtime(r,ROOT/'training');assert digest(r['checkpoint'])==r['checkpoint_sha256']
        saved=torch.load(r['checkpoint'],weights_only=True,map_location='cpu');assert saved['qualification_sha256']==qualified
        rows,norms,meta=dataset();learner=FootPredictor(rows,norms,meta);learner.restore(saved)
        before=[[v.detach().clone() for v in m.parameters()] for m in learner.models]
        x=rows['fit']['x'];members=[]
        with torch.inference_mode():
            for model in learner.models:
                p=np.concatenate([model(torch.from_numpy(x[i:i+128])).numpy() for i in range(0,len(x),128)])
                members.append(p*norms['y_std']+norms['y_mean'])
        members=np.asarray(members);prediction=members.mean(0);fit=errors(prediction,rows['fit']['raw_y'])
        n=meta['original_fit_windows'];collection=json.loads((COLLECTION/'report.json').read_text())
        amplitude=np.array([r['amplitude'] for r in collection['rows']]);assert len(amplitude)==len(fit)-n
        groups={'fit/recorded':fit[:n]}
        for a in (.01,.025,.05):groups[f'fit/modified/{a:.3f}']=fit[n:][amplitude==a]
        with np.load(ROOT/'review/predictions.npz') as a:groups['held-out/recorded']=errors(a['prediction'],a['target'])
        with np.load(ROOT/'native-review/comparison.npz') as a:
            groups['held-out/modified/0.050']=errors(a['prediction'][:,1:].reshape(-1,9),a['actual'][:,1:].reshape(-1,9))
        summary={name:dict(rows=len(e),median_heel_m=float(np.median(e[:,0])),p90_heel_m=float(np.quantile(e[:,0],.9)),
            median_velocity_mps=float(np.median(e[:,1])),p90_velocity_mps=float(np.quantile(e[:,1],.9))) for name,e in groups.items()}
        for model,old in zip(learner.models,before):
            for p,q in zip(model.parameters(),old):assert torch.equal(p,q)
        assert learner.updates==20000 and digest(r['checkpoint'])==r['checkpoint_sha256']
        fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
        for name,e in groups.items():
            for i,ax in enumerate(axes):
                scale=100 if i==0 else 1
                values=np.sort(e[:,i]*scale);ax.plot(values,np.arange(1,len(e)+1)/len(e),label=name)
        for ax,title in zip(axes,('Mean heel forecast error (cm)','Root velocity forecast error (m/s)')):
            ax.set(xlabel=title,ylabel='Fraction of windows',xscale='log');ax.grid(alpha=.2)
        axes[0].legend(fontsize=8);fig.suptitle('Frozen foot predictor: fit versus held-out forecasts\n200 ms; states/directions differ, nominal intervention amplitude shown')
        fig.savefig(out/'fit-gap.png',dpi=140);plt.close(fig)
        np.savez_compressed(out/'fit-predictions.npz',members=members,prediction=prediction,target=rows['fit']['raw_y'],seed=rows['fit']['seed'],intervention_amplitude=amplitude)
        report.update(completed=True,summary=summary,fit_inference_rows=len(x),parameter_unchanged=True,
            per_fit_seed={str(s):dict(rows=int(np.sum(rows['fit']['seed']==s)),median_heel_m=float(np.median(fit[rows['fit']['seed']==s,0]))) for s in sorted(set(rows['fit']['seed'].tolist()))},
            checkpoint_sha256=r['checkpoint_sha256'],qualification_sha256=qualified,source_sha256=digest(__file__),
            spec_sha256=digest('ops/predictor-fit-gap-20261105.md'),native_review_sha256=digest(ROOT/'native-review/report.json'),
            offline_review_sha256=digest(ROOT/'review/report.json'),predictions_sha256=digest(out/'fit-predictions.npz'),elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(out/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
