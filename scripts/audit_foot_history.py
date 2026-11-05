"""Fixed diagnostic of causal graph history on existing foot-feature recordings."""
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from human_fly.imitation import Student
from human_fly.stage0 import sha256


def main():
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu' and torch.version.cuda is None
    torch.set_num_threads(2); started=time.monotonic()
    root=Path('artifacts/verification/foot-history-20261104');root.mkdir(exist_ok=False)
    shutil.copy2(__file__,root/'source.py')
    shutil.copy2('ops/foot-history-audit-20261104.md',root/'spec.md')
    prior=Path('artifacts/verification/foot-features-20261104-v3')
    report=json.loads((prior/'report.json').read_text());assert report['completed']
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    assert sha256(Path(pin['checkpoint']))==pin['checkpoint_sha256']==report['checkpoint_sha256']
    policy=Student(pin['checkpoint'],backend='compiled').policy
    frozen={k:v.clone() for k,v in policy.state_dict().items()}
    samples=[]; checked=0
    try:
        with np.load(prior/'diagnostic-predictions.npz') as old, torch.no_grad():
            for r in report['recordings']:
                path=Path(r['path']); label=r['label']
                for name,key in [('traces.npz','trace_sha256'),('telemetry.json','telemetry_sha256'),('teaching-commands.npz','commands_sha256')]:
                    assert sha256(path/name)==r[key]
                times=old[label+'_time'].copy();targets=old[label+'_actual'].copy()
                old_predictions=old[label+'_prediction'].copy()
                with np.load(path/'traces.npz') as trace,np.load(path/'teaching-commands.npz') as commands:
                    indices=np.rint(times/.02).astype(int)
                    np.testing.assert_allclose(trace['observation_time'][indices],times,atol=1e-12,rtol=0)
                    assert np.all(indices>=4)
                    needed=sorted({int(i-lag) for i in indices for lag in (0,1,4)})
                    features={}
                    for i in needed:
                        obs=torch.from_numpy(trace['policy_observation'][i:i+1])
                        h=policy.graph_features(obs)
                        mean=policy.base_commands(obs,h)
                        np.testing.assert_array_equal(mean.numpy()[0],commands['mean'][i])
                        features[i]=h.numpy()[0].copy();checked+=1
                    x=np.asarray([np.concatenate([features[int(i-lag)] for lag in (0,1,4)]) for i in indices],dtype=np.float64)
                assert x.shape==(r['count'],1536) and np.isfinite(x).all()
                samples.append({'label':label,'seed':r['seed'],'time':times,'x':x,'y':targets,'current_prediction':old_predictions})
        fit=[r for r in samples if r['seed']==761]; held=[r for r in samples if r['seed']==762]
        x=np.concatenate([r['x'] for r in fit]);y=np.concatenate([r['y'] for r in fit])
        xm,ym=x.mean(0),y.mean(0);xs=np.maximum(x.std(0),1e-5);ys=np.maximum(y.std(0),1e-5)
        z=(x-xm)/xs;a=z.T@z/len(z)+1e-3*np.eye(1536);b=z.T@((y-ym)/ys)/len(z)
        w=np.linalg.solve(a,b);assert np.max(np.abs(a@w-b))<1e-8
        def score(actual,predicted):
            error=np.square(actual-predicted);denom=np.square(actual-actual.mean(0)).sum(0)
            return {'rmse':np.sqrt(error.mean(0)).tolist(),'r2':(1-error.sum(0)/denom).tolist()}
        rows=[];arrays={}
        for r in samples:
            p=((r['x']-xm)/xs)@w*ys+ym;r['prediction']=p
            rows.append({'label':r['label'],'seed':r['seed'],'count':len(p),
                'current_output':score(r['y'],r['current_prediction']),'causal_history':score(r['y'],p)})
            for k in ('time','y','current_prediction','prediction'):arrays[r['label']+'_'+k]=r[k]
        actual=np.concatenate([r['y'] for r in held]);new=np.concatenate([r['prediction'] for r in held])
        old=np.concatenate([r['current_prediction'] for r in held])
        baseline=score(actual,old)
        np.testing.assert_allclose(baseline['r2'],report['held_out']['r2'],rtol=0,atol=1e-12)
        assert len(x)==report['fit_rows'] and len(actual)==report['held_out_rows']
        assert all(torch.equal(v,policy.state_dict()[k]) for k,v in frozen.items())
        result={'completed':True,'parent_report_sha256':sha256(prior/'report.json'),
            'parent_predictions_sha256':sha256(prior/'diagnostic-predictions.npz'),
            'checkpoint_sha256':pin['checkpoint_sha256'],'lag_seconds':[0,.02,.08],
            'input_dimensions':1536,'ridge':.001,'fit_rows':len(x),'held_out_rows':len(actual),
            'recorded_mean_actions_exact':True,'checked_history_frames':checked,'frozen_tensors_exact':True,
            'fit_seed':761,'held_out_seed':762,'labels':report['labels'],'units':report['units'],
            'held_out_current_output':baseline,'held_out_causal_history':score(actual,new),
            'recordings':rows,'elapsed_seconds':time.monotonic()-started,
            'scope':'Linear read-only diagnostic with three times as many inputs and one excluded training start; no motor policy, simulation or recovery claim.'}
        np.savez_compressed(root/'predictions.npz',**arrays)
        (root/'report.json').write_text(json.dumps(result,indent=2)+'\n')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained'); yy=np.arange(8)
        for scores,offset,label in ((baseline,-.18,'Current graph output'),(result['held_out_causal_history'],.18,'Current + 20/80 ms history')):
            axes[0].barh(yy+offset,scores['r2'],height=.35,label=label)
            scale=np.asarray(report['held_out']['fitting_mean_rmse'])
            axes[1].barh(yy+offset,np.asarray(scores['rmse'])/scale,height=.35,label=label)
        for ax in axes:ax.set(yticks=yy,yticklabels=report['labels']);ax.legend(fontsize=8)
        axes[0].set_xlabel('Held-out R²');axes[0].axvline(0,color='black',linewidth=.8)
        axes[1].set_xlabel('RMSE / fitting-mean RMSE');axes[1].axvline(1,color='black',linewidth=.8)
        fig.suptitle('Does recent graph history expose foot motion?\nFit seed 761; check seed 762. Diagnostic only; input dimension also triples.')
        for ext in ('png','svg'):fig.savefig(root/('history-decodability.'+ext),dpi=140)
        plt.close(fig)
        print(json.dumps({k:v for k,v in result.items() if k!='recordings'}),flush=True)
    except BaseException as e:
        (root/'failure.json').write_text(json.dumps({'error':repr(e),'checked_history_frames':checked})+'\n')
        raise


if __name__=='__main__':main()
