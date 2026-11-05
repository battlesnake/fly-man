"""Diagnostic only: a separate mechanical sensory pass through the frozen fly graph."""
import json
import math
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from human_fly.imitation import Student
from human_fly.stage0 import sha256
from human_fly.biomechanics import critic_features


def main():
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu' and torch.version.cuda is None
    torch.set_num_threads(2);started=time.monotonic()
    root=Path('artifacts/verification/dedicated-feedback-transmission-20261104');root.mkdir(exist_ok=False)
    shutil.copy2(__file__,root/'source.py');shutil.copy2('ops/dedicated-feedback-transmission-20261104.md',root/'spec.md')
    prior=Path('artifacts/verification/foot-features-20261104-v3')
    reference=json.loads((prior/'report.json').read_text())
    history=json.loads(Path('artifacts/verification/foot-history-20261104/report.json').read_text())
    assert reference['completed'] and history['completed']
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    assert sha256(Path(pin['checkpoint']))==pin['checkpoint_sha256']==reference['checkpoint_sha256']
    policy=Student(pin['checkpoint'],backend='compiled').policy
    frozen={k:v.clone() for k,v in policy.state_dict().items()}
    rng=np.random.default_rng(27110401)
    projection=rng.normal(0,.25/math.sqrt(43),(policy.encoder.out_features,43)).astype(np.float32)
    projected=torch.from_numpy(projection)
    additive_root=Path('artifacts/verification/foot-sensory-transmission-20261104')
    additive_report=json.loads((additive_root/'report.json').read_text())
    assert additive_report['completed']
    assert sha256(additive_root/'fixed-projection.npy')==additive_report['projection_sha256']
    additive_projection=np.load(additive_root/'fixed-projection.npy')
    scale=np.array([.1,.1,2.,1.]*2)
    np.save(root/'fixed-projection.npy',projection)
    active=None; zero_parity=False; logits=[]; additive_sizes=[]; dedicated_sizes=[]
    def inject(module,args,signal):
        assert active is not None and active.shape==signal.shape
        return signal+active if zero_parity else active
    samples=[];checks=[];handle=None;clipped=0;total=0
    try:
        with np.load(prior/'diagnostic-predictions.npz') as previous,torch.no_grad():
            for r in reference['recordings']:
                label=r['label'];path=Path(r['path'])
                assert sha256(path/'traces.npz')==r['trace_sha256']
                assert sha256(path/'teaching-commands.npz')==r['commands_sha256']
                assert sha256(path/'telemetry.json')==r['telemetry_sha256']
                telemetry=json.loads((path/'telemetry.json').read_text())
                times=previous[label+'_time'].copy();y=previous[label+'_actual'].copy()
                with np.load(path/'traces.npz') as trace,np.load(path/'teaching-commands.npz') as commands:
                    indices=np.rint(times/.02).astype(int)
                    np.testing.assert_allclose(trace['observation_time'][indices],times,rtol=0,atol=1e-12)
                    first=torch.from_numpy(trace['policy_observation'][indices[0]:indices[0]+1])
                    original=policy.graph_features(first)
                    active=torch.zeros((1,projection.shape[0]));zero_parity=True
                    handle=policy.encoder.register_forward_hook(inject)
                    zero=policy.graph_features(first)
                    np.testing.assert_array_equal(zero.numpy(),original.numpy())
                    np.testing.assert_array_equal(policy.base_commands(first,zero).numpy()[0],commands['mean'][indices[0]])
                    x=[];zero_parity=False
                    for index,target in zip(indices,y):
                        state=telemetry[index]['aligned_balance'];assert abs(state['time']-trace['observation_time'][index])<1e-12
                        sensor=np.concatenate([target/scale,critic_features(state)]);clipped+=int(np.sum(np.abs(sensor)>5));total+=len(sensor)
                        active=torch.from_numpy(np.clip(sensor,-5,5).astype(np.float32))[None]@projected.T
                        obs=torch.from_numpy(trace['policy_observation'][index:index+1])
                        features=policy.graph_features(obs);x.append(features.numpy()[0].copy())
                        signal=torch.nn.functional.linear(obs[:,:policy.base_observation_dim].contiguous(),policy.encoder.weight,policy.encoder.bias)
                        logits.append(signal.numpy()[0]);dedicated_sizes.append(active.numpy()[0])
                        additive_sizes.append(additive_projection@np.clip(target/scale,-5,5).astype(np.float32))
                    assert torch.count_nonzero(policy.graph_features(obs,silence_readout=True))==0
                    other=obs.clone();other[:,:policy.base_observation_dim]=0.
                    np.testing.assert_array_equal(policy.graph_features(other).numpy(),features.numpy())
                    handle.remove();handle=None
                    np.testing.assert_array_equal(policy.graph_features(first).numpy(),original.numpy())
                samples.append({'label':label,'seed':r['seed'],'time':times,'x':np.asarray(x,dtype=float),
                    'y':y,'current_prediction':previous[label+'_prediction'].copy()})
                checks.append({'label':label,'rows':len(x),'zero_channel_exact':True,'restored_graph_exact':True,'silenced_output_zero':True,'independent_of_legacy_observation':True})
                print(json.dumps({'recording':label,'rows':len(x),'elapsed_seconds':time.monotonic()-started}),flush=True)
        fit=[r for r in samples if r['seed']==761];held=[r for r in samples if r['seed']==762]
        x=np.concatenate([r['x'] for r in fit]);y=np.concatenate([r['y'] for r in fit])
        xm,ym=x.mean(0),y.mean(0);xs=np.maximum(x.std(0),1e-5);ys=np.maximum(y.std(0),1e-5)
        z=(x-xm)/xs;a=z.T@z/len(z)+1e-3*np.eye(x.shape[1]);b=z.T@((y-ym)/ys)/len(z)
        w=np.linalg.solve(a,b);assert np.max(np.abs(a@w-b))<1e-8
        def score(y,p):
            squared=(y-p)**2;denom=((y-y.mean(0))**2).sum(0)
            return {'rmse':np.sqrt(squared.mean(0)).tolist(),'r2':(1-squared.sum(0)/denom).tolist()}
        rows=[];arrays={}
        for r in samples:
            r['prediction']=((r['x']-xm)/xs)@w*ys+ym
            rows.append({'label':r['label'],'seed':r['seed'],'count':len(r['y']),
                'current_output':score(r['y'],r['current_prediction']), 'dedicated_mechanical_channel':score(r['y'],r['prediction'])})
            for key in ('time','y','prediction','current_prediction'):arrays[r['label']+'_'+key]=r[key]
        actual=np.concatenate([r['y'] for r in held]);prediction=np.concatenate([r['prediction'] for r in held])
        baseline=score(actual,np.concatenate([r['current_prediction'] for r in held]))
        np.testing.assert_allclose(baseline['r2'],reference['held_out']['r2'],rtol=0,atol=1e-12)
        assert len(x)==reference['fit_rows'] and len(actual)==reference['held_out_rows']
        assert all(torch.equal(v,policy.state_dict()[k]) for k,v in frozen.items())
        result={'completed':True,'parent_report_sha256':sha256(prior/'report.json'),'additive_report_sha256':sha256(Path('artifacts/verification/foot-sensory-transmission-20261104/report.json')),
            'parent_predictions_sha256':sha256(prior/'diagnostic-predictions.npz'),
            'checkpoint_sha256':pin['checkpoint_sha256'],'projection_sha256':sha256(root/'fixed-projection.npy'),
            'projection_seed':27110401,'projection_std':.25/math.sqrt(43),'supplied_feature_count':43,'physical_scales':scale.tolist(),
            'clipped_sensor_values':clipped,'sensor_values':total,'ridge':.001,
            'fit_seed':761,'held_out_seed':762,'fit_rows':len(x),'held_out_rows':len(actual),
            'labels':reference['labels'],'units':reference['units'],'held_out_current_output':baseline,
            'held_out_dedicated_mechanical_channel':score(actual,prediction),'recordings':rows,'checks':checks,
            'frozen_tensors_exact':True,
            'old_encoder_logit_rms':float(np.sqrt(np.mean(np.asarray(logits)**2))),
            'old_encoder_abs_logit_over_3_fraction':float(np.mean(np.abs(logits)>3)),
            'dedicated_logit_rms':float(np.sqrt(np.mean(np.asarray(dedicated_sizes)**2))),
            'additive_foot_logit_rms':float(np.sqrt(np.mean(np.asarray(additive_sizes)**2))),
            'elapsed_seconds':time.monotonic()-started,
            'scope':'The decoded current quantities are explicitly supplied to graph inputs. Transmission engineering only, not recovery or a deployable controller.'}
        np.savez_compressed(root/'predictions.npz',**arrays)
        (root/'report.json').write_text(json.dumps(result,indent=2)+'\n')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained');yy=np.arange(8)
        for scores,offset,label in ((baseline,-.18,'Original graph'),(result['held_out_dedicated_mechanical_channel'],.18,'Separate mechanical graph pass')):
            axes[0].barh(yy+offset,scores['r2'],height=.35,label=label)
            axes[1].barh(yy+offset,np.asarray(scores['rmse'])/reference['held_out']['fitting_mean_rmse'],height=.35,label=label)
        for ax in axes:ax.set(yticks=yy,yticklabels=reference['labels']);ax.legend(fontsize=8)
        axes[0].set_xlabel('Held-out R²');axes[0].axvline(0,color='black',lw=.8)
        axes[1].set_xlabel('RMSE / fitting-mean RMSE');axes[1].axvline(1,color='black',lw=.8)
        fig.suptitle('Can a separate mechanical pass carry foot signals through the fly graph?\nTargets are supplied to inputs: transmission test, not motor learning or recovery.')
        for ext in ('png','svg'):fig.savefig(root/('sensory-transmission.'+ext),dpi=140)
        plt.close(fig)
        print(json.dumps({k:v for k,v in result.items() if k not in ('recordings','checks')}),flush=True)
    except BaseException as e:
        (root/'failure.json').write_text(json.dumps({'error':repr(e),'completed_recordings':checks})+'\n');raise
    finally:
        if handle is not None:handle.remove()


if __name__=='__main__':main()
