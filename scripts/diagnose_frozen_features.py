"""Fit a diagnostic mechanical decoder; never alters the motor controller."""
from datetime import datetime
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from human_fly.biomechanics import critic_features
from human_fly.imitation import Student
from human_fly.runtime import seconds_available,ZONE
from human_fly.stage0 import sha256


def main():
    assert torch.version.cuda is None and not torch.cuda.is_available()
    assert seconds_available(datetime.now(ZONE),600.)>=590.
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('artifacts/verification/frozen-features-20261103'))
    args=p.parse_args();root=args.output;root.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();torch.set_num_threads(2)
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text());checkpoint=Path(pin['checkpoint'])
    assert sha256(checkpoint)==pin['checkpoint_sha256']=='80bfffd9b69023f1169a429ea2a0fc16479a027704fd51be7cc359a5fa675b18'
    policy=Student(checkpoint,backend='compiled').policy;before={k:v.clone() for k,v in policy.state_dict().items()}
    source=Path('artifacts/verification/temporal-exploration-20261103')
    manifest=json.loads((source/'manifest.json').read_text());assert manifest['checkpoint_sha256']==pin['checkpoint_sha256']
    samples=[];sources=[];maximum=0.
    for path in sorted(source.glob('*/*/seed-*/metrics.json')):
        m=json.loads(path.read_text());telemetry=json.loads((path.parent/'telemetry.json').read_text())
        end=m['physical_fall']['time'] if m['physical_fall'] else m['simulation_seconds']
        count=sum(row['time']<end-1e-9 for row in telemetry[:-1])
        with np.load(path.parent/'traces.npz') as archive,np.load(path.parent/'exploration.npz') as exploration:
            obs=archive['policy_observation'][:count];expected=exploration['mean'][:count]
        target=np.asarray([critic_features(row['aligned_balance'])[:13] for row in telemetry[:count]],dtype=float)
        assert len(target)==len(obs)==count
        features=[];means=[]
        with torch.no_grad():
            # Preserve the recorder's exact one-observation GEMM shape. A
            # batched read changes float32 rounding, not the recorded state.
            for begin in range(count):
                x=torch.from_numpy(obs[begin:begin+1]);h=policy.graph_features(x)
                features.append(h.numpy());means.append(torch.tanh(policy.decoder(h)+x[:,3601:]*policy.impact_decoder(h)).numpy())
        error=float(np.max(np.abs(np.concatenate(means)-expected)));maximum=max(maximum,error)
        assert error==0.,(str(path),error)
        samples.append({'seed':m['seed'],'branch':path.parents[2].name,'scenario':path.parents[1].name,
            'path':str(path.parent),'x':np.concatenate(features).astype(float),'y':target})
        sources.append({'path':str(path.parent),'trace_sha256':sha256(path.parent/'traces.npz'),
            'telemetry_sha256':sha256(path.parent/'telemetry.json'),'rows':count,'seed':m['seed']})
    assert len(samples)==24
    train=[r for r in samples if r['seed'] in (760,761)];held=[r for r in samples if r['seed'] in (762,763)]
    x=np.concatenate([r['x'] for r in train]);y=np.concatenate([r['y'] for r in train])
    xm=x.mean(0);xs=np.maximum(x.std(0),1e-5);ym=y.mean(0);ys=np.maximum(y.std(0),1e-5)
    z=(x-xm)/xs;target=(y-ym)/ys;ridge=1e-3
    weights=np.linalg.solve(z.T@z/len(z)+ridge*np.eye(z.shape[1]),z.T@target/len(z))
    labels=['vx error','vy','vz','net Lx','net Ly','net Lz','pelvis ωx','pelvis ωy','pelvis ωz','upright cosine','height offset','heading sine','heading cosine']
    scales=np.asarray([1,1,1,10,10,10,3,3,3,1,1,1,1]);units=['m/s']*3+['kg m²/s']*3+['rad/s']*3+['unitless','m','unitless','unitless']
    def score(actual,prediction):
        error=(prediction-actual)*scales;constant=(ym-actual)*scales
        variance=np.square(actual-actual.mean(0)).sum(0)
        return {'mae':np.abs(error).mean(0).tolist(),'rmse':np.sqrt(np.square(error).mean(0)).tolist(),
            'fit_mean_rmse':np.sqrt(np.square(constant).mean(0)).tolist(),
            'r2':[float(1-np.square(prediction[:,i]-actual[:,i]).sum()/v) if v>1e-10 else None for i,v in enumerate(variance)]}
    rows=[]
    for r in samples:
        prediction=((r['x']-xm)/xs)@weights*ys+ym
        rows.append({k:v for k,v in r.items() if k not in ('x','y')}|{'split':'fit' if r['seed'] in (760,761) else 'held-out-training-starts','rows':len(prediction),'scores':score(r['y'],prediction)})
    test_x=np.concatenate([r['x'] for r in held]);test_y=np.concatenate([r['y'] for r in held])
    test_prediction=((test_x-xm)/xs)@weights*ys+ym;pooled=score(test_y,test_prediction)
    assert all(torch.equal(v,before[k]) for k,v in policy.state_dict().items())
    np.savez_compressed(root/'diagnostic-decoder.npz',weights=weights,feature_mean=xm,feature_scale=xs,target_mean=ym,target_scale=ys)
    report={'completed':True,'fit_seeds':[760,761],'held_out_training_seeds':[762,763],'fit_rows':len(x),'held_out_rows':len(test_x),
        'ridge':ridge,'labels':labels,'units':units,'held_out':pooled,'episodes':rows,'sources':sources,
        'feature_mean_reconstruction_max_error':maximum,'frozen_weights_exact':True,'checkpoint_sha256':pin['checkpoint_sha256'],
        'elapsed_seconds':time.monotonic()-started,
        'scope':'Read-only linear decodability on four training starts; not motor learning, controllability, or development/final-test performance.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(13,6),layout='constrained')
    indices=np.arange(len(labels));axes[0].barh(indices,pooled['r2']);axes[0].set(yticks=indices,yticklabels=labels,xlabel='Held-out R²');axes[0].axvline(0,color='black',lw=.7)
    ratio=np.asarray(pooled['rmse'])/np.maximum(pooled['fit_mean_rmse'],1e-12)
    axes[1].barh(indices,ratio);axes[1].set(yticks=indices,yticklabels=labels,xlabel='RMSE / fitting-mean predictor RMSE');axes[1].axvline(1,color='black',lw=.7)
    fig.suptitle('Frozen graph: what mechanical information is linearly available?\nFit starts 760–761; diagnostic starts 762–763; no controller was trained')
    for suffix in ('png','svg'):fig.savefig(root/('decodability.'+suffix),dpi=150)
    plt.close(fig);print(json.dumps({k:v for k,v in report.items() if k not in ('episodes','sources')}),flush=True)


if __name__=='__main__':main()
