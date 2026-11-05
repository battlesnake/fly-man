"""Held-out prediction metrics only; no policy, physics or recovery claim."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch

from human_fly.short_predictor import ROOT,TARGET,ShortPredictor,dataset,digest
from human_fly.runtime import ZONE
from scripts.train_short_predictor import qualification,verify_runtime


def errors(predicted,target):
    difference=predicted-target
    return np.c_[np.linalg.norm(difference[:,:6].reshape(-1,2,3),axis=2).mean(1),np.linalg.norm(difference[:,6:],axis=1)]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);qualified=qualification();r=json.loads((a.training/'result.json').read_text())
    assert r['completed_endpoint'] and r['stop_reason']=='complete' and r['iterations']==TARGET and not (a.training/'failure.json').exists()
    verify_runtime(r,a.training);assert digest(r['checkpoint'])==r['checkpoint_sha256']
    saved=torch.load(r['checkpoint'],map_location='cpu',weights_only=True)
    assert saved['production'] and saved['qualification_sha256']==qualified
    rows,norms,metadata=dataset();learner=ShortPredictor(rows,norms,metadata);learner.restore(saved)
    output=ROOT/'review';output.mkdir(exist_ok=False);report=dict(completed=False,physical_decisions=0,actor_updates=0)
    try:
        validation=rows['validation'];members=[];zero_members=[]
        for model in learner.models:
            normal=[];zero=[]
            with torch.inference_mode():
                for offset in range(0,len(validation['x']),128):
                    x=torch.from_numpy(validation['x'][offset:offset+128]);normal.append(model(x).numpy())
                    changed=x.clone();changed[:,871:2251]=torch.from_numpy(-norms['x_mean'][871:2251]/norms['x_std'][871:2251])
                    zero.append(model(changed).numpy())
            members.append(np.concatenate(normal)*norms['y_std']+norms['y_mean'])
            zero_members.append(np.concatenate(zero)*norms['y_std']+norms['y_mean'])
        members=np.asarray(members);predicted=members.mean(0);target=validation['raw_y'];baseline=validation['baseline']
        error=errors(predicted,target);base_error=errors(baseline,target);strata={};passed=True
        for name in ('calm','motor-noise','post-pulse'):
            mask=validation['stratum']==name;assert mask.any()
            med=np.median(error[mask],axis=0);p90=np.quantile(error[mask],.9,axis=0);base=np.median(base_error[mask],axis=0)
            ok=bool(np.all(med<=[.02,.2]) and np.all(p90<=[.06,.5]) and np.all(med<=.8*base))
            passed=passed and ok
            strata[name]=dict(windows=int(mask.sum()),median_heel_m=float(med[0]),p90_heel_m=float(p90[0]),
                median_root_velocity_mps=float(med[1]),p90_root_velocity_mps=float(p90[1]),
                maximum_error=error[mask].max(0).tolist(),baseline_median=base.tolist(),passed=ok)
        per_seed={str(seed):dict(windows=int((validation['seed']==seed).sum()),
            median_error=np.median(error[validation['seed']==seed],axis=0).tolist()) for seed in sorted(set(validation['seed'].tolist()))}
        np.savez_compressed(output/'predictions.npz',members=members,prediction=predicted,target=target,baseline=baseline,
            seed=validation['seed'],stratum=validation['stratum'],episode=validation['episode'],index=validation['index'])
        report.update(completed=True,prediction_gate_passed=passed,created_at=datetime.now(ZONE).isoformat(),
            checkpoint_sha256=r['checkpoint_sha256'],qualification_sha256=qualified,metadata=metadata,strata=strata,per_seed=per_seed,
            ensemble_spread_rms=float(np.sqrt(np.mean(members.var(0)))),
            zero_future_command_prediction_rms_change=float(np.sqrt(np.mean((predicted-np.asarray(zero_members).mean(0))**2))),
            future_command_sensitivity_scope='Artificial zero-sequence sensitivity, not native causal action validation.',
            scope='200ms offline action-conditioned prediction only. Future commands supplied; no native proposal/contact validation or policy/recovery claim.')
    except BaseException as exc:
        report['error']=repr(exc);(output/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
