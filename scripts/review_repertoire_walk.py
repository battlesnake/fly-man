"""Native muscle-only review of the fixed reference-free walking endpoint."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from types import SimpleNamespace
import mujoco
import numpy as np
import torch
from human_fly.imitation import checkpoint_policy
from human_fly.repertoire import physical_state,normalize,command,VERSION
from human_fly.retarget import LANDMARKS
from human_fly.disturbances import FallMonitor
from human_fly.stage0 import sha256
from human_fly.runtime import ZONE


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--training',type=Path,required=True)
    parser.add_argument('--expected-steps',type=int,choices=(4096,32768),default=4096);args=parser.parse_args()
    result=json.loads((args.training/'result.json').read_text());assert result['completed_endpoint'] and result['steps']==args.expected_steps
    checkpoint=Path(result['checkpoint']);assert sha256(checkpoint)==result['checkpoint_sha256']
    out=args.training.parent/'development';out.mkdir(exist_ok=False);started=time.monotonic();torch.set_num_threads(2)
    prep=Path('artifacts/verification/repertoire-walk-v2-20261104');report=json.loads((prep/'report.json').read_text())
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True);assert saved['algorithm']==VERSION
    assert saved['qualification_sha256']==sha256(prep/'report.json')
    actor=checkpoint_policy(saved,backend='compiled');actor.eval()
    with np.load(prep/'normalization.npz') as a:mean=a['mean'].copy();var=a['var'].copy()
    model=mujoco.MjModel.from_xml_path('/home/mark/tmp/human-fly/sources/msgym/msgym/MS-Human-700/MS-Human-700.xml')
    assert model.opt.timestep==.002
    data=mujoco.MjData(model);base=SimpleNamespace(model=model,data=data,pelvis_id=model.body('pelvis').id)
    names=list(LANDMARKS);ids=[model.body(n).id for n in names];state_spec=mujoco.mjtState.mjSTATE_INTEGRATION
    trials=[];baseline=[]
    for seed in range(100,106):
        path=Path(f'artifacts/recovery/qualified-imitation-20261031/300k/development/calm/seed-{seed}')
        old=json.loads((path/'metrics.json').read_text());baseline.append(old)
        with np.load(path/'traces.npz') as archive:initial=archive['integration_state'][0].copy()
        mujoco.mj_resetData(model,data);mujoco.mj_setState(model,data,initial,state_spec)
        mujoco.mj_fwdPosition(model,data);mujoco.mj_fwdVelocity(model,data)
        monitor=FallMonitor(base);monitor.sample();start=data.xpos[base.pelvis_id].copy()
        arrays={k:[] for k in ('qpos','qvel','act','integration_state','time','model_markers','ncon','policy_action','policy_observation')}
        invalid=None
        def snapshot():
            for key in ('qpos','qvel','act'):arrays[key].append(getattr(data,key).copy())
            state=np.empty(mujoco.mj_stateSize(model,state_spec));mujoco.mj_getState(model,data,state,state_spec)
            arrays['integration_state'].append(state);arrays['time'].append(float(data.time));arrays['ncon'].append(int(data.ncon))
            arrays['model_markers'].append(data.xpos[ids].copy())
        snapshot()
        for step in range(875):
            if data.time>=16 and monitor.first is None:break
            if monitor.first is not None and data.time>=monitor.first['time']+1.5:break
            raw=physical_state(model,data,report['key_body_ids'])
            x=np.r_[normalize(raw,mean,var,report['normalizer_clip'],report['normalizer_epsilon']),command()]
            with torch.no_grad():action=actor(torch.from_numpy(x)[None])[0].numpy()
            previous=float(data.time);data.ctrl[:]=1./(1.+np.exp(-5.*(action-.5)))
            # Only muscles, gravity and contact. No environment/trajectory object,
            # reference query, pose writes, joint forces or reset during this loop.
            mujoco.mj_step(model,data,nstep=10)
            valid=abs(data.time-previous-.02)<1e-8 and np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all() and np.abs(data.qvel).max()<500
            if not valid:
                invalid={'time':previous,'attempted_time':float(data.time),'reason':'nonfinite/divergent state or clock reset'}
                mujoco.mj_setState(model,data,arrays['integration_state'][-1],state_spec);break
            mujoco.mj_fwdPosition(model,data);mujoco.mj_fwdVelocity(model,data)
            arrays['policy_action'].append(action.copy());arrays['policy_observation'].append(x.copy());snapshot();monitor.sample()
        elapsed=float(data.time);fall=monitor.first
        prefall=min(16.,float(fall['time']) if fall else elapsed)
        prefix=max(0,min(len(arrays['model_markers'])-1,int(round(prefall/.02))))
        distance=float(arrays['model_markers'][prefix][0,0]-start[0]);speed=distance/max(prefall,.02)
        trial={'seed':seed,'physical_fall':fall,'invalid_transition':invalid,'recorded_seconds':elapsed,'pre_fall_seconds':prefall,
               'pre_fall_forward_distance_m':distance,'pre_fall_forward_speed_m_s':speed,'checkpoint_sha256':result['checkpoint_sha256'],
               'reset_trace_sha256':sha256(path/'traces.npz'),'live_reference_queries':0,'learner_pose_writes':0,
               'survived_16s':not bool(fall or invalid) and elapsed>=16.-1e-8}
        folder=out/f'seed-{seed}';folder.mkdir();np.savez_compressed(folder/'traces.npz',**{k:np.asarray(v) for k,v in arrays.items()},marker_names=names)
        (folder/'metrics.json').write_text(json.dumps(trial,indent=2)+'\n');trials.append(trial);print(json.dumps(trial),flush=True)
    original_survival=sum(m.get('physical_fall') is None and m.get('invalid_transition') is None for m in baseline)
    original_time=np.mean([min(16.,m['physical_fall']['time'] if m.get('physical_fall') else m['simulation_seconds']) for m in baseline])
    survived=sum(t['survived_16s'] for t in trials);mean_speed=float(np.mean([t['pre_fall_forward_speed_m_s'] for t in trials]))
    passed=survived>=original_survival and not any(t['invalid_transition'] for t in trials) and .75<=mean_speed<=1.25 and np.mean([t['pre_fall_seconds'] for t in trials])>=original_time-.25
    summary={'completed':True,'admission_passed':bool(passed),'original_survival':original_survival,'candidate_survival':survived,
        'mean_pre_fall_forward_speed_m_s':mean_speed,'trials':trials,'checkpoint_sha256':result['checkpoint_sha256'],
        'created_at':datetime.now(ZONE).isoformat(),'elapsed_seconds':time.monotonic()-started,
        'scope':'Six native calm development trials only. No multi-skill, speed-generalization or push-recovery claim.'}
    (out/'report.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='trials'}),flush=True)


if __name__=='__main__':main()
