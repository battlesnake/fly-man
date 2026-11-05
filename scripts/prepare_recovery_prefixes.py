"""Qualify native reset prefixes from admitted training trajectories only."""
import json
import os
from pathlib import Path
import shutil
import time
import mujoco
import numpy as np
import torch
from human_fly.recovery import RecoveryEnv
from human_fly.recovery_prefix import replay_prefix
from human_fly.stage0 import sha256,source_manifest
from human_fly.sensory import STABILITY_READOUT_VERSION
from human_fly.training_collapse import training_collapse
from scripts.local_recovery_search import inputs,disturbance


def main():
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu' and torch.version.cuda is None
    torch.set_num_threads(2);started=time.monotonic()
    root=Path('artifacts/verification/recovery-prefixes-20261103');root.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,root/'source.py');shutil.copy2('human_fly/recovery_prefix.py',root/'recovery_prefix.py')
    shutil.copy2('ops/recovery-prefix-curriculum-20261103.md',root/'spec.md')
    source=Path('artifacts/teaching/local-search-20261103/review-complete.json')
    review=json.loads(source.read_text());assert review['completed']
    student,basis,pin=inputs();templates=[];snapshots={};checks=[]
    before={k:v.clone() for k,v in student.policy.state_dict().items()}
    env=RecoveryEnv({},horizon=16.,fault_dir=root/'faults',invalid_mode='abort',speed_limit=1000.,
        biomechanical=True,actor_balance_version=STABILITY_READOUT_VERSION)
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    try:
        for row in review['rows']:
            if row['branch']!='searched' or not row['useful_recovery_example']:continue
            assert row['case'] in (0,1,2) and row['seed'] in (761,762)
            path=Path(row['path']);m=json.loads((path/'metrics.json').read_text())
            assert sha256(path/'traces.npz')==row['trace_sha256']
            with np.load(path/'traces.npz') as archive:
                saved={k:archive[k] for k in ('qpos','qvel','act','integration_state','policy_observation','policy_action','impact_gate')}
            for step_count in (100,140,180,250):
                template={'case':row['case'],'seed':row['seed'],'sign':row['sign'],
                    'plan':m['planner_teaching']['plan'],'prefix_steps':step_count,
                    'disturbances':disturbance(row['sign']),'source_path':str(path),'source_trace_sha256':row['trace_sha256']}
                key=f'case-{row["case"]}-step-{step_count}';first=None
                def inspect(step,obs,action,world):
                    for name in ('qpos','qvel','act'):np.testing.assert_array_equal(getattr(world.base.data,name),saved[name][step])
                    state=np.empty(mujoco.mj_stateSize(world.base.model,spec))
                    mujoco.mj_getState(world.base.model,world.base.data,state,spec)
                    np.testing.assert_array_equal(state,saved['integration_state'][step])
                    np.testing.assert_array_equal(obs,saved['policy_observation'][step])
                    assert world.impact.value==saved['impact_gate'][step]
                    if action is not None:np.testing.assert_array_equal(action,saved['policy_action'][step])
                for repeat in range(2):
                    obs,detail=replay_prefix(env,template,student,basis,inspect)
                    assert training_collapse(env.last_aligned_balance) is None
                    state=np.empty(mujoco.mj_stateSize(env.base.model,spec));mujoco.mj_getState(env.base.model,env.base.data,state,spec)
                    snapshot={'integration_state':state,'actor_observation':obs,'critic_observation':env.critic_observation(obs),
                        'previous_control':env.previous_control.copy()}
                    if first is None:first=snapshot
                    else:
                        for name in first:np.testing.assert_array_equal(snapshot[name],first[name])
                snapshots.update({key+'-'+name:value for name,value in first.items()})
                template['id']=key;templates.append(template);checks.append({'id':key,**detail,
                    'recorded_prefix_exact':True,'independent_reset_repeat_exact':True,'training_collapse':False})
                (root/'checks.json').write_text(json.dumps(checks,indent=2)+'\n');print(json.dumps(checks[-1]),flush=True)
    except BaseException as error:
        (root/'failure.json').write_text(json.dumps({'error':repr(error),'qualified_prefixes':len(checks)},indent=2)+'\n');raise
    finally:env.close()
    assert len(templates)==12
    assert all(torch.equal(v,before[k]) for k,v in student.policy.state_dict().items())
    np.savez_compressed(root/'qualified-states.npz',**snapshots)
    report={'passed':True,'templates':templates,'checks':checks,'initializer':pin,
        'source_review_sha256':sha256(source),'snapshot_sha256':sha256(root/'qualified-states.npz'),
        'files':source_manifest('full')['files'],'initialization_decisions':sum(r['prefix_steps']*2 for r in templates),
        'elapsed_seconds':time.monotonic()-started,'scope':'Exact native initialization qualification, no learning or deployment planner.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
