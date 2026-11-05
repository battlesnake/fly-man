"""Frozen finite-action physical responses on qualified training prefix states."""
import json
import os
from pathlib import Path
import shutil
import time
import mujoco
import numpy as np
import torch
from human_fly.imitation import Student
from human_fly.recovery import RecoveryEnv
from human_fly.recovery_prefix import replay_prefix
from human_fly.sensory import COORDINATE_READOUT_VERSION
from human_fly.stage0 import sha256,source_manifest
from human_fly.steps import capsule_floor_clearance
from scripts.local_recovery_search import inputs

ROOT=Path('artifacts/verification/coordinate-authority-20261104')
SPEC=mujoco.mjtState.mjSTATE_INTEGRATION


def integration(env):
    value=np.empty(mujoco.mj_stateSize(env.base.model,SPEC))
    mujoco.mj_getState(env.base.model,env.base.data,value,SPEC)
    return value


def measurement(env):
    b=env.last_aligned_balance;m=env.base.model;d=env.aligned_sampler.data
    assert abs(d.time-env.base.data.time)<1e-12 and abs(b['time']-d.time)<1e-12
    com=np.asarray(b['com_world']);velocity=np.asarray(b['com_velocity_world'])
    floor=m.geom('floor').id;feet={};jac=np.empty((3,m.nv))
    for side in ('r','l'):
        ids={'toe':[m.geom(f'toes_skin_{i}_{side}').id for i in (1,2)],
             'heel':[m.geom(f'calcn_skin_1_{side}').id]}
        gaps={key:min(capsule_floor_clearance(d.geom_xpos[g],d.geom_xmat[g],m.geom_size[g,0],
                    m.geom_size[g,1],d.geom_xpos[floor,2]) for g in group) for key,group in ids.items()}
        toe=ids['toe'][1];mujoco.mj_jacGeom(m,d,jac,None,toe)
        loads={key:sum(c['normal_force_newtons'] for c in b['contact_solver']['contacts'] if c['geom'] in group)
               for key,group in ids.items()}
        feet[side]={'toe_clearance_m':gaps['toe'],'heel_clearance_m':gaps['heel'],
            'toe_position_world_m':d.geom_xpos[toe].copy().tolist(),
            'toe_relative_com_m':(d.geom_xpos[toe]-com).tolist(),
            'toe_velocity_world_mps':(jac@d.qvel).tolist(),
            'toe_velocity_relative_com_mps':(jac@d.qvel-velocity).tolist(),
            'normal_load_newtons':loads,'total_normal_load_newtons':b['feet'][side]['normal_force_newtons']}
    return {'time':float(d.time),'feet':feet,'aligned_balance':b,
        'velocity_error_mps':float(np.linalg.norm(velocity[:2]-[1.,0.])),
        'angular_momentum_magnitude':float(np.linalg.norm(b['whole_body_angular_momentum'])),
        'pose_mae':float(env.last_pose_mae)}


def main():
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu' and torch.version.cuda is None
    torch.set_num_threads(2);started=time.monotonic()
    prior=Path('artifacts/recovery/prefix-coordinate-temporal-20261104')
    assert json.loads((prior/'pipeline-complete.json').read_text())['completed']
    assert not json.loads((prior/'stability-admission.json').read_text())['admitted']
    ROOT.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,ROOT/'source.py');shutil.copy2('ops/coordinate-authority-audit-20261104.md',ROOT/'spec.md')
    bank=Path('artifacts/verification/recovery-prefixes-20261103')
    prepared=json.loads((bank/'report.json').read_text());assert prepared['passed']
    assert prepared['files']==source_manifest('full')['files']
    assert sha256(bank/'qualified-states.npz')==prepared['snapshot_sha256']
    with np.load(bank/'qualified-states.npz') as archive:saved={key:archive[key] for key in archive.files}
    prefix_student,basis,pin=inputs()
    actor=json.loads(Path('artifacts/verification/coordinate-actor-20261104/report.json').read_text())
    assert actor['passed'] and sha256(Path(actor['initializer']))==actor['initializer_sha256']
    student=Student(actor['initializer'],backend='compiled');policy=student.policy
    assert torch.count_nonzero(policy.coordinate_decoder.weight)==0
    np.testing.assert_array_equal(policy.coordination_basis.numpy(),basis)
    frozen=[{k:v.clone() for k,v in p.state_dict().items()} for p in (prefix_student.policy,policy)]
    variants=[('zero',None,0.)]+[(f'mode-{mode}-{label}',mode,sign*.04) for mode in range(8) for label,sign in (('plus',1),('minus',-1))]
    manifest={**source_manifest('full'),'initializer':actor['initializer'],'initializer_sha256':actor['initializer_sha256'],
        'prefix_bank_sha256':sha256(bank/'report.json'),'prefix_snapshot_sha256':prepared['snapshot_sha256'],
        'state_spec':int(SPEC),'templates':prepared['templates'],'variants':variants,'continuation_steps':20,'coefficient_magnitude':.04,
        'scope':'Frozen local physical authority only. Prefix planner stops at takeover; no search, learning, recovery or controllability claim.'}
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    env=RecoveryEnv({},horizon=16.,fault_dir=ROOT/'faults',invalid_mode='abort',speed_limit=1000.,
        biomechanical=True,actor_balance_version=COORDINATE_READOUT_VERSION)
    rows=[];prefix_count=0;continuation_count=0;repeat_trace=None
    try:
        for index,template in enumerate(prepared['templates']):
            branches=variants[:1]+([('zero-repeat',None,0.)] if index==0 else [])+variants[1:]
            for name,mode,coefficient in branches:
                if time.time()>float(os.environ['HUMAN_FLY_JOB_DEADLINE_EPOCH'])-30.:
                    raise TimeoutError('No new response branch inside shutdown margin')
                out=ROOT/template['id']/name;out.mkdir(parents=True,exist_ok=False)
                obs,detail=replay_prefix(env,template,prefix_student,basis);prefix_count+=template['prefix_steps']
                current={'integration_state':integration(env),'actor_observation':obs,
                    'critic_observation':env.critic_observation(obs),'previous_control':env.previous_control.copy()}
                for key,value in current.items():np.testing.assert_array_equal(value,saved[template['id']+'-'+key])
                np.savez_compressed(out/'initialization.npz',**current)
                raw=torch.zeros((1,8))
                if mode is not None:raw[0,mode]=coefficient
                frames=[measurement(env)];states=[integration(env)]
                arrays={k:[getattr(env.base.data,k).copy()] for k in ('qpos','qvel','act')}
                observations=[];actions=[];commands=[];fall=None;invalid=None
                for step in range(20):
                    with torch.no_grad():
                        x=torch.from_numpy(obs)[None];base=policy.latent_actions(x)
                        action=policy.coordinate_actions(x,raw)
                        physical=policy.expand_actions(action)[0].numpy()
                    assert np.isfinite(physical).all() and np.max(np.abs(physical))<=1.
                    assert float((action-base).abs().max())<=.1000001
                    observations.append(obs.copy());actions.append(physical.copy());commands.append(action[0].numpy().copy())
                    obs,_,terminal,truncated,info=env.step(physical);continuation_count+=1
                    assert info['invalid_transition'] is None
                    assert not truncated
                    assert np.count_nonzero(env.base.data.xfrc_applied)==0
                    states.append(integration(env));frames.append(measurement(env))
                    for key in arrays:arrays[key].append(getattr(env.base.data,key).copy())
                    if terminal:
                        fall=info['physical_fall'];assert fall is not None
                        break
                trace={**{k:np.asarray(v) for k,v in arrays.items()},'integration_state':np.asarray(states),
                    'state_time':np.asarray([r['time'] for r in frames]),'policy_observation':np.asarray(observations),
                    'policy_action':np.asarray(actions),'physical_commands':np.asarray(commands),'raw_coordinates':raw[0].numpy()}
                np.savez_compressed(out/'traces.npz',**trace)
                (out/'measurements.json').write_text(json.dumps(frames)+'\n')
                if index==0 and name=='zero':repeat_trace=trace
                if name=='zero-repeat':
                    for key,value in trace.items():np.testing.assert_array_equal(value,repeat_trace[key])
                row={'template':template['id'],'case':template['case'],'seed':template['seed'],'variant':name,
                    'mode':mode,'coefficient':coefficient,'path':str(out),'prefix_start_exact':True,
                    'initialization_decisions':detail['initialization_decisions'],'steps':len(actions),
                    'physical_fall':fall,'invalid':invalid,'trace_sha256':sha256(out/'traces.npz'),
                    'samples':{str(t):frames[t] for t in (0,5,10,20) if t<len(frames)}}
                rows.append(row);(out/'result.json').write_text(json.dumps(row,indent=2)+'\n')
                (ROOT/'rows.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(json.dumps({'template':template['id'],'completed_branches':len(rows),
                'initialization_decisions':prefix_count,'continuation_decisions':continuation_count}),flush=True)
        assert len(rows)==205 and all(row['invalid'] is None for row in rows)
        for p,before in zip((prefix_student.policy,policy),frozen):
            assert all(torch.equal(value,p.state_dict()[key]) for key,value in before.items())
        report={'completed':True,'rows':rows,'branches':len(rows),'frozen_weights_exact':True,
            'all_prefix_starts_exact':True,'independent_zero_continuation_exact':True,
            'initialization_decisions':prefix_count,'continuation_decisions':continuation_count,
            'elapsed_seconds':time.monotonic()-started,'scope':manifest['scope']}
        (ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)
    except BaseException as e:
        (ROOT/'failure.json').write_text(json.dumps({'error':repr(e),'completed_branches':len(rows),
            'initialization_decisions':prefix_count,'continuation_decisions':continuation_count},indent=2)+'\n')
        raise
    finally:env.close()


if __name__=='__main__':main()
