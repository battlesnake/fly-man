"""Reproduce a known invalid step and verify explicit numerical-failure handling."""
import argparse
import json
from pathlib import Path
import shutil

import mujoco
import numpy as np
import torch

from human_fly.imitation import Student
from human_fly.recovery import RecoveryEnv
from human_fly.stage0 import source_manifest, sha256


def main(args):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True,exist_ok=False)
    scenarios=json.loads(Path('configs/fullbody-diagnostics.json').read_text())
    config=next(r['config'] for r in scenarios if r['name']=='shoulder-right-jab')
    checkpoint=Path('artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt')
    student=Student(checkpoint,backend='compiled')
    expected_path=Path('artifacts/fullbody/grouped-round2-250k-dev/shoulder-right-jab/seed-101/traces.npz')
    with np.load(expected_path) as archive:
        expected={key:archive[key] for key in ('qpos','qvel','act','policy_action')}
    checks=[]
    for mode in ('abort','terminal'):
        env=RecoveryEnv(config,15.,args.output/mode,mode)
        try:
            observation=env.reset(101)
            for key in ('qpos','qvel','act'):
                np.testing.assert_array_equal(getattr(env.base.data,key),expected[key][0])
            failed=False
            for step in range(300):
                action,_=student.predict(observation)
                previous=observation.copy()
                if step<len(expected['policy_action']):
                    np.testing.assert_array_equal(action,expected['policy_action'][step])
                try:
                    observation,reward,terminated,truncated,info=env.step(action)
                except RuntimeError as error:
                    if mode!='abort' or 'Invalid dynamics:' not in str(error):
                        raise
                    failed=True
                    break
                if info['invalid_transition']:
                    assert mode=='terminal' and terminated and not truncated and reward==-20.
                    assert info['physical_fall'] is None and info['time']==2.7599999999999176
                    np.testing.assert_array_equal(observation,previous)
                    failed=True
                    break
                for key in ('qpos','qvel','act'):
                    np.testing.assert_array_equal(getattr(env.base.data,key),expected[key][step+1])
            assert failed,'Known invalid step did not reproduce'
            failures=list((args.output/mode).glob('*.json')); assert len(failures)==1
            report=json.loads(failures[0].read_text())
            assert report['valid_physical_steps']==len(expected['policy_action'])
            checks.append({'mode':mode,'complete_valid_prefix_bit_identical':True,**report})
            try:
                env.step(action)
            except RuntimeError as error:
                assert 'Reset the recovery environment' in str(error)
            else:
                raise AssertionError('Failed episode was allowed to continue without reset')
            reset_observation=env.reset(100)
            assert np.isfinite(reset_observation).all() and env.base.data.time==0.
            if mode=='terminal':
                with np.load(report['state_file']) as archive:
                    state=archive['integration_state_before']; excitation=archive['excitation']
                native=[]
                model=env.base.model
                original_dt=model.opt.timestep
                for divisor in (1,2,4):
                    model.opt.timestep=original_dt/divisor
                    data=mujoco.MjData(model)
                    mujoco.mj_setState(model,data,state,report['state_spec'])
                    data.ctrl[:]=excitation
                    mujoco.mj_step(model,data,nstep=round(report['control_dt']/model.opt.timestep))
                    valid=abs(data.time-report['expected_next_time'])<1e-9 and all(np.isfinite(getattr(data,k)).all() for k in ('qpos','qvel','act'))
                    native.append({'physics_dt':model.opt.timestep,'actual_final_time':data.time,
                                   'valid_time_and_finite_state':bool(valid),
                                   'maximum_absolute_qvel':float(np.abs(data.qvel).max()),
                                   'warnings':[{'kind':i,'count':int(w.number)} for i,w in enumerate(data.warning) if w.number]})
                model.opt.timestep=original_dt
                assert not native[0]['valid_time_and_finite_state']
        finally:
            env.close()
    result={'sources':source_manifest('full'),'checkpoint':str(checkpoint),
            'checkpoint_sha256':sha256(checkpoint),'expected_trace_sha256':sha256(expected_path),
            'handling_checks':checks,'native_one_interval_replays':native,
            'scope':'One known numerical failure, not a timestep stability study. No physics setting was changed in training or evaluation.'}
    (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    shutil.copy2(__file__,args.output/Path(__file__).name)
    print(json.dumps({'verified_modes':[r['mode'] for r in checks],'native':native}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('artifacts/verification/fullbody-instability-20261030'))
    main(p.parse_args())
