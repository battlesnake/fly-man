"""Fixed sixteen-episode native teacher bank; no student fitting."""
from datetime import datetime
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from human_fly.free_teacher import ScalarChartError,step_with_measurement
from human_fly.mocap_learning import InvalidPhysics
from human_fly.retarget import LANDMARKS
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256
from human_fly.teacher_distillation import ROOT,TeacherWorld,pulse,state


def qualify(world):
    output=ROOT/'wrapper-qualification';output.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,physical_decisions=0,code_sha256={p:sha256(Path(p)) for p in
                ('human_fly/teacher_distillation.py',__file__)})
    try:
        x=world.reset(18);packet=world.packet();action=world.teacher_action()
        count=world.teacher_calls
        world.data.time+=123.;world.initial_reference+=7.;world.refresh()
        np.testing.assert_array_equal(x,world.observe());assert world.teacher_calls==count
        world.restore(packet)
        np.testing.assert_array_equal(x,world.observe())
        np.testing.assert_array_equal(action,world.teacher_action())
        for field in vars(packet['measurement']):
            np.testing.assert_array_equal(getattr(packet['measurement'],field),getattr(world.measurement,field))
        twin=mujoco.MjData(world.model)
        mujoco.mj_setState(world.model,twin,packet['integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION)
        world.step(action);report['physical_decisions']+=1
        step_with_measurement(world.model,twin,world.env.action(action),world.key_ids,world.pelvis_id)
        report['physical_decisions']+=1
        np.testing.assert_array_equal(state(world.model,world.data),state(world.model,twin))
        calm_velocity=world.data.qvel.copy()
        world.restore(packet)
        world.pulse=dict(body='thoracic1',force=[40.,0.,0.],start=0.,duration=.02)
        _,applied=world.step(action);report['physical_decisions']+=1
        np.testing.assert_array_equal(applied['force'],[40.,0.,0.])
        np.testing.assert_array_equal(world.data.xfrc_applied[world.model.body('thoracic1').id,:3],[40.,0.,0.])
        change=float(np.abs(world.data.qvel-calm_velocity).max());assert change>1e-8
        report.update(passed=True,reset_and_measurement_exact=True,teacher_action_exact=True,
                      qualified_stepper_parity=True,physical_input_clock_independent=True,
                      force_N=[40,0,0],impulse_Ns=.8,maximum_velocity_change=change,
                      scope='Three discarded engineering decisions; no learning or production episode.')
    finally:(output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    torch.set_num_threads(1);started=time.monotonic()
    ROOT.mkdir(parents=True,exist_ok=False)
    world=None
    report=dict(completed=False,admission_passed=False,created_at=datetime.now(ZONE).isoformat(),cases=[],
                physical_decisions=0,learned_updates=0,code_sha256=sha256(Path(__file__)),
                scope='Six-second training teacher episodes, not learned graph performance or qualified large-push recovery.')
    try:
        world=TeacherWorld();engineering=qualify(world)
        report['engineering_decisions']=engineering['physical_decisions']
        first_count=world.decisions;first_calls=world.teacher_calls
        for seed in range(20,36):
            folder=ROOT/f'teacher-seed-{seed}';folder.mkdir()
            x=world.reset(seed,disturbance=pulse(seed));last_action=None
            arrays={k:[] for k in ('time','integration_state','qpos','qvel','act','model_markers',
                                   'x','y','controls','force','force_body','force_time','tail_held')}
            def record():
                arrays['time'].append(float(world.data.time-world.rollout_start))
                arrays['integration_state'].append(state(world.model,world.data))
                for name in ('qpos','qvel','act'):arrays[name].append(getattr(world.data,name).copy())
                arrays['model_markers'].append(world.view.xpos[world.marker_ids].copy())
            record();chart_events=[]
            for step in range(375):
                elapsed=float(world.data.time-world.rollout_start)
                if elapsed>=6-1e-9 and (world.first_failure is None or elapsed>=world.first_failure+1.5-1e-9):break
                held=False
                try:action=world.teacher_action()
                except ScalarChartError as exc:
                    chart_events.append(dict(time=elapsed,error=str(exc),after_fall=world.first_failure is not None))
                    if world.first_failure is None or last_action is None:raise
                    action=last_action.copy();held=True
                arrays['x'].append(x.copy());arrays['y'].append(action.copy())
                x,applied=world.step(action);report['physical_decisions']+=1;last_action=action.copy()
                arrays['controls'].append(applied['control']);arrays['force'].append(applied['force'])
                arrays['force_body'].append(applied['body']);arrays['force_time'].append(applied['time'])
                arrays['tail_held'].append(held);record()
            position=np.asarray(arrays['model_markers'])[:,0]
            horizon=np.asarray(arrays['time'])<=6+1e-8
            delta=position[horizon][-1]-position[0];minimum=float(position[horizon,2].min())
            admitted=(world.first_failure is None and arrays['time'][-1]>=6-1e-8 and minimum>=.65 and
                      delta[0]>=4.2 and abs(delta[1])<=.75)
            forces=np.asarray(arrays['force']);times=np.asarray(arrays['force_time'])-world.origin_time
            expected=np.zeros_like(forces)
            if world.pulse:
                active=(times>=world.pulse['start']-1e-9)&(times<world.pulse['start']+world.pulse['duration']-1e-9)
                expected[active]=world.pulse['force']
            np.testing.assert_array_equal(forces,expected)
            item=dict(seed=seed,source=world.sources[seed],source_index=100,admitted=bool(admitted),
                      decisions=len(arrays['x']),recorded_seconds=arrays['time'][-1],first_failure_time=world.first_failure,
                      minimum_pelvis_height_m=minimum,forward_progress_m=float(delta[0]),lateral_displacement_m=float(delta[1]),
                      pulse=world.pulse,applied_impulse_Ns=(forces.sum(axis=0)*.02).tolist(),chart_events=chart_events,
                      path=str(folder),step_pose_writes=0,root_assistance=0,student_reference_queries=0)
            np.savez_compressed(folder/'traces.npz',**{k:np.asarray(v) for k,v in arrays.items()},marker_names=list(LANDMARKS))
            (folder/'metrics.json').write_text(json.dumps(item,indent=2)+'\n')
            report['cases'].append(item);(ROOT/'teacher-bank.json').write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps(item),flush=True)
        count=sum(c['admitted'] for c in report['cases'])
        calm=sum(c['admitted'] for c in report['cases'] if c['seed']%2==0)
        assert report['physical_decisions']==world.decisions-first_count and report['physical_decisions']<=6000
        report.update(completed=True,admitted_episodes=count,admitted_calm=calm,admission_passed=count>=12 and calm>=7,
                      teacher_calls=world.teacher_calls-first_calls,elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc)
        if isinstance(exc,InvalidPhysics):np.savez_compressed(ROOT/'invalid.npz',before=exc.before,after=exc.after,warnings=exc.warnings)
        (ROOT/'failure.json').write_text(json.dumps({'error':repr(exc),'physical_decisions':report['physical_decisions']})+'\n');raise
    finally:
        (ROOT/'teacher-bank.json').write_text(json.dumps(report,indent=2)+'\n')
        if world is not None:world.close()


if __name__=='__main__':main()
