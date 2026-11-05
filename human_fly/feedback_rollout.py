"""Saved native feedback trials, branch snapshots and explicit fall tails."""
import json
from pathlib import Path

import numpy as np

from human_fly.free_teacher import ScalarChartError
from human_fly.mocap_learning import InvalidPhysics
from human_fly.retarget import LANDMARKS
from human_fly.teacher_distillation import state


def rollout(world,policy,horizon,folder,*,snapshot_times=(),minimum_progress=None,lateral_limit=.75):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    arrays={k:[] for k in ('time','integration_state','qpos','qvel','act','model_markers','x','y','controls',
                          'force','force_body','force_time','tail_held')}
    packets=[];invalid=None;chart_events=[];last_action=None
    def record():
        arrays['time'].append(float(world.data.time-world.rollout_start))
        arrays['integration_state'].append(state(world.model,world.data))
        for name in ('qpos','qvel','act'):arrays[name].append(getattr(world.data,name).copy())
        arrays['model_markers'].append(world.view.xpos[world.marker_ids].copy())
    record()
    for step in range(int(round((horizon+1.5)/.02))):
        elapsed=float(world.data.time-world.rollout_start)
        if elapsed>=horizon-1e-9 and (world.first_failure is None or elapsed>=world.first_failure+1.5-1e-9):break
        if world.first_failure is None and any(abs(elapsed-t)<1e-8 for t in snapshot_times):
            packets.append((elapsed,world.packet()))
        x=world.observe();held=False
        try:action=np.asarray(policy(x)).copy()
        except ScalarChartError as exc:
            chart_events.append(dict(time=elapsed,error=str(exc),after_fall=world.first_failure is not None))
            if world.first_failure is None or last_action is None:
                invalid=dict(reason='teacher_chart_refused',time=elapsed);break
            action=last_action.copy();held=True
        try:_,applied=world.step(action)
        except InvalidPhysics as exc:
            invalid=dict(reason='native_numerical_guard',time=elapsed,warnings=exc.warnings.tolist())
            np.savez_compressed(folder/'invalid.npz',before=exc.before,after=exc.after,warnings=exc.warnings)
            break
        arrays['x'].append(x);arrays['y'].append(action);last_action=action.copy()
        arrays['controls'].append(applied['control']);arrays['force'].append(applied['force'])
        arrays['force_body'].append(applied['body']);arrays['force_time'].append(applied['time']);arrays['tail_held'].append(held)
        record()
    points=np.asarray(arrays['model_markers'])[:,0];within=np.asarray(arrays['time'])<=horizon+1e-8
    delta=points[within][-1]-points[0];minimum=float(points[within,2].min())
    required=.7*horizon if minimum_progress is None else minimum_progress
    passed=(invalid is None and world.first_failure is None and arrays['time'][-1]>=horizon-1e-8 and
            minimum>=.65 and delta[0]>=required and abs(delta[1])<=lateral_limit)
    forces=np.asarray(arrays['force']).reshape(-1,3);times=np.asarray(arrays['force_time'])-world.origin_time
    expected=np.zeros_like(forces)
    if world.pulse:
        active=(times>=world.pulse['start']-1e-9)&(times<world.pulse['start']+world.pulse['duration']-1e-9)
        expected[active]=world.pulse['force']
    np.testing.assert_array_equal(forces,expected)
    result=dict(seed=world.seed,source_index=world.source_index,passed=bool(passed),invalid=invalid,
                first_failure_time=world.first_failure,chart_events=chart_events,decisions=len(arrays['x']),
                recorded_seconds=arrays['time'][-1],minimum_pelvis_height_m=minimum,
                forward_progress_m=float(delta[0]),lateral_displacement_m=float(delta[1]),
                pulse=world.pulse,applied_impulse_Ns=(forces.sum(axis=0)*.02).tolist(),
                step_pose_writes=0,root_assistance=0,student_reference_queries=0,path=str(folder))
    np.savez_compressed(folder/'traces.npz',**{k:np.asarray(v) for k,v in arrays.items()},marker_names=list(LANDMARKS))
    (folder/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    return result,packets
