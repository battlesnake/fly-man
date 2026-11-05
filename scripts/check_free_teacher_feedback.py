"""Matched closed-loop teacher controls; no graph learning or root assistance."""
from datetime import datetime
import json
from pathlib import Path
import time
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from human_fly.disturbances import FallMonitor
from human_fly.free_root import transfer
from human_fly.free_teacher import Measurement, ScalarTeacherAdapter, ScalarChartError, reference_fields, step_with_measurement
from human_fly.observations import CycleFrame
from human_fly.retarget import LANDMARKS
from human_fly.runtime import ZONE
from human_fly.stage0 import load_components, sha256
from scripts.qualify_free_teacher import BODY, OUTPUT as QUALIFICATION, state

OUTPUT=Path('artifacts/verification/free-teacher-closed-loop-20261105')
PRIOR=Path('artifacts/verification/free-teacher-continuation-20261104/report.json')


def main():
    torch.set_num_threads(1);started=time.monotonic()
    qualified=json.loads((QUALIFICATION/'report.json').read_text())
    assert qualified['passed'] and sha256(BODY)==qualified['body_sha256']
    for p,h in qualified['code_sha256'].items():assert sha256(Path(p))==h,p
    teacher_manifest=Path('artifacts/imitation/fullbody-teacher-train/manifest.json')
    teacher_sources=json.loads(teacher_manifest.read_text())['files']
    for item in teacher_sources.values():assert sha256(Path(item['path']))==item['sha256'],item['path']
    prior=json.loads(PRIOR.read_text());assert prior['completed'] and len(prior['cases'])==8
    OUTPUT.mkdir(parents=True,exist_ok=False)
    report=dict(completed=False,admission_passed=False,created_at=datetime.now(ZONE).isoformat(),
                cases=[],physical_decisions=0,teacher_calls=0,learned_updates=0,
                qualification_sha256=sha256(QUALIFICATION/'report.json'),
                code_sha256=sha256(Path(__file__)),prior_sha256=sha256(PRIOR),
                body_sha256=sha256(BODY),scope='Released feedback teacher feasibility, not graph behavior, repertoire or push recovery.')
    report['teacher_manifest_sha256']=sha256(teacher_manifest)
    report['teacher_sources']=teacher_sources
    env=None
    try:
        env,norm,teacher,_=load_components('teacher',False,cycles=10,variant='full')
        base=env.unwrapped;frame=CycleFrame(base,1)
        free=mujoco.MjModel.from_binary_path(str(BODY));free_data=mujoco.MjData(free)
        source=mujoco.MjData(base.model);target=mujoco.MjData(base.model)
        adapter=ScalarTeacherAdapter(base.model,free)
        norm_count=float(norm.obs_rms.count)
        for prior_case in prior['cases']:
            source_info=prior_case['source'];path=Path(source_info['path'])
            assert sha256(path)==source_info['sha256']
            metadata=json.loads((path.parent/'metrics.json').read_text())
            initial=metadata['initial_reference_time_seconds'];trajectory=metadata['reference_trajectory_index']
            base.init_time=initial;base.current_traj_index=trajectory
            begin=prior_case['source_index'];seed=prior_case['seed']
            with np.load(path) as a:
                states=a['integration_state'].copy();saved_controls=a['applied_action'].copy()
            for variant in ('scalar','quaternion'):
                folder=OUTPUT/f'{variant}-seed-{seed}-index-{begin}';folder.mkdir()
                model,data=(base.model,base.data) if variant=='scalar' else (free,free_data)
                mujoco.mj_resetData(base.model,source)
                mujoco.mj_setState(base.model,source,states[begin],mujoco.mjtState.mjSTATE_INTEGRATION)
                if variant=='scalar':
                    mujoco.mj_resetData(model,data)
                    mujoco.mj_setState(model,data,states[begin],mujoco.mjtState.mjSTATE_INTEGRATION)
                else:transfer(base.model,source,free,free_data)
                mujoco.mj_forward(model,data)
                measurement=Measurement.capture(data,base.key_body_ids,base.pelvis_id) if variant=='quaternion' else None
                view=mujoco.MjData(model);pelvis=model.body('pelvis').id
                markers=[model.body(n).id for n in LANDMARKS]
                old_markers=[base.model.body(n).id for n in LANDMARKS]
                monitor=FallMonitor(SimpleNamespace(model=model,data=view,pelvis_id=pelvis))
                start=float(data.time);first_failure=None;invalid=None;chart_events=[]
                arrays={k:[] for k in ('time','integration_state','qpos','qvel','act','model_markers','target_markers',
                                      'controls','recorded_controls','observations','policy_actions','ncon','tail_held_command')}
                def record(index):
                    mujoco.mj_setState(model,view,state(model,data),mujoco.mjtState.mjSTATE_INTEGRATION)
                    mujoco.mj_fwdPosition(model,view);mujoco.mj_fwdVelocity(model,view)
                    mujoco.mj_setState(base.model,target,states[index],mujoco.mjtState.mjSTATE_INTEGRATION)
                    mujoco.mj_kinematics(base.model,target)
                    arrays['time'].append(float(data.time-start));arrays['integration_state'].append(state(model,data))
                    for name in ('qpos','qvel','act'):arrays[name].append(getattr(data,name).copy())
                    arrays['model_markers'].append(view.xpos[markers].copy())
                    arrays['target_markers'].append(target.xpos[old_markers].copy())
                    arrays['ncon'].append(int(view.ncon));monitor.sample()
                record(begin)
                for step in range(175):
                    elapsed=float(data.time-start)
                    if elapsed>=2-1e-9 and (first_failure is None or elapsed>=first_failure+1.5-1e-9):break
                    refs=reference_fields(base,data.time,initial,trajectory)
                    held=False
                    try:
                        if variant=='scalar':
                            base.qpos_ref,base.qpos_ref_future=refs[:2]
                            _,positions,_=base.trajectory.query_batch(data.time+initial+base.dt+np.arange(6)*base.dt,trajectory)
                            base.xpos_ref=positions[0];observation,_=base._get_obs()
                        else:observation=adapter.observe(data,measurement,*refs)
                        framed,_,_=frame.transform(observation,base,reference_time=float(data.time)+initial+base.dt)
                        with torch.inference_mode():action,_=teacher.predict(norm.normalize_obs(framed),deterministic=True)
                        report['teacher_calls']+=1
                        control=env.action(action)
                    except ScalarChartError as exc:
                        chart_events.append(dict(time=elapsed,error=str(exc),after_fall=first_failure is not None))
                        if first_failure is None:
                            invalid={'reason':'teacher_coordinate_chart_refused','time':elapsed};break
                        held=True;control=arrays['controls'][-1].copy()
                        action=np.full(700,np.nan);framed=np.full(3601,np.nan)
                    previous=float(data.time);before=state(model,data);warnings=data.warning.number.copy()
                    assert np.isfinite(control).all() and np.min(control)>=0 and np.max(control)<=1
                    assert not np.any(data.qfrc_applied) and not np.any(data.xfrc_applied)
                    if variant=='quaternion':measurement=step_with_measurement(model,data,control,base.key_body_ids,pelvis)
                    else:
                        data.ctrl[:]=control;mujoco.mj_step(model,data,nstep=10)
                    report['physical_decisions']+=1
                    changes=data.warning.number-warnings
                    valid=(abs(float(data.time)-previous-.02)<1e-8 and np.isfinite(data.qpos).all()
                           and np.isfinite(data.qvel).all() and np.isfinite(data.act).all()
                           and np.abs(data.qvel).max()<500 and not np.any(changes))
                    if not valid:
                        invalid=dict(reason='native_numerical_guard',step=step,warning_changes=changes.tolist())
                        np.savez_compressed(folder/'invalid.npz',before=before,after=state(model,data),control=control)
                        break
                    arrays['controls'].append(control.copy());arrays['recorded_controls'].append(saved_controls[begin+step].copy())
                    arrays['observations'].append(framed.copy());arrays['policy_actions'].append(action.copy())
                    arrays['tail_held_command'].append(held)
                    record(begin+step+1)
                    if first_failure is None and (monitor.first is not None or view.xpos[pelvis,2]<.4):first_failure=float(data.time-start)
                actual=np.asarray(arrays['model_markers'])[:,0];expected=np.asarray(arrays['target_markers'])[:,0]
                horizon=np.asarray(arrays['time'])<=2+1e-8
                delta=expected[horizon][-1,:2]-expected[0,:2];distance=float(np.linalg.norm(delta))
                progress=float((actual[horizon][-1,:2]-actual[0,:2])@delta/max(distance,1e-12))
                error=float(np.sqrt(np.mean(np.sum((actual[horizon,:2]-expected[horizon,:2])**2,axis=1))))
                height=float(actual[horizon,2].min())
                passed=(invalid is None and first_failure is None and arrays['time'][-1]>=2-1e-8 and
                        height>=.65 and distance>=.8 and progress>=.8*distance and error<=.15)
                item=dict(variant=variant,seed=seed,source_index=begin,source=source_info,passed=bool(passed),
                          first_failure_time=first_failure,physical_fall=monitor.first,invalid=invalid,chart_events=chart_events,
                          decisions=len(arrays['controls']),recorded_seconds=arrays['time'][-1],minimum_pelvis_height_m=height,
                          source_horizontal_progress_m=distance,actual_progress_along_source_m=progress,horizontal_trajectory_rms_m=error,
                          mean_excitation_change_from_saved=float(np.mean(np.abs(np.asarray(arrays['controls'])-np.asarray(arrays['recorded_controls'])))) if arrays['controls'] else None,
                          step_pose_writes=0,root_assistance=0,initial_measurement='refreshed current state',
                          subsequent_measurement='native previous-substep derived fields',teacher_cycle_frame=1,path=str(folder))
                np.savez_compressed(folder/'traces.npz',**{k:np.asarray(v) for k,v in arrays.items()},marker_names=list(LANDMARKS))
                (folder/'metrics.json').write_text(json.dumps(item,indent=2)+'\n')
                report['cases'].append(item);(OUTPUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
                print(json.dumps(item),flush=True)
        counts={v:sum(c['passed'] for c in report['cases'] if c['variant']==v) for v in ('scalar','quaternion')}
        assert report['physical_decisions']<=2800 and norm_count==float(norm.obs_rms.count) and not norm.training
        report.update(completed=True,passing_cases=counts,admission_passed=min(counts.values())>=6,
                      maximum_chart_condition=adapter.maximum_condition,elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(OUTPUT/'failure.json').write_text(json.dumps({'error':repr(exc)})+'\n');raise
    finally:
        (OUTPUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if env is not None:env.close()


if __name__=='__main__':main()
