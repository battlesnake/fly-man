"""Qualify reverse coordinates and released-teacher sensing, not new walking."""
from datetime import datetime
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from human_fly.free_root import transfer, spatial_jacobian
from human_fly.free_teacher import Measurement, ScalarTeacherAdapter, ScalarChartError, reference_fields, step_with_measurement
from human_fly.observations import CycleFrame
from human_fly.stage0 import load_components, sha256
from human_fly.runtime import ZONE

OUTPUT = Path('artifacts/verification/free-teacher-feedback-v2-20261105')
BODY = Path('artifacts/verification/free-root-20261104/model.mjb')
PREP = Path('artifacts/verification/repertoire-walk-v2-20261104/report.json')


def state(model,data):
    value=np.empty(mujoco.mj_stateSize(model,mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(model,data,value,mujoco.mjtState.mjSTATE_INTEGRATION)
    return value


def independent_acceleration(old,a,new,b):
    """Native Jacobian derivatives are independent of the analytic adapter."""
    derivatives=[]
    for model,data in ((old,a),(new,b)):
        mujoco.mj_comVel(model,data)
        p=np.zeros((3,model.nv));r=p.copy();root=model.body('pelvis').id
        mujoco.mj_jacDot(model,data,p,r,data.xpos[root],root)
        derivatives.append(np.r_[p,r]@data.qvel)
    old_jac=spatial_jacobian(old,a,old.body('pelvis').id)
    new_jac=spatial_jacobian(new,b,new.body('pelvis').id)
    result=b.qacc.copy()
    result[:6]=np.linalg.solve(old_jac[:,:6],new_jac@b.qacc+derivatives[1]-derivatives[0])
    return result


def main():
    torch.set_num_threads(1)
    started=time.monotonic()
    OUTPUT.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,created_at=datetime.now(ZONE).isoformat(),cases=[],
                physical_substeps=0,teacher_calls=0,learned_updates=0,
                code_sha256={p:sha256(Path(p)) for p in ('human_fly/free_teacher.py',__file__)})
    rows=[]
    env=None
    try:
        diagnostic=Path('artifacts/verification/free-teacher-feedback-20261105/constraint-covariance-audit.json')
        audit=json.loads(diagnostic.read_text())
        assert audit['completed'] and len(audit['cases'])==8
        assert max(c['predicted_constraint_shift_error'] for c in audit['cases'])<1e-7
        assert max(c['diagnostic_shifted_acceleration_error'] for c in audit['cases'])<1e-7
        assert max(c['no_constraint_acceleration_error'] for c in audit['cases'])<1e-7
        report['native_dynamics_difference_evidence_sha256']=sha256(diagnostic)
        qualified=json.loads((BODY.parent/'report.json').read_text())
        assert qualified['passed'] and sha256(BODY)==qualified['model_mjb_sha256']
        for p,h in qualified['code_sha256'].items(): assert sha256(Path(p))==h,p
        sources={s['seed']:s for s in json.loads(PREP.read_text())['splits']['train']['sources']}
        env,norm,teacher,_=load_components('teacher',False,cycles=10,variant='full')
        base=env.unwrapped
        frame=CycleFrame(base,1)
        new=mujoco.MjModel.from_binary_path(str(BODY))
        current, measured=mujoco.MjData(new),mujoco.MjData(new)
        old_pre=mujoco.MjData(base.model)
        adapter=ScalarTeacherAdapter(base.model,new)
        normalizer_count=norm.obs_rms.count.copy() if hasattr(norm.obs_rms.count,'copy') else norm.obs_rms.count
        report.update(body_sha256=sha256(BODY),sources=[],observation_dim=env.observation_space.shape[0])
        for seed in (14,15):
            source=sources[seed]
            assert sha256(Path(source['path']))==source['sha256']
            report['sources'].append(source)
            metrics=json.loads((Path(source['path']).parent/'metrics.json').read_text())
            initial=metrics['initial_reference_time_seconds']; trajectory=metrics['reference_trajectory_index']
            base.init_time=initial;base.current_traj_index=trajectory
            with np.load(source['path']) as archive:
                states=archive['integration_state'][[40,120,220,300]].copy()
                controls=archive['applied_action'][[40,120,220,300]].copy()
            for index,saved,control in zip((40,120,220,300),states,controls):
                mujoco.mj_resetData(base.model,base.data)
                mujoco.mj_setState(base.model,base.data,saved,mujoco.mjtState.mjSTATE_INTEGRATION)
                mujoco.mj_forward(base.model,base.data)
                for timing in ('current','last_substep'):
                    if timing=='last_substep':
                        base.data.ctrl[:]=control
                        mujoco.mj_step(base.model,base.data,nstep=9)
                        mujoco.mj_setState(base.model,old_pre,state(base.model,base.data),mujoco.mjtState.mjSTATE_INTEGRATION)
                        mujoco.mj_step(base.model,base.data)
                        report['physical_substeps']+=10
                    qref,future,relative=reference_fields(base,base.data.time,initial,trajectory)
                    # The upstream implementation is the independent layout oracle.
                    base.qpos_ref=qref.copy();base.qpos_ref_future=future.copy()
                    times=base.data.time+initial+base.dt+np.arange(6)*base.dt
                    _,xs,_=base.trajectory.query_batch(times,trajectory)
                    base.xpos_ref=xs[0]
                    expected,_=base._get_obs()
                    original_q=base.data.qpos.copy();original_v=base.data.qvel.copy()
                    transfer(base.model,base.data,new,current)
                    source_pre=base.data if timing=='current' else old_pre
                    transfer(base.model,source_pre,new,measured)
                    mujoco.mj_forward(new,measured)
                    measurement=Measurement.capture(measured,base.key_body_ids,base.pelvis_id)
                    # v1 falsely required equal native dynamics after a nonlinear
                    # coordinate change. Preserve its failure. v2 independently
                    # expresses ACTUAL free-body acceleration in teacher coordinates;
                    # neither native model nor any constraint force is modified.
                    old_native_acceleration=expected[170:255].copy()
                    oracle=independent_acceleration(base.model,source_pre,new,measured)
                    expected[170:255]=oracle.astype(np.float32)
                    before=state(new,current)
                    actual=adapter.observe(current,measurement,qref,future,relative)
                    np.testing.assert_array_equal(state(new,current),before)
                    np.testing.assert_allclose(adapter.current.qpos,original_q,atol=2e-9,rtol=0)
                    np.testing.assert_allclose(adapter.current.qvel,original_v,atol=2e-9,rtol=0)
                    expected_frame,_,_=frame.transform(expected,base,reference_time=base.data.time+initial+base.dt)
                    actual_frame,_,_=frame.transform(actual,base,reference_time=base.data.time+initial+base.dt)
                    normalized_expected=norm.normalize_obs(expected_frame)
                    normalized_actual=norm.normalize_obs(actual_frame)
                    with torch.inference_mode():
                        expected_action,_=teacher.predict(normalized_expected,deterministic=True)
                        actual_action,_=teacher.predict(normalized_actual,deterministic=True)
                    report['teacher_calls']+=2
                    item=dict(seed=seed,index=index,timing=timing,
                              raw_maximum_error=float(np.abs(actual-expected).max()),
                              qacc_maximum_error=float(np.abs(actual[170:255]-expected[170:255]).max()),
                              normalized_maximum_error=float(np.abs(normalized_actual-normalized_expected).max()),
                              action_maximum_error=float(np.abs(actual_action-expected_action).max()))
                    item['native_dynamics_acceleration_difference']=float(np.abs(old_native_acceleration-expected[170:255]).max())
                    report['cases'].append(item);rows.append((expected,actual))
                    print(json.dumps(item),flush=True)
                    np.testing.assert_allclose(actual,expected,atol=1e-4,rtol=1e-5)
                    np.testing.assert_allclose(normalized_actual,normalized_expected,atol=2e-4,rtol=0)
                    np.testing.assert_allclose(actual_action,expected_action,atol=2e-5,rtol=0)
                    # Independent kinematic derivative, with arbitrary acceleration.
                    measurement.qacc=np.linspace(-.4,.4,new.nv)
                    transformed=adapter.acceleration(measurement)
                    velocities=[];h=1e-6
                    for sign in (-1,1):
                        q=measurement.qpos.copy()
                        mujoco.mj_integratePos(new,q,measurement.qvel,sign*h)
                        adapter.coordinates(q,measurement.qvel+sign*h*measurement.qacc,adapter.measured)
                        velocities.append(adapter.measured.qvel.copy())
                    derivative=(velocities[1]-velocities[0])/(2*h)
                    np.testing.assert_allclose(transformed,derivative,atol=2e-5,rtol=2e-5)
                    item['acceleration_derivative_maximum_error']=float(np.abs(transformed-derivative).max())
        assert report['physical_substeps']==80 and len(rows)==16
        # One actual free-body interval verifies that measurement capture leaves
        # the native integration unchanged, and the cache is from its last substep.
        twin=mujoco.MjData(new)
        mujoco.mj_setState(new,twin,state(new,current),mujoco.mjtState.mjSTATE_INTEGRATION)
        before_time=float(current.time);control=current.ctrl.copy()
        captured=step_with_measurement(new,current,control,base.key_body_ids,base.pelvis_id)
        mujoco.mj_step(new,twin,nstep=10);report['physical_substeps']+=20
        np.testing.assert_array_equal(state(new,current),state(new,twin))
        assert abs(current.time-before_time-.02)<1e-9
        measured.qpos[:]=captured.qpos;measured.qvel[:]=captured.qvel
        mujoco.mj_kinematics(new,measured)
        np.testing.assert_allclose(captured.relative_positions,
                                  (measured.xpos[base.key_body_ids]-measured.xpos[base.pelvis_id]).reshape(-1),atol=1e-12,rtol=0)
        q=current.qpos.copy();v=current.qvel.copy()
        # Root representation refusal remains explicit, not a numerical clipping fix.
        from scipy.spatial.transform import Rotation
        rotation=adapter.initial_rotation@Rotation.from_euler('ZXY',[0,np.pi/2,0]).as_matrix()
        q[3:7]=Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]]
        try:adapter.coordinates(q,v,adapter.measured)
        except ScalarChartError:report['singular_chart_refused']=True
        else:raise AssertionError('Singular teacher chart not refused')
        report['actual_native_capture_parity']=True
        assert norm.obs_rms.count==normalizer_count and not norm.training
        report.update(passed=True,maximum_chart_condition=adapter.maximum_condition,
                      elapsed_seconds=time.monotonic()-started,
                      scope='Actual-free-acceleration teacher observation/coordinate/action parity; 100 engineering substeps, no walking trial, labels or optimizer. Native dynamics equivalence is not claimed.')
    except BaseException as exc:
        report['error']=repr(exc)
        (OUTPUT/'failure.json').write_text(json.dumps({'error':repr(exc)})+'\n')
        raise
    finally:
        if rows:np.savez_compressed(OUTPUT/'observations.npz',expected=np.asarray([x[0] for x in rows]),actual=np.asarray([x[1] for x in rows]))
        (OUTPUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if env is not None:env.close()


if __name__=='__main__':main()
