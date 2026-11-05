"""Compare an experimental free root in Cartesian mechanics; no controller."""
from datetime import datetime
import json
from pathlib import Path
import time
import mujoco
import numpy as np

from human_fly.free_root import build, transfer, spatial_jacobian
from human_fly.stage0 import sha256
from human_fly.runtime import ZONE

SOURCE=Path('/home/mark/tmp/human-fly/sources/msgym/msgym/MS-Human-700/MS-Human-700.xml')
OUTPUT=Path('artifacts/verification/free-root-20261104')


def main():
    OUTPUT.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report={'passed':False,'created_at':datetime.now(ZONE).isoformat(),'source_sha256':sha256(SOURCE),
            'code_sha256':{p:sha256(Path(p)) for p in ('human_fly/free_root.py',__file__)}}
    try:
        old=mujoco.MjModel.from_xml_path(str(SOURCE));a=mujoco.MjData(old)
        spec,new=build(SOURCE);b=mujoco.MjData(new)
        # Preserve structural/mechanical quantities, not integer joint IDs whose
        # indexing necessarily changes when six root joints become one.
        attrs=('body_mass','body_inertia','body_ipos','body_iquat','geom_size','geom_type',
               'geom_bodyid','geom_contype','geom_conaffinity','geom_friction','geom_solref','geom_solimp',
               'actuator_gainprm','actuator_biasprm','actuator_dynprm','actuator_lengthrange','actuator_ctrlrange',
               'eq_data','eq_type','tendon_stiffness','tendon_damping')
        for name in attrs:np.testing.assert_array_equal(getattr(old,name),getattr(new,name),err_msg=name)
        assert (old.nbody,old.ngeom,old.ntendon,old.neq)==(new.nbody,new.ngeom,new.ntendon,new.neq)
        for i in range(old.nbody):assert old.body(i).name==new.body(i).name
        for i in range(old.nu):assert old.actuator(i).name==new.actuator(i).name
        for name in ('timestep','integrator','solver','iterations','ls_iterations','tolerance','gravity'):
            np.testing.assert_array_equal(getattr(old.opt,name),getattr(new.opt,name))
        cases=[]
        for seed in (10,11):
            path=Path(f'artifacts/imitation/fullbody-teacher-train/seed-{seed}/traces.npz')
            with np.load(path) as archive:
                for index in (0,40,100):cases.append((f'teacher-{seed}-{index}',archive['integration_state'][index].copy()))
        spec_state=mujoco.mjtState.mjSTATE_INTEGRATION
        with np.load('artifacts/repertoire/public-mocap-v1-20261104/training/invalid-state.npz') as archive:
            cases.append(('fault-before',archive['before'].copy()));actual_control_state=archive['after'].copy()
        library=json.loads(Path('artifacts/mocap/oriented-curriculum-20261104/report.json').read_text())
        for item in library['clips']:
            if not item['kinematic_screen_passed'] or item['split']!='train':continue
            with np.load(item['reference']) as archive:
                for index in (0,len(archive['qpos'])//2):
                    mujoco.mj_resetData(old,a);a.qpos[:]=archive['qpos'][index];a.qvel[:]=archive['qvel'][index];a.act[:]=.15
                    state=np.empty(mujoco.mj_stateSize(old,spec_state));mujoco.mj_getState(old,a,state,spec_state)
                    cases.append((item['id']+'-'+str(index),state))
        rows=[]
        for label,state in cases:
            mujoco.mj_resetData(old,a);mujoco.mj_setState(old,a,state,spec_state)
            mujoco.mj_fwdPosition(old,a);mujoco.mj_fwdVelocity(old,a)
            transfer(old,a,new,b)
            errors={}
            for name in ('xpos','xmat','geom_xpos','geom_xmat','actuator_length','actuator_velocity','cvel'):
                errors[name]=float(np.max(np.abs(getattr(a,name)-getattr(b,name))))
                np.testing.assert_allclose(getattr(a,name),getattr(b,name),atol=2e-8,rtol=2e-8,err_msg=label+'/'+name)
            assert a.ncon==b.ncon
            np.testing.assert_allclose(a.contact.dist[:a.ncon],b.contact.dist[:b.ncon],atol=1e-8,rtol=1e-8)
            np.testing.assert_array_equal(a.contact.geom[:a.ncon],b.contact.geom[:b.ncon])
            # Kinetic energy is invariant even though root generalized velocity
            # components and the mass matrix use different coordinate bases.
            ma=np.zeros((old.nv,old.nv));mb=ma.copy()
            mujoco.mj_fullM(old,a,ma);mujoco.mj_fullM(new,b,mb)
            energy_a=float(.5*a.qvel@ma@a.qvel);energy_b=float(.5*b.qvel@mb@b.qvel)
            np.testing.assert_allclose(energy_a,energy_b,atol=1e-6,rtol=2e-8)
            rows.append({'case':label,'maximum_errors':errors,'kinetic_energy_J':[energy_a,energy_b],'ncon':int(a.ncon)})
        # Converted original neutral keyframe, without silently retaining the old layout.
        mujoco.mj_resetData(old,a);a.qpos[:]=old.key_qpos[0];transfer(old,a,new,b)
        np.testing.assert_allclose(new.key_qpos[0],b.qpos,atol=1e-12,rtol=1e-12)
        mujoco.mj_saveModel(new,str(OUTPUT/'model.mjb'))
        (OUTPUT/'model.xml').write_text(spec.to_xml())
        # One controlled counterfactual to the saved fault: same initial physical
        # state, activation and recorded command, but quaternion root coordinates.
        fault=next(state for label,state in cases if label=='fault-before')
        mujoco.mj_setState(old,a,actual_control_state,spec_state);control=a.ctrl.copy()
        mujoco.mj_resetData(old,a);mujoco.mj_setState(old,a,fault,spec_state);transfer(old,a,new,b);b.ctrl[:]=control
        substeps=[];states=[]
        for i in range(11):
            mujoco.mj_fwdPosition(new,b);mujoco.mj_fwdVelocity(new,b)
            jac=spatial_jacobian(new,b,new.body('pelvis').id)
            substeps.append({'time':float(b.time),'maximum_generalized_speed':float(np.abs(b.qvel).max()),
                             'world_angular_speed_rad_s':float(np.linalg.norm((jac@b.qvel)[3:])),
                             'root_quaternion_norm':float(np.linalg.norm(b.qpos[3:7])),'warning_counts':b.warning.number.tolist()})
            state=np.empty(mujoco.mj_stateSize(new,spec_state));mujoco.mj_getState(new,b,state,spec_state);states.append(state)
            if i<10:mujoco.mj_step(new,b)
        np.savez_compressed(OUTPUT/'fault-counterfactual.npz',integration_state=np.asarray(states),ctrl=control)
        report.update(passed=True,nq=86,nv=85,muscles=700,mechanical_array_checks=list(attrs),cases=rows,
                      fault_counterfactual=substeps,model_mjb_sha256=sha256(OUTPUT/'model.mjb'),native_steps=10,
                      elapsed_seconds=time.monotonic()-started,
                      scope='Coordinate-conversion/mechanics and one saved-command counterfactual only; no trained controller or recovery claim. Solver warm starts reset.')
        print(json.dumps({k:v for k,v in report.items() if k!='cases'}),flush=True)
    except BaseException as exc:
        report['error']=repr(exc);(OUTPUT/'failure.json').write_text(json.dumps({'error':repr(exc)})+'\n');raise
    finally:(OUTPUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
