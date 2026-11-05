"""Isolate failed acceleration parity; no stepping, teacher or optimization."""
import hashlib
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from human_fly.free_root import transfer,spatial_jacobian
from human_fly.free_teacher import Measurement,ScalarTeacherAdapter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('artifacts/verification/free-teacher-feedback-20261105/acceleration-audit.json'))
    output=parser.parse_args().output
    assert not output.exists()
    old=mujoco.MjModel.from_xml_path('/home/mark/tmp/human-fly/sources/msgym/msgym/MS-Human-700/MS-Human-700.xml')
    new=mujoco.MjModel.from_binary_path('artifacts/verification/free-root-20261104/model.mjb')
    a,b=mujoco.MjData(old),mujoco.MjData(new)
    with np.load('artifacts/imitation/fullbody-teacher-train/seed-14/traces.npz') as archive:saved=archive['integration_state'][40].copy()
    mujoco.mj_setState(old,a,saved,mujoco.mjtState.mjSTATE_INTEGRATION);mujoco.mj_forward(old,a)
    transfer(old,a,new,b);mujoco.mj_forward(new,b)
    adapter=ScalarTeacherAdapter(old,new)
    measurement=Measurement.capture(b,[old.body('sternum').id],old.body('pelvis').id)
    transformed=adapter.acceleration(measurement)
    derivatives=[];h=1e-6
    for sign in (-1,1):
        q=b.qpos.copy();mujoco.mj_integratePos(new,q,b.qvel,sign*h)
        adapter.coordinates(q,b.qvel+sign*h*b.qacc,adapter.measured)
        derivatives.append(adapter.measured.qvel.copy())
    derivative=(derivatives[1]-derivatives[0])/(2*h)
    jac=spatial_jacobian(old,a,old.body('pelvis').id)[:,:6]
    free_jac=spatial_jacobian(new,b,new.body('pelvis').id)[:,:6]
    transform=np.eye(old.nv);transform[:6,:6]=np.linalg.solve(jac,free_jac)
    ma=np.zeros((old.nv,old.nv));mb=ma.copy()
    mujoco.mj_fullM(old,a,ma);mujoco.mj_fullM(new,b,mb)
    report=dict(physical_steps=0,teacher_calls=0,learned_updates=0,
                derivative_max_error=float(np.abs(transformed-derivative).max()),
                coordinate_acceleration_difference=float(np.abs(a.qacc-transformed).max()),
                mass_covariance_error=float(np.abs(transform.T@ma@transform-mb).max()),
                options={},model_arrays={},constraints={})
    for name in ('timestep','integrator','solver','iterations','ls_iterations','tolerance','ls_tolerance','cone','jacobian','enableflags','disableflags'):
        report['options'][name]=[float(getattr(m.opt,name)) for m in (old,new)]
    for name in ('body_invweight0','dof_invweight0','dof_M0','body_mass','body_inertia','dof_damping','dof_armature','eq_data'):
        x,y=getattr(old,name),getattr(new,name)
        report['model_arrays'][name]=dict(maximum_error=float(np.abs(x-y).max()),first_old=x[:6].tolist(),first_new=y[:6].tolist())
    report['meaninertia']=[float(m.stat.meaninertia) for m in (old,new)]
    report['solver_iterations']=[d.solver_niter.tolist() for d in (a,b)]
    report['nefc']=[int(d.nefc) for d in (a,b)]
    report['force_terms']={}
    for name in ('qfrc_actuator','qfrc_passive','qfrc_applied','qfrc_constraint'):
        difference=transform.T@getattr(a,name)-getattr(b,name)
        report['force_terms'][name]=dict(maximum_error=float(np.abs(difference).max()),root=difference[:6].tolist())
    convective=transformed-transform@b.qacc
    bias_error=transform.T@(a.qfrc_bias+ma@convective)-b.qfrc_bias
    report['force_terms']['covariant_bias']=dict(maximum_error=float(np.abs(bias_error).max()),root=bias_error[:6].tolist())
    for name in ('actuator_force','actuator_acc0','actuator_gainprm','actuator_biasprm','actuator_dynprm'):
        x,y=(getattr(a,name),getattr(b,name)) if name=='actuator_force' else (getattr(old,name),getattr(new,name))
        report['force_terms'][name]=dict(maximum_error=float(np.abs(x-y).max()))
    # Independently compare spatial acceleration of the pelvis origin via native
    # Jacobian derivatives, rather than the adapter's analytic angular formula.
    report['spatial_accelerations']=[]
    for model,data,acc in ((old,a,transformed),(new,b,b.qacc)):
        mujoco.mj_comVel(model,data)
        jp=np.zeros((3,model.nv));jr=jp.copy()
        mujoco.mj_jacDot(model,data,jp,jr,data.xpos[model.body('pelvis').id],model.body('pelvis').id)
        spatial=spatial_jacobian(model,data,model.body('pelvis').id)@acc+np.r_[jp,jr]@data.qvel
        report['spatial_accelerations'].append(spatial.tolist())
    for name in ('efc_R','efc_D','efc_aref','efc_b','efc_force','efc_diagApprox'):
        if not hasattr(a,name):
            report['constraints'][name]={'available_in_pinned_python_binding':False}
            continue
        x,y=getattr(a,name),getattr(b,name)
        report['constraints'][name]=dict(maximum_error=float(np.abs(x-y).max()) if x.shape==y.shape else None)
    old_acc=a.qacc.copy();new_acc=b.qacc.copy()
    a.qacc[:]=transformed;mujoco.mj_inverse(old,a)
    b.qacc[:]=new_acc;mujoco.mj_inverse(new,b)
    report['inverse_force_covariance_error']=float(np.abs(transform.T@a.qfrc_inverse-b.qfrc_inverse).max())
    report['mapped_free_acceleration_old_forward_residual']=float(np.abs(transformed-old_acc).max())
    with Path(__file__).open('rb') as stream:report['code_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
    output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
