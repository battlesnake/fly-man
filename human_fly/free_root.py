"""Experimental quaternion-root variant; retained scalar-root assets stay intact."""
from pathlib import Path
import mujoco
import numpy as np

ROOT_NAMES=('pelvis_tz','pelvis_ty','pelvis_tx','pelvis_tilt','pelvis_list','pelvis_rotation')


def build(source):
    spec=mujoco.MjSpec.from_file(str(Path(source)))
    pelvis=spec.body('pelvis')
    assert tuple(j.name for j in pelvis.joints)==ROOT_NAMES
    # Pinned neutral keys have zero scalar-root displacement/rotation. Refuse
    # arbitrary keys rather than silently interpreting them as quaternions.
    keys=[(key.name,np.asarray(key.qpos).copy()) for key in spec.keys]
    assert all(q.shape==(85,) and np.all(q[:6]==0) for _,q in keys)
    initial_quat=np.asarray(pelvis.quat).copy();initial_quat/=np.linalg.norm(initial_quat)
    initial_pos=np.asarray(pelvis.pos).copy()
    for key in list(spec.keys): spec.delete(key)
    for joint in list(pelvis.joints): spec.delete(joint)
    pelvis.add_joint(name='pelvis_free',type=mujoco.mjtJoint.mjJNT_FREE,limited=False,
                     damping=0.,armature=0.,stiffness=0.,frictionloss=0.)
    for name,q in keys:spec.add_key(name=name,qpos=np.r_[initial_pos,initial_quat,q[6:]])
    model=spec.compile()
    assert (model.nq,model.nv,model.nu)==(86,85,700)
    assert np.all(model.dof_damping[:6]==0) and np.all(model.dof_armature[:6]==0)
    return spec,model


def geometry(model,data):
    mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)


def spatial_jacobian(model,data,body):
    p=np.zeros((3,model.nv));r=p.copy();mujoco.mj_jacBody(model,data,p,r,body)
    return np.r_[p,r]


def transfer(old_model,old_data,new_model,new_data):
    """Preserve Cartesian poses/velocities and activation, not solver warm starts."""
    if (old_model.nq,new_model.nq,old_model.nv,new_model.nv)!=(85,86,85,85):
        raise ValueError('Unexpected coordinate layouts')
    geometry(old_model,old_data)
    old_root=old_model.body('pelvis').id;new_root=new_model.body('pelvis').id
    mujoco.mj_resetData(new_model,new_data)
    new_data.qpos[:3]=old_data.xpos[old_root]
    new_data.qpos[3:7]=old_data.xquat[old_root]
    new_data.qpos[7:]=old_data.qpos[6:]
    geometry(new_model,new_data)
    spatial_velocity=spatial_jacobian(old_model,old_data,old_root)@old_data.qvel
    new_data.qvel[:6]=np.linalg.solve(spatial_jacobian(new_model,new_data,new_root)[:,:6],spatial_velocity)
    new_data.qvel[6:]=old_data.qvel[6:]
    new_data.time=old_data.time
    for name in ('act','ctrl','eq_active','userdata','mocap_pos','mocap_quat','xfrc_applied'):
        assert getattr(new_data,name).shape==getattr(old_data,name).shape
        getattr(new_data,name)[:]=getattr(old_data,name)
    if np.any(old_data.qfrc_applied): raise ValueError('Applied generalized forces need explicit dual transformation')
    # A fresh acceleration guess avoids pretending Euler-coordinate acceleration
    # is a free-joint velocity derivative. This is recorded in qualification.
    new_data.qacc_warmstart[:]=0
    mujoco.mj_fwdPosition(new_model,new_data);mujoco.mj_fwdVelocity(new_model,new_data)
