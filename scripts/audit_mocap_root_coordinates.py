"""Saved-state root Jacobian conditioning; no dynamics or actor evaluation."""
import json
from pathlib import Path
import mujoco
import numpy as np
from human_fly.mocap_learning import MODEL
from human_fly.stage0 import sha256


def main():
    source=Path('artifacts/repertoire/public-mocap-v1-20261104/training/invalid-state.npz')
    output=source.parent.parent/'failure-audit/root-coordinate-report.json'
    assert not output.exists()
    model=mujoco.MjModel.from_xml_path(str(MODEL));data=mujoco.MjData(model)
    pelvis=model.body('pelvis').id
    root_joints=np.flatnonzero(model.jnt_bodyid==pelvis)
    angular=[int(j) for j in root_joints if int(model.jnt_type[j])==int(mujoco.mjtJoint.mjJNT_HINGE)]
    assert len(angular)==3
    dofs=model.jnt_dofadr[angular];addresses=model.jnt_qposadr[angular]
    results={}
    with np.load(source) as archive:
        for label in ('before','after'):
            mujoco.mj_resetData(model,data);mujoco.mj_setState(model,data,archive[label],mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
            jp=np.zeros((3,model.nv));jr=jp.copy();mujoco.mj_jacBody(model,data,jp,jr,pelvis)
            mapping=jr[:,dofs];s=np.linalg.svd(mapping,compute_uv=False)
            results[label]={'time':float(data.time),'joint_names':[model.joint(j).name for j in angular],
                            'root_angles_degrees':np.rad2deg(data.qpos[addresses]).tolist(),
                            'coordinate_velocities_rad_s':data.qvel[dofs].tolist(),
                            'jacobian_singular_values':s.tolist(),'jacobian_condition_number':float(s[0]/s[-1]),
                            'world_angular_velocity_rad_s':(jr@data.qvel).tolist(),
                            'world_linear_velocity_m_s':(jp@data.qvel).tolist()}
    report={'complete':True,'source_sha256':sha256(source),'states':results,
            'scope':'Kinematic conversion of saved velocities only. No actor loading, optimizer or physical steps.'}
    output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
