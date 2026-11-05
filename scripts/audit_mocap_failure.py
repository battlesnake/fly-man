"""Inspect saved failed native states without stepping or loading the actor."""
import json
from pathlib import Path
import mujoco
import numpy as np
from human_fly.mocap_learning import MODEL
from human_fly.stage0 import sha256


def main():
    root=Path('artifacts/repertoire/public-mocap-v1-20261104/training')
    output=root.parent/'failure-audit'; output.mkdir(exist_ok=False)
    source=root/'invalid-state.npz'
    model=mujoco.MjModel.from_xml_path(str(MODEL)); data=mujoco.MjData(model)
    rows={}
    with np.load(source) as a:
        warnings=a['warnings'].tolist()
        for key in ('before','after'):
            mujoco.mj_resetData(model,data)
            mujoco.mj_setState(model,data,a[key],mujoco.mjtState.mjSTATE_INTEGRATION)
            maximum=int(np.argmax(np.abs(data.qvel)))
            joint=int(model.dof_jntid[maximum])
            row={'time':float(data.time),'state_finite':bool(np.isfinite(a[key]).all()),
                 'qpos_finite':bool(np.isfinite(data.qpos).all()),'qvel_finite':bool(np.isfinite(data.qvel).all()),
                 'maximum_absolute_generalized_velocity':float(np.max(np.abs(data.qvel))),
                 'maximum_velocity_joint':model.joint(joint).name,
                 'activation_range':[float(data.act.min()),float(data.act.max())],
                 'root_position_coordinates':data.qpos[:3].tolist(),'root_velocity_coordinates':data.qvel[:3].tolist()}
            if row['state_finite']:
                # Reconstruct geometry only: no forward acceleration solve or step.
                mujoco.mj_kinematics(model,data)
                pelvis=model.body('pelvis').id
                row.update(pelvis_height_m=float(data.xpos[pelvis,2]),
                           pelvis_rotation_matrix=data.xmat[pelvis].reshape(3,3).tolist(),
                           skull_height_m=float(data.xpos[model.body('head_neck').id,2]))
            rows[key]=row
    result={'complete':True,'source_sha256':sha256(source),'model_sha256':sha256(MODEL),
            'training_failure':json.loads((root/'failure.json').read_text()),'warning_deltas':warnings,
            'states':rows,'scope':'Saved-state geometry audit only. No physics steps, actor loading, evaluation or resume.'}
    (output/'report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
