"""Replay only the recorded failing 20 ms command, without loading any actor."""
import json
from pathlib import Path
import mujoco
import numpy as np
from human_fly.mocap_learning import MODEL
from human_fly.stage0 import sha256


def main():
    source=Path('artifacts/repertoire/public-mocap-v1-20261104/training/invalid-state.npz')
    output=source.parent.parent/'failure-audit/substeps';output.mkdir(exist_ok=False)
    model=mujoco.MjModel.from_xml_path(str(MODEL));data=mujoco.MjData(model);probe=mujoco.MjData(model)
    spec=mujoco.mjtState.mjSTATE_INTEGRATION;size=mujoco.mj_stateSize(model,spec)
    with np.load(source) as a:
        before=a['before'].copy();after=a['after'].copy()
    mujoco.mj_setState(model,probe,after,spec);actual_control=probe.ctrl.copy()
    mujoco.mj_setState(model,data,before,spec);data.ctrl[:]=actual_control
    pelvis=model.body('pelvis').id;rows=[];states=[]
    def record():
        state=np.empty(size);mujoco.mj_getState(model,data,state,spec);states.append(state)
        mujoco.mj_setState(model,probe,state,spec);mujoco.mj_kinematics(model,probe);mujoco.mj_comPos(model,probe)
        jp=np.zeros((3,model.nv));jr=jp.copy();mujoco.mj_jacBody(model,probe,jp,jr,pelvis)
        s=np.linalg.svd(jr[:,3:6],compute_uv=False)
        rows.append({'time':float(data.time),'root_angles_degrees':np.rad2deg(data.qpos[3:6]).tolist(),
                     'root_coordinate_velocity':data.qvel[3:6].tolist(),'maximum_generalized_speed':float(np.abs(data.qvel).max()),
                     'root_jacobian_condition':float(s[0]/s[-1]),'world_angular_speed_rad_s':float(np.linalg.norm(jr@data.qvel)),
                     'warning_counts':data.warning.number.tolist()})
    record()
    for _ in range(10):mujoco.mj_step(model,data);record()
    mujoco.mj_setState(model,probe,after,spec)
    differences={key:float(np.max(np.abs(getattr(data,key)-getattr(probe,key)))) for key in ('qpos','qvel','act')}
    np.savez_compressed(output/'states.npz',integration_state=np.asarray(states),ctrl=actual_control)
    report={'complete':True,'source_sha256':sha256(source),'rows':rows,'final_recorded_state_max_errors':differences,
            'native_steps':10,'actor_calls':0,'scope':'Saved-command replay of one failing control interval only; not policy evaluation or learning.'}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
