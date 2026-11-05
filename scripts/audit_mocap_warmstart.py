"""Saved-command control: clear the old root's solver warmstart too."""
import json
from pathlib import Path

import mujoco
import numpy as np

from human_fly.free_root import spatial_jacobian
from human_fly.mocap_learning import MODEL
from human_fly.stage0 import sha256


def main():
    source = Path('artifacts/repertoire/public-mocap-v1-20261104/training/invalid-state.npz')
    output = source.parent.parent/'failure-audit/zero-warmstart'
    output.mkdir(exist_ok=False)
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data, probe = mujoco.MjData(model), mujoco.MjData(model)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    with np.load(source) as a:
        before, after = a['before'].copy(), a['after'].copy()
    mujoco.mj_setState(model, probe, after, spec)
    control = probe.ctrl.copy()
    mujoco.mj_setState(model, data, before, spec)
    data.qacc_warmstart[:] = 0
    data.ctrl[:] = control
    root = model.body('pelvis').id
    rows, states = [], []
    for i in range(11):
        state = np.empty(mujoco.mj_stateSize(model, spec))
        mujoco.mj_getState(model, data, state, spec)
        states.append(state)
        mujoco.mj_setState(model, probe, state, spec)
        mujoco.mj_fwdPosition(model, probe)
        mujoco.mj_fwdVelocity(model, probe)
        jac = spatial_jacobian(model, probe, root)
        rows.append(dict(time=float(data.time), maximum_generalized_speed=float(np.abs(data.qvel).max()),
                         world_angular_speed_rad_s=float(np.linalg.norm((jac@data.qvel)[3:])),
                         root_list_degrees=float(np.rad2deg(data.qpos[4])),
                         root_jacobian_condition=float(np.linalg.cond(jac[3:, 3:6])),
                         warnings=data.warning.number.tolist()))
        if i < 10:
            mujoco.mj_step(model, data)
    np.savez_compressed(output/'states.npz', integration_state=np.asarray(states), ctrl=control)
    report = dict(completed=True, source_sha256=sha256(source), rows=rows, native_steps=10, actor_calls=0,
                  scope='Old scalar-root saved-command replay, solver warmstart cleared; no policy evaluation.')
    (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
