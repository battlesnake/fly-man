"""Validate inverse-force diagnosis against native forward dynamics, no stepping."""
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from human_fly.free_mocap import MotionEnv
from human_fly.stage0 import sha256


def main():
    root = Path('artifacts/verification/free-mocap-reset-audit-20261104')
    report = json.loads((root/'report.json').read_text())
    assert report['completed']
    output = root/'inverse-calibration.json'
    assert not output.exists()
    started = time.monotonic()
    env = MotionEnv()
    rows = []
    for case in report['cases']:
        env.reset(case['clip'], 1., case['phase'])
        model, data = env.model, env.data
        mujoco.mj_forward(model, data)
        applied = data.qfrc_actuator.copy()
        mujoco.mj_inverse(model, data)
        error = data.qfrc_inverse-applied
        folder = root/f"{case['clip']}-{case['phase_fraction']:.3f}"
        with np.load(folder/'fit.npz') as a:
            q, v, acceleration = a['qpos'].copy(), a['qvel'].copy(), a['qacc'].copy()
        offsets = []
        for delta in (-.005, -.002, 0., .002):
            mujoco.mj_resetData(model, data)
            data.qpos[:] = q
            data.qpos[2] += delta
            data.qvel[:] = v
            data.qacc[:] = acceleration
            mujoco.mj_inverse(model, data)
            offsets.append(dict(constant_vertical_offset_m=delta, contacts=int(data.ncon),
                                required_root_force_N=float(np.linalg.norm(data.qfrc_inverse[:3])),
                                required_root_torque_Nm=float(np.linalg.norm(data.qfrc_inverse[3:6]))))
        rows.append(dict(clip=case['clip'], phase=case['phase'],
                         forward_inverse_max_force_error=float(np.abs(error).max()),
                         forward_inverse_root_force_error_N=float(np.linalg.norm(error[:3])),
                         forward_inverse_root_torque_error_Nm=float(np.linalg.norm(error[3:6])), offsets=offsets))
    result = dict(completed=True, audit_sha256=sha256(root/'report.json'), rows=rows,
                  maximum_forward_inverse_force_error=max(r['forward_inverse_max_force_error'] for r in rows),
                  physical_steps=0, elapsed_seconds=time.monotonic()-started,
                  scope='Forward/inverse force consistency and frozen-state height sensitivity only; no reference editing, projection or simulation.')
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))


if __name__ == '__main__':
    main()
