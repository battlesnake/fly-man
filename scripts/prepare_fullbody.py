"""CPU-only full-body teacher reproduction, preserving the leg-only benchmark."""
import json
import xml.etree.ElementTree as ET
import numpy as np
import torch

from human_fly.runtime import ROOT
from human_fly.stage0 import SOURCE, load_components, record_episode, source_manifest


def main():
    # Run after the pinned full-body archive has been fetched. No GPU or RL here.
    torch.set_num_threads(2)
    root = ROOT / 'artifacts/fullbody/teacher-smoke-20261029'
    root.mkdir(parents=True, exist_ok=False)
    manifest = source_manifest('full')
    env, norm, teacher, config = load_components('teacher', False, variant='full')
    base = env.unwrapped
    manifest.update(config=config, scope='Full-body human teacher; not a fly controller or recovery-trained policy',
                    torch_threads=2, teacher_num_timesteps=int(teacher.num_timesteps))
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    try:
        metrics = record_episode(env, norm, teacher, 'teacher', 100, root/'seed-100',
                                 200, 0, False)
        with np.load(root/'seed-100/traces.npz') as trace:
            leg_names = set()
            for side in ('r', 'l'):
                xml = SOURCE / f'msgym/MS-Human-700/Muscle/Muscle_Leg_{side}.xml'
                leg_names.update(node.attrib['name'] for node in ET.parse(xml).findall('./actuator/*'))
            upper = [i for i in range(base.model.nu) if base.model.actuator(i).name not in leg_names]
            if len(leg_names) != 100 or len(upper) != 600:
                raise AssertionError('Unexpected leg/upper-body actuator mapping')
            controls = trace['applied_action'][:, upper]
            actuation = {'actuator_count': len(upper), 'mean_applied_control': float(controls.mean()),
                         'max_applied_control': float(controls.max()),
                         'mean_activation': float(trace['act'][:, upper].mean()),
                         'channels_with_control_variation_above_1e-4': int((np.ptp(controls, axis=0)>1e-4).sum()),
                         'scope': 'Upper-body muscle drive during calm teacher walking, not a balance-recovery proof.'}
            joints = {}
            for name in ('L5_S1_FE', 'L5_S1_LB', 'L5_S1_AR', 'T12_L1_FE',
                         'shoulder_elv_r', 'shoulder_elv_l', 'shoulder_rot_r',
                         'shoulder_rot_l', 'elbow_flexion_r', 'elbow_flexion_l'):
                address = base.model.joint(name).qposadr[0]
                values = trace['qpos'][:, address]
                joints[name] = {'range_degrees': float(np.rad2deg(np.ptp(values))),
                                'max_abs_velocity_rad_s': float(np.abs(trace['qvel'][:, base.model.joint(name).dofadr[0]]).max())}
            summary = {'metrics': metrics, 'joint_motion': joints,
                       'upper_body_actuation': actuation,
                       'gravity_mps2': base.model.opt.gravity.tolist(),
                       'kinematic_play': bool(base.kinematic_play),
                       'qpos_coordinates': base.model.nq, 'actuators': base.model.nu,
                       'observation_dim': env.observation_space.shape[0],
                       'scope': 'Physical articulated-body teacher smoke test; does not establish push recovery or fly control.'}
        if summary['kinematic_play'] or base.model.nu != 700:
            raise AssertionError('Expected physical 700-muscle teacher')
        (root/'result.json').write_text(json.dumps(summary, indent=2)+'\n')
        print(json.dumps(summary), flush=True)
    finally:
        norm.close()


if __name__ == '__main__':
    main()
