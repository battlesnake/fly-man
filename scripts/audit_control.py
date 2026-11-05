"""Audit real push responses and the two pinned rigs without training or rendering."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from human_fly.runtime import ROOT, ZONE

MODELS = Path('/home/mark/tmp/human-fly/sources/msgym/msgym/MS-Human-700')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rig(path):
    model = mujoco.MjModel.from_xml_path(str(path))
    return {
        'path': str(path), 'xml_sha256': digest(path),
        'nq': model.nq, 'nv': model.nv, 'muscles': model.nu,
        'equality_constraints': model.neq, 'mass_kg': float(model.body_mass.sum()),
        'joints': [model.joint(i).name for i in range(model.njnt)],
        'actuators': [model.actuator(i).name for i in range(model.nu)],
    }


def compare(calm_path, pushed_path):
    with np.load(calm_path) as calm, np.load(pushed_path) as pushed:
        forces = pushed['external_force'][:, 1]
        active = np.flatnonzero(np.linalg.norm(forces, axis=1) > 0)
        start = int(active[0])
        # All states before the first forced integration, and its input action,
        # must match exactly. Otherwise this is not a causal paired comparison.
        for key in ('qpos', 'qvel', 'act', 'policy_action'):
            np.testing.assert_array_equal(calm[key][:start+1], pushed[key][:start+1])
        count = min(len(calm['policy_action']), len(pushed['policy_action']))
        np.testing.assert_array_equal(calm['reference_target'][:count], pushed['reference_target'][:count])
        time = pushed['state_time']
        dt = float(np.median(np.diff(time)))
        samples = []
        for delay in (.02, .1, .5, 1.):
            index = start + round(delay/dt)
            if index >= count:
                continue
            samples.append({
                'seconds_after_push_start': float(time[index]-time[start]),
                'pelvis_position_difference_metres': (pushed['pelvis'][index]-calm['pelvis'][index]).tolist(),
                'pelvis_displacement_difference_norm_metres': float(np.linalg.norm(pushed['pelvis'][index]-calm['pelvis'][index])),
                'generalized_root_slide_velocity_difference_norm_mps': float(np.linalg.norm(pushed['qvel'][index,:3]-calm['qvel'][index,:3])),
                'policy_action_difference_mean_absolute': float(np.abs(pushed['policy_action'][index]-calm['policy_action'][index]).mean()),
                'muscle_control_difference_mean_absolute': float(np.abs(pushed['applied_action'][index]-calm['applied_action'][index]).mean()),
            })
        return {
            'calm_trace': str(calm_path), 'calm_sha256': digest(calm_path),
            'pushed_trace': str(pushed_path), 'pushed_sha256': digest(pushed_path),
            'pre_push_prefix_bit_identical': True, 'reference_targets_bit_identical': True,
            'push_start_seconds': float(time[start]),
            'peak_force_newtons': float(np.linalg.norm(forces, axis=1).max()),
            'impulse_newton_seconds_world_xyz': (forces.sum(axis=0)*dt).tolist(),
            'samples': samples,
            'interpretation': 'State and action changes demonstrate physical forcing and feedback, not successful correction or recovery.',
        }


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    legs = rig(MODELS / 'MS-Human-700-Locomotion.xml')
    full = rig(MODELS / 'MS-Human-700.xml')
    full['additional_joint_names'] = [x for x in full['joints'] if x not in legs['joints']]
    full['additional_actuator_names'] = [x for x in full['actuators'] if x not in legs['actuators']]
    results = []
    for pushed in sorted((ROOT/'artifacts/balance/baseline').glob('*/seed-*/traces.npz')):
        if pushed.parent.parent.name in ('calm', 'wind'):
            continue
        calm = pushed.parents[2] / 'calm' / pushed.parent.name / 'traces.npz'
        results.append(compare(calm, pushed))
    report = {'created_at': datetime.now(ZONE).isoformat(),
              'source_pins': json.loads((ROOT/'configs/assets.json').read_text())['msgym'],
              'rigs': {'legs': legs, 'full': full}, 'push_comparisons': results,
              'scope': 'Read-only CPU audit of pinned models and existing development traces; no new learned controller.'}
    (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'output': str(output), 'legs_nq': legs['nq'], 'full_nq': full['nq'],
                      'additional_joints': len(full['additional_joint_names']),
                      'full_muscles': full['muscles'], 'paired_pushes': len(results)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/verification/control-audit-20261029')
    main(parser.parse_args().output)
