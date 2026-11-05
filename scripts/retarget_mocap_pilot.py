"""Four-category kinematic retargeting pilot; never reports learned performance."""
from datetime import datetime
from hashlib import sha256
import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from human_fly.mocap import read_bvh
from human_fly.retarget import MarkerIK, anatomical_targets
from human_fly.runtime import ZONE


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('artifacts/mocap/retarget-pilot-20261104'))
    parser.add_argument('--reuse', type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    source = Path('/home/mark/tmp/human-fly/sources/msgym/msgym/MS-Human-700/MS-Human-700.xml')
    model = mujoco.MjModel.from_xml_path(str(source))
    if args.reuse:
        prior_report = json.loads((args.reuse / 'report.json').read_text())
        assert prior_report['model_xml_sha256'] == digest(source)
        for path in ('human_fly/mocap.py', 'human_fly/retarget.py'):
            assert prior_report['source_sha256'][path] == digest(path)
    manifest = json.loads(Path('artifacts/mocap/source-manifest-20261104.json').read_text())
    assert manifest['complete']
    inventory = {Path(row['path']).name: row for archive in manifest['records'] for row in archive.get('bvh_files', [])}
    choices = [('normal', 'Male2_B3_Walk.bvh'), ('sport', '06_01.bvh'),
               ('dance', '05_11.bvh'), ('martial_arts', 'Male2_E1_JabLeft.bvh')]
    report = {'created_at': datetime.now(ZONE).isoformat(), 'model_xml_sha256': digest(source),
              'asset_manifest_sha256': digest('artifacts/mocap/source-manifest-20261104.json'),
              'source_sha256': {p: digest(p) for p in ('human_fly/mocap.py', 'human_fly/retarget.py', __file__)},
              'nq': model.nq, 'nu': model.nu, 'clips': [], 'complete': False,
              'scope': 'Kinematic IK references only. No muscle control, physical rollouts or learned policy.',
              'speed_training_range_proposed': [.9, 1.1]}
    try:
        for category, filename in choices:
            original = inventory[filename]
            assert digest(original['path']) == original['sha256']
            raw = read_bvh(original['path'])
            # Bounded inspection segment; skips conversion calibration/leading frames.
            begin = min(.5, raw.duration / 8)
            end = min(begin + 3., raw.duration)
            motion = raw.resample(dt=.04, start=begin, stop=end)
            names, targets, mapping = anatomical_targets(motion, model)
            ik = MarkerIK(model, names, [3. if n == 'pelvis' else 1.5 if 'toes' in n else 1. for n in names])
            initial = model.key_qpos[0].copy()
            q, _ = ik.coordinates.expand(initial[ik.coordinates.independent])
            # Native-model analytic Jacobian check before relying on optimization.
            x = q[ik.coordinates.independent].copy()
            errors, analytic = ik.residual_jacobian(x, targets[0], x)
            selected = np.linspace(0, len(x) - 1, 8, dtype=int)
            delta = np.eye(len(x)) * 1e-6
            numerical = np.column_stack([(ik.residual_jacobian(x + delta[i], targets[0], x)[0] -
                                          ik.residual_jacobian(x - delta[i], targets[0], x)[0]) / 2e-6 for i in selected])
            # Dependent limit/floor penalties can be nondifferentiable exactly at
            # a bound. The marker and smooth-prior block must match independently.
            checked_rows = 3 * len(names) + len(x)
            np.testing.assert_allclose(analytic[:checked_rows, selected], numerical[:checked_rows], atol=2e-6, rtol=2e-5)
            poses, achieved, diagnostics, floor_minima, joint_violation = [], [], [], [], []
            reused_path = args.reuse / category / 'reference.npz' if args.reuse else None
            reused = None
            if reused_path and reused_path.exists():
                with np.load(reused_path) as archive:
                    np.testing.assert_array_equal(archive['target_markers'], targets)
                    np.testing.assert_array_equal(archive['source_time'], begin + np.arange(len(targets)) * motion.dt)
                    reused = archive['qpos'].copy()
            for frame, target in enumerate(targets):
                if reused is None:
                    q, fit = ik.solve(target, q, max_evaluations=60 if frame == 0 else 25)
                else:
                    q = reused[frame]
                    error = np.linalg.norm(ik.positions(q) - target, axis=1)
                    fit = {'reused_completed_kinematics': True, 'solver_success': None,
                           'marker_rms_m': float(np.sqrt(np.mean(error ** 2))), 'marker_max_m': float(error.max())}
                poses.append(q.copy()); achieved.append(ik.positions(q)); diagnostics.append(fit)
                gaps = []
                for geom in ik.foot_geoms:
                    r = ik.data.geom_xmat[geom].reshape(3, 3)
                    gaps.append(float(ik.data.geom_xpos[geom, 2] - abs(r[2, 2]) * model.geom_size[geom, 1] - model.geom_size[geom, 0]))
                floor_minima.append(min(gaps) if gaps else None)
                joint_violation.append(max([max(0., low-q[a], q[a]-high) for a, low, high in ik.coordinates.limited] or [0.]))
            poses = np.asarray(poses)
            velocity = np.gradient(poses, motion.dt, axis=0)
            output = root / category; output.mkdir()
            np.savez_compressed(output / 'reference.npz', qpos=poses, qvel=velocity,
                                time=np.arange(len(poses)) * motion.dt,
                                source_time=begin + np.arange(len(poses)) * motion.dt,
                                target_markers=targets, model_markers=np.asarray(achieved),
                                marker_names=np.asarray(names), floor_minimum=np.asarray(floor_minima))
            maximum = max(d['marker_max_m'] for d in diagnostics)
            rms = float(np.sqrt(np.mean(np.square(np.asarray(achieved) - targets))))
            item = {'category': category, 'source': original, 'source_duration': raw.duration,
                    'source_interval': [begin, end], 'frame_dt': motion.dt, 'frames': len(poses),
                    'mapping': mapping, 'diagnostics': diagnostics, 'coordinate_rms_m': rms,
                    'maximum_marker_error_m': maximum, 'minimum_floor_gap_m': min(floor_minima),
                    'maximum_joint_limit_violation': max(joint_violation),
                    'native_jacobian_checked': True, 'reference': str(output / 'reference.npz'),
                    'reference_sha256': digest(output / 'reference.npz'),
                    'reused_reference': str(reused_path) if reused is not None else None,
                    'reused_reference_sha256': digest(reused_path) if reused is not None else None,
                    'kinematic_screen_passed': bool(rms < .06 and maximum < .15 and min(floor_minima) > -.01 and max(joint_violation) < .001),
                    'physically_qualified': False}
            (output / 'report.json').write_text(json.dumps(item, indent=2) + '\n')
            report['clips'].append({k: v for k, v in item.items() if k != 'diagnostics'})
            (root / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({k: item[k] for k in ('category', 'frames', 'coordinate_rms_m', 'maximum_marker_error_m', 'minimum_floor_gap_m', 'maximum_joint_limit_violation', 'kinematic_screen_passed')}), flush=True)
        report['complete'] = True
        report['elapsed_seconds'] = time.monotonic() - started
    except BaseException as exc:
        report['error'] = repr(exc)
        (root / 'failure.json').write_text(json.dumps({'error': repr(exc)}) + '\n')
        raise
    finally:
        (root / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
