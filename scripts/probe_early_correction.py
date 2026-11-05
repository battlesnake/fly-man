"""Predeclared matched early/late teacher corrections on retained-fly states."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from human_fly.correction import TimedTeacherCorrection
from human_fly.imitation import Student
from human_fly.ppo import command_anchor_targets
from human_fly.runtime import ZONE
from human_fly.stage0 import load_components, record_episode, sha256, source_manifest
from scripts.collect_impulse_teacher import tail_dwell


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=1400)
    args = p.parse_args()
    started = time.monotonic()
    source = Path('artifacts/verification/balance-actor-20261102/native')
    checkpoint = source/'initializer.pt'
    parity = json.loads((source/'report.json').read_text())
    retained = json.loads(Path('configs/retained-controller.json').read_text())
    assert sha256(checkpoint) == parity['checkpoint_sha256']
    assert sha256(Path(retained['checkpoint'])) == retained['checkpoint_sha256'] == parity['parent_sha256']
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    student = Student(checkpoint, backend='compiled')
    env, norm, teacher, config = load_components('teacher', False, 20, 'full')
    # The tiny learned changes had a large physical effect. Before attributing
    # that to learning, verify the new recording path against two cached trials.
    try:
        from scripts.verify_cached_baseline import verify
        verify(env, norm, student, config)
    except BaseException:
        norm.close()
        raise
    scenarios = []
    for label, location, direction in [('right', 'right_upper_arm', [0, 1, 0]), ('back', 'upper_back', [1, 0, 0])]:
        for kind, force, duration in [('jab', 100., .1), ('sustained', 20., .5)]:
            scenarios.append({'name': f'{label}-{kind}-10Ns', 'config': {'push': {
                'location': location, 'force_world_newtons': (np.asarray(direction)*force).tolist(),
                'start_seconds': 1.4, 'duration_seconds': duration}}})
    branches = {'baseline': None, 'early': 1.44, 'late': 1.60}
    manifest = {**source_manifest('full'), 'created_at': datetime.now(ZONE).isoformat(),
        'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
        'retained_parent_sha256': parity['parent_sha256'], 'config': config, 'seeds': list(range(640, 644)),
        'branches': branches, 'max_steps': 800, 'actor_balance_feature_version': student.balance_feature_version,
        'qualification': 'Full 16 s, no fall/invalid transition, final 2 s continuously stable in legacy and aligned measurements; useful corrections additionally require an unqualified matched fly baseline.',
        'scope': 'Training-only timed teacher corrections; neither learned fly recovery nor an evaluation result.'}
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (root/'scenarios.json').write_text(json.dumps(scenarios, indent=2)+'\n')
    snapshot = root/'source_snapshot'; snapshot.mkdir()
    for path in [*Path('human_fly').glob('*.py'), Path(__file__), Path('scripts/verify_cached_baseline.py'), Path('ops/early-correction-probe-20261102.md')]:
        shutil.copy2(path, snapshot/path.name)
    for branch in branches:
        for scenario in scenarios:
            folder = root/branch/scenario['name']; folder.mkdir(parents=True)
            (folder/'manifest.json').write_text(json.dumps({**manifest, 'branch': branch,
                'disturbances': scenario['config']}, indent=2)+'\n')
    qualified = root/'qualified'; qualified.mkdir()
    records, entries = [], []
    try:
        for scenario in scenarios:
            for seed in manifest['seeds']:
                pair = {}
                for branch, schedule in branches.items():
                    if time.monotonic()-started > args.seconds:
                        raise TimeoutError('Early-correction collection time budget reached')
                    folder = root/branch/scenario['name']/f'seed-{seed}'
                    controller = TimedTeacherCorrection(env.unwrapped, student, teacher, schedule)
                    metrics = record_episode(env, norm, controller, 'student', seed, folder, 800, 0, False,
                        cycle_frame=1, disturbance_config=scenario['config'], continue_after_failure=True, aligned_balance=True)
                    rows = json.loads((folder/'telemetry.json').read_text())
                    dwells = {key: tail_dwell(rows, key) for key in ('balance', 'aligned_balance')}
                    good = (metrics['physical_fall'] is None and metrics['invalid_transition'] is None
                        and metrics['simulation_seconds'] >= 16.-1e-8 and min(dwells.values()) >= 2.-1e-8)
                    targets = np.asarray(controller.targets, dtype=np.float32)
                    command_anchor_targets(torch.from_numpy(targets), student.policy.config['muscle_groups'])
                    np.savez_compressed(folder/'teacher-queries.npz', expert_action=targets,
                        teacher_selected=np.asarray(controller.teacher_selected), query_times=controller.query_times)
                    detail = {'scheduled_takeover_seconds': schedule, 'takeover_time': controller.takeover_time,
                        'takeover_step': controller.takeover_step, 'physical_qualification': bool(good),
                        'applied_impulse_world_newton_seconds': metrics['disturbances']['applied_impulse_world_newton_seconds'],
                        'final_stable_dwell_seconds': dwells, 'query_sha256': sha256(folder/'teacher-queries.npz'),
                        'useful_correction': False, 'scope': manifest['scope']}
                    if branch != 'baseline':
                        baseline = root/'baseline'/scenario['name']/f'seed-{seed}'
                        with np.load(baseline/'traces.npz') as a, np.load(folder/'traces.npz') as b:
                            count = controller.takeover_step
                            if count is None:
                                count = min(len(a['policy_action']), len(b['policy_action']))
                            assert count <= len(a['policy_action'])
                            for key in ('qpos', 'qvel', 'act'):
                                np.testing.assert_array_equal(a[key][:count+1], b[key][:count+1])
                            for key in ('policy_action', 'policy_observation', 'external_wrench'):
                                np.testing.assert_array_equal(a[key][:count], b[key][:count])
                            detail['common_prefix_steps_bit_identical'] = count
                            detail['useful_correction'] = bool(good and controller.takeover_step is not None
                                and not pair['baseline']['physical_qualification'])
                            if detail['useful_correction']:
                                destination = qualified/f'seed-{seed}-{scenario["name"]}-{branch}'; destination.mkdir()
                                n = metrics['steps']
                                times = np.asarray(controller.query_times[:n])
                                window = (times >= 1.3-1e-9) & (times <= controller.takeover_time+2.+1e-9)
                                np.savez_compressed(destination/'traces.npz', policy_observation=b['policy_observation'],
                                    expert_action=targets[:n], teacher_selected=np.asarray(controller.teacher_selected[:n]),
                                    correction_window=window)
                                metadata = {'mode': 'teacher_query', 'label_controller': 'teacher', 'kinematic_play': False,
                                    'seed': seed, 'steps': n, 'source_episode': str(folder),
                                    'source_trace_sha256': sha256(folder/'traces.npz'),
                                    'baseline_trace_sha256': sha256(baseline/'traces.npz'),
                                    'actor_balance_feature_version': student.balance_feature_version, 'correction': detail}
                                (destination/'metrics.json').write_text(json.dumps(metadata, indent=2)+'\n')
                                entries.append({'path': str(destination), 'seed': seed, 'scenario': scenario['name'],
                                    'branch': branch, 'rows': n, 'correction_window_rows': int(window.sum()),
                                    'sha256': sha256(destination/'traces.npz')})
                    pair[branch] = detail
                    metrics['correction'] = detail
                    (folder/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
                    record = {'scenario': scenario['name'], 'seed': seed, 'branch': branch,
                        'seconds': metrics['simulation_seconds'], 'fall': metrics['physical_fall'],
                        'invalid': metrics['invalid_transition'], **detail}
                    records.append(record)
                    (root/'results.json').write_text(json.dumps(records, indent=2)+'\n')
                    (qualified/'manifest.json').write_text(json.dumps({'episodes': entries,
                        'total_rows': sum(e['rows'] for e in entries), 'selection': manifest['qualification']}, indent=2)+'\n')
                    print(json.dumps(record), flush=True)
        summary = {'elapsed_seconds': time.monotonic()-started, 'trials': len(records),
            'qualified_corrections': len(entries), 'qualified_starts': sorted({e['seed'] for e in entries}),
            'qualified_rows': sum(e['rows'] for e in entries),
            'by_scenario_branch': {f'{s["name"]}/{b}': sum(r['physical_qualification'] for r in records
                if r['scenario'] == s['name'] and r['branch'] == b) for s in scenarios for b in branches},
            'enough_for_separate_learning_hypothesis': len(entries) >= 4 and len({e['seed'] for e in entries}) >= 2,
            'scope': manifest['scope']}
        (root/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
        print(json.dumps(summary), flush=True)
    finally:
        norm.close()


if __name__ == '__main__':
    main()
