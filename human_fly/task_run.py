"""Fixed CPU task-run identity, reset schedule and continuation admission."""
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from human_fly.task_replay import digest
from human_fly.sequence_bank import write_json
from human_fly.work_window import ZONE, accepts_new_batch, compute_deadline

ROOT = Path('artifacts/task-learning/native-sac-20261107')
QUAL = Path('artifacts/verification/native-task-runner-20261107')
PREPARED = Path('artifacts/repertoire/common-students-20261106/prepared')
SOURCES = (
    'human_fly/task_run.py', 'human_fly/task_replay.py', 'human_fly/task_sac.py',
    'human_fly/task_graph_actor.py', 'human_fly/native_task_recording.py',
    'human_fly/task_objective.py', 'human_fly/common_students.py',
    'human_fly/common_native_review.py', 'human_fly/graph_policy.py',
    'human_fly/teacher_distillation.py', 'human_fly/sequence_bank.py',
    'scripts/train_native_task.py', 'scripts/start_native_task.py',
    'scripts/qualify_native_task_runner.py', 'tests/test_task_run.py',
    'ops/native-task-run-20261107.md')
PREREQUISITES = ('native-task-recorder-20261107', 'task-graph-interface-20261107',
                 'task-sac-engineering-20261107', 'task-host-replay-20261107',
                 'native-task-learning-probe-20261107')
SETTINGS = dict(learning_decisions=100000, physical_limit=500000, warmup=512,
                batch_size=16, episode_ticks=1500, tail_ticks=75,
                actor_seed=71107101, critic_seed=71107102, behavior_seed=71107103,
                replay_seed=71107104, reset_seed=71107105, gamma=.999,
                initial_alpha=.001, target_entropy=-138., learning_rate=.0003,
                tau=.005, critic_widths=[256, 256], graph_arithmetic='dense')


def reset_case(episode):
    if type(episode) is not int or not 0 <= episode < SETTINGS['learning_decisions']:
        raise ValueError('Episode identity outside fixed campaign')
    rng = np.random.default_rng(SETTINGS['reset_seed'] + episode)
    pair = episode % 6
    pulse = None
    if pair % 2:
        angle = float(rng.uniform(-np.pi, np.pi))
        pulse = dict(body=str(rng.choice(('thoracic1', 'humerus_r', 'humerus_l'))),
                     force=[20. * np.cos(angle), 20. * np.sin(angle), 0.],
                     start=float(int(rng.integers(10, 31)) * .02), duration=.1)
    return dict(episode=episode, seed=int(rng.integers(10, 40)), index=int(rng.integers(50, 301)),
                velocity=[(0., .5, 1.)[pair // 2], 0.], pulse=pulse)


def declare(mode):
    if mode not in ('engineering', 'production'):
        raise ValueError('Unknown run mode')
    from scripts.search_balance_primitives import PINS, PAUSE_SHA
    assert digest('ops/work-paused.md') == PAUSE_SHA
    for p, h in PINS.items(): assert digest(p) == h, p
    reports = {}
    for name in PREREQUISITES + (('native-task-runner-20261107',) if mode == 'production' else ()):
        folder = Path('artifacts/verification') / name
        report = json.loads((folder / 'report.json').read_text())
        verified = json.loads((folder / 'verified.json').read_text())
        assert report['passed'] and verified['passed']
        assert digest(folder / 'report.json') == verified['report_sha256']
        for p, h in report['source_sha256'].items(): assert digest(p) == h, p
        reports[str(folder / 'report.json')] = digest(folder / 'report.json')
    folder = ROOT if mode == 'production' else QUAL / 'run'
    folder.mkdir(parents=True, exist_ok=False)
    spec = dict(version='native-task-run-v1', mode=mode, root=str(folder), settings=SETTINGS,
                replay_capacity=50000 if mode == 'production' else 128,
                source_sha256={p: digest(p) for p in SOURCES}, prerequisites=reports,
                pins=PINS, pause_sha256=PAUSE_SHA, hold_sha256=digest('ops/gpu-hold.md'),
                normalization_sha256=digest(PREPARED / 'normalization.npz'),
                group_sha256=digest('configs/fullbody-muscle-groups.json'),
                created_at=datetime.now(ZONE).isoformat(), cuda_allowed=False,
                initialization='fresh-only', endpoint_selection='fixed-complete-only')
    write_json(folder / 'spec.json', spec)
    return folder / 'spec.json'


def load_spec(path):
    path = Path(path)
    spec = json.loads(path.read_text())
    mode = spec['mode']
    if mode not in ('engineering', 'production') or spec['settings'] != SETTINGS or spec['cuda_allowed']:
        raise ValueError('Changed or unqualified task method')
    expected_root = ROOT if mode == 'production' else QUAL / 'run'
    if Path(spec['root']) != expected_root or path.resolve() != (expected_root / 'spec.json').resolve():
        raise ValueError('Run identity/output routing differs')
    if spec['replay_capacity'] != (50000 if mode == 'production' else 128):
        raise ValueError('Changed replay capacity')
    if set(spec['source_sha256']) != set(SOURCES): raise ValueError('Source set differs')
    for key in ('source_sha256', 'prerequisites', 'pins'):
        for p, h in spec[key].items():
            if digest(p) != h: raise ValueError(f'Changed {key}: {p}')
    if digest('ops/work-paused.md') != spec['pause_sha256']: raise ValueError('Pause changed')
    if digest('ops/gpu-hold.md') != spec['hold_sha256']: raise ValueError('Hold changed')
    if digest(PREPARED / 'normalization.npz') != spec['normalization_sha256']: raise ValueError('Normalization changed')
    if digest('configs/fullbody-muscle-groups.json') != spec['group_sha256']: raise ValueError('Muscle groups changed')
    return spec


def admit_previous(result, *, spec_sha, mode):
    """State integrity alone never converts a failed worker into a deadline."""
    if result['spec_sha256'] != spec_sha or result['mode'] != mode:
        raise ValueError('Checkpoint method or engineering/production identity differs')
    allowed = 'ordinary-deadline' if mode == 'production' else 'engineering-zero'
    if result['status'] != allowed or result.get('failed', False):
        raise ValueError('Only verified normal deadlines may continue this endpoint')
    n = result['learning_decisions']
    if not 0 <= n < SETTINGS['learning_decisions'] or result['updates'] != max(0, n - SETTINGS['warmup']):
        raise ValueError('Endpoint or optimizer count differs')


def previous_segment(spec_path, segment):
    spec = load_spec(spec_path)
    root = Path(spec['root']) / 'segments'
    existing = sorted(root.glob('segment-*')) if root.exists() else []
    if segment != len(existing) + 1 or segment < 1:
        raise ValueError('Require exactly the next unstarted segment; no reuse or skipping')
    if not existing: return None
    folder = existing[-1]
    if (folder / 'failure.json').exists(): raise ValueError('Previous segment failed; no resume')
    result = json.loads((folder / 'result.json').read_text())
    verified = json.loads((folder / 'verified.json').read_text())
    if not verified['passed'] or verified['result_sha256'] != digest(folder / 'result.json'):
        raise ValueError('Previous exit/result not verified')
    admit_previous(result, spec_sha=digest(spec_path), mode=spec['mode'])
    for name, sha in result['checkpoint_artifacts'].items():
        if digest(folder / name) != sha: raise ValueError(f'Changed checkpoint artifact: {name}')
    return folder


def admitted_seconds(shutdown_epoch, now_epoch):
    remaining = shutdown_epoch - now_epoch - 45
    if remaining < 180: raise ValueError('Too little admitted time for a bounded segment')
    return min(900., remaining - 60)


def service_bound(now):
    if not accepts_new_batch(now): raise ValueError('Overnight launch cutoff reached')
    return min(now.timestamp() + 1800, compute_deadline(now).timestamp())
