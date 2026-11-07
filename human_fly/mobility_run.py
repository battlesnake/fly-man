"""Independent, sealed mobility experiment; old task-run identities stay intact."""
from datetime import datetime
import json
from pathlib import Path

from human_fly.mobility_curriculum import TOTAL_ROWS, reset_case
from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest
from human_fly.task_run import SETTINGS as BASE_SETTINGS, SOURCES as BASE_SOURCES, PREPARED, PREREQUISITES
from human_fly.task_run import admitted_seconds
from human_fly.work_window import ZONE

ROOT = Path('artifacts/repertoire/mobility-20261107')
QUAL = Path('artifacts/verification/mobility-curriculum-20261107-repair1')
SETTINGS = dict(BASE_SETTINGS, learning_decisions=TOTAL_ROWS, physical_limit=5*TOTAL_ROWS,
                actor_seed=71107201, critic_seed=71107202, behavior_seed=71107203,
                replay_seed=71107204, reset_seed=71107205)
SOURCES = tuple(BASE_SOURCES) + (
    'human_fly/mobility_curriculum.py', 'human_fly/mobility_recording.py',
    'human_fly/mobility_run.py', 'scripts/train_mobility.py',
    'scripts/start_mobility.py', 'scripts/qualify_mobility.py',
    'tests/test_mobility_curriculum.py', 'tests/test_mobility_run.py',
    'ops/mobility-repertoire-20261107.md')


def declare(mode):
    if mode not in ('engineering', 'production'):
        raise ValueError('Unknown mobility run mode')
    from scripts.search_balance_primitives import PINS, PAUSE_SHA
    if digest('ops/work-paused.md') != PAUSE_SHA:
        raise ValueError('Pause marker changed')
    for path, sha in PINS.items():
        if digest(path) != sha: raise ValueError(f'Changed motor pin: {path}')
    reports = {}
    prerequisites = [Path('artifacts/verification') / name for name in
                     PREREQUISITES + ('native-task-runner-20261107',)]
    if mode == 'production': prerequisites.append(QUAL)
    for folder in prerequisites:
        report = json.loads((folder/'report.json').read_text())
        verified = json.loads((folder/'verified.json').read_text())
        if not report['passed'] or not verified['passed'] or digest(folder/'report.json') != verified['report_sha256']:
            raise ValueError(f'Unverified prerequisite: {folder}')
        for p, h in report['source_sha256'].items():
            if digest(p) != h: raise ValueError(f'Changed prerequisite source: {p}')
        reports[str(folder/'report.json')] = digest(folder/'report.json')
    folder = ROOT if mode == 'production' else QUAL/'run'
    folder.mkdir(parents=True, exist_ok=False)
    spec = dict(version='mobility-run-v1', mode=mode, root=str(folder), settings=SETTINGS,
                replay_capacity=50000 if mode == 'production' else 128,
                source_sha256={p: digest(p) for p in SOURCES}, prerequisites=reports,
                pins=PINS, pause_sha256=PAUSE_SHA, hold_sha256=digest('ops/gpu-hold.md'),
                normalization_sha256=digest(PREPARED/'normalization.npz'),
                group_sha256=digest('configs/fullbody-muscle-groups.json'),
                created_at=datetime.now(ZONE).isoformat(), cuda_allowed=False,
                initialization='fresh-only', endpoint_selection='fixed-complete-only')
    write_json(folder/'spec.json', spec)
    return folder/'spec.json'


def load_spec(path):
    path = Path(path)
    spec = json.loads(path.read_text())
    if spec['version'] != 'mobility-run-v1' or spec['mode'] not in ('engineering', 'production'):
        raise ValueError('Wrong mobility experiment identity')
    root = ROOT if spec['mode'] == 'production' else QUAL/'run'
    if Path(spec['root']) != root or path.resolve() != (root/'spec.json').resolve():
        raise ValueError('Wrong mobility output route')
    if (spec['settings'] != SETTINGS or spec['cuda_allowed'] or
            spec['replay_capacity'] != (50000 if spec['mode'] == 'production' else 128) or
            spec['initialization'] != 'fresh-only' or spec['endpoint_selection'] != 'fixed-complete-only'):
        raise ValueError('Changed mobility method')
    if set(spec['source_sha256']) != set(SOURCES):
        raise ValueError('Changed mobility source set')
    for key in ('source_sha256', 'prerequisites', 'pins'):
        for p, h in spec[key].items():
            if digest(p) != h: raise ValueError(f'Changed {key}: {p}')
    for p, key in [('ops/work-paused.md', 'pause_sha256'), ('ops/gpu-hold.md', 'hold_sha256'),
                   (PREPARED/'normalization.npz', 'normalization_sha256'),
                   ('configs/fullbody-muscle-groups.json', 'group_sha256')]:
        if digest(p) != spec[key]: raise ValueError(f'Changed admission input: {p}')
    return spec


def admit_previous(result, *, spec_sha, mode):
    if result['mode'] != mode or result['spec_sha256'] != spec_sha:
        raise ValueError('Previous state belongs to a different experiment')
    allowed = 'ordinary-deadline' if mode == 'production' else 'engineering-zero'
    if result['status'] != allowed or result.get('failed', False):
        raise ValueError('Only a verified normal deadline may continue')
    n = result['learning_decisions']
    if not 0 <= n < TOTAL_ROWS or result['updates'] != max(0, n-SETTINGS['warmup']):
        raise ValueError('Wrong fixed endpoint/update counts')


def previous_segment(spec_path, segment):
    spec = load_spec(spec_path)
    root = Path(spec['root'])/'segments'
    existing = sorted(root.glob('segment-*')) if root.exists() else []
    if type(segment) is not int or segment != len(existing)+1:
        raise ValueError('Require exactly the next unstarted segment')
    if not existing: return None
    folder = existing[-1]
    if (folder/'failure.json').exists(): raise ValueError('Failed actor cannot resume')
    result = json.loads((folder/'result.json').read_text())
    verified = json.loads((folder/'verified.json').read_text())
    if not verified['passed'] or verified['result_sha256'] != digest(folder/'result.json'):
        raise ValueError('Previous exit/result not verified')
    admit_previous(result, spec_sha=digest(spec_path), mode=spec['mode'])
    for p, h in result['checkpoint_artifacts'].items():
        if digest(folder/p) != h: raise ValueError(f'Changed checkpoint artifact: {p}')
    return folder


def service_bound(now):
    """Explicitly authorized daytime CPU work; retain overnight wind-down."""
    local = now.astimezone(ZONE)
    minute = local.hour*60 + local.minute
    if 8*60+15 <= minute < 8*60+30:
        raise ValueError('Overnight shutdown/report interval')
    deadline = local.timestamp()+1800
    if 30 <= minute < 8*60+15:
        deadline = min(deadline, local.replace(hour=8, minute=25, second=0, microsecond=0).timestamp())
    return deadline
