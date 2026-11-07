"""Fresh recurrent experiment identity; never routes old shallow checkpoints."""
from datetime import datetime
import json
from pathlib import Path

from human_fly.connectome import PROCESSED
from human_fly.mobility_run import service_bound, admitted_seconds
from human_fly.recurrent_ppo import SETTINGS as PPO
from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest
from human_fly.task_run import PREPARED
from human_fly.work_window import ZONE

ROOT = Path('artifacts/repertoire/full-recurrent-mobility-20261107')
QUAL = Path('artifacts/verification/full-recurrent-mobility-20261107')
SETTINGS = dict(learning_decisions=131072, physical_limit=655360, episode_ticks=1500,
                tail_ticks=75, actor_seed=71107501, behavior_seed=71107502,
                shuffle_seed=71107503, ppo=PPO)
GRAPH_SHA = '4dc29a5d431a5fac466487cbe4988eba835602dedb9f955dce8b916e4f4adb83'
SOURCES = ('human_fly/recurrent_connectome.py', 'human_fly/recurrent_ppo.py',
    'human_fly/recurrent_mobility_run.py', 'scripts/train_recurrent_mobility.py',
    'scripts/start_recurrent_mobility.py', 'human_fly/mobility_curriculum.py',
    'human_fly/mobility_recording.py', 'human_fly/native_task_recording.py',
    'human_fly/task_objective.py', 'human_fly/common_native_review.py',
    'human_fly/common_students.py', 'human_fly/graph_policy.py',
    'human_fly/teacher_distillation.py', 'human_fly/free_teacher.py',
    'human_fly/sequence_bank.py', 'human_fly/task_replay.py', 'human_fly/task_run.py',
    'human_fly/mobility_run.py', 'human_fly/work_window.py')


def declare(mode, *, engineering_name=None):
    if mode not in ('production', 'engineering'):
        raise ValueError('Unknown recurrent run mode')
    from scripts.search_balance_primitives import PINS, PAUSE_SHA
    if digest('ops/work-paused.md') != PAUSE_SHA: raise ValueError('Pause changed')
    folder = ROOT if mode == 'production' else QUAL/'runner'/str(engineering_name)
    if mode == 'engineering' and engineering_name not in ('continuous', 'split', 'zero'):
        raise ValueError('Unknown discarded runner fixture')
    prerequisites = {}
    if mode == 'production':
        for stage in ('full', 'native', 'runner'):
            report = QUAL/stage/'report.json'
            verified = json.loads((QUAL/stage/'verified.json').read_text())
            data = json.loads(report.read_text())
            if not data['passed'] or not verified['passed'] or verified['report_sha256'] != digest(report):
                raise ValueError(f'Unverified recurrent prerequisite: {stage}')
            for p, h in data['source_sha256'].items():
                if digest(p) != h: raise ValueError(f'Changed qualified source: {p}')
            prerequisites[str(report)] = digest(report)
    pins = dict(PINS)
    for p, h in pins.items():
        if digest(p) != h: raise ValueError(f'Changed retained pin: {p}')
    if digest(PROCESSED/'incoming_l2.npz') != GRAPH_SHA: raise ValueError('Changed full graph')
    settings = dict(SETTINGS)
    if mode == 'engineering':
        settings = dict(settings, learning_decisions=16, physical_limit=257,
                        actor_seed=71107591, behavior_seed=71107592,
                        shuffle_seed=71107593, ppo=dict(PPO, rollout=8, window=4, burnin=2, epochs=2))
    spec = dict(version='full-recurrent-mobility-run-v1', mode=mode, root=str(folder),
                settings=settings, source_sha256={p: digest(p) for p in SOURCES},
                prerequisites=prerequisites, pins=pins, graph_sha256=GRAPH_SHA,
                normalization_sha256=digest(PREPARED/'normalization.npz'),
                group_sha256=digest('configs/fullbody-muscle-groups.json'),
                pause_sha256=PAUSE_SHA, hold_sha256=digest('ops/gpu-hold.md'),
                created_at=datetime.now(ZONE).isoformat(), cuda_allowed=False,
                initialization='fresh-only', endpoint_selection='fixed-complete-only')
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder/'spec.json', spec)
    return folder/'spec.json'


def load_spec(path):
    path = Path(path); s = json.loads(path.read_text())
    if s['version'] != 'full-recurrent-mobility-run-v1' or s['mode'] not in ('production', 'engineering'):
        raise ValueError('Wrong recurrent run identity')
    if path.resolve() != (Path(s['root'])/'spec.json').resolve(): raise ValueError('Wrong output route')
    if s['mode'] == 'production':
        if Path(s['root']) != ROOT or s['settings'] != SETTINGS: raise ValueError('Changed fixed production method')
    else:
        expected = dict(SETTINGS, learning_decisions=16, physical_limit=257, actor_seed=71107591,
                        behavior_seed=71107592, shuffle_seed=71107593,
                        ppo=dict(PPO, rollout=8, window=4, burnin=2, epochs=2))
        if s['settings'] != expected or Path(s['root']).parent != QUAL/'runner':
            raise ValueError('Changed engineering fixture')
    if s['cuda_allowed'] or s['initialization'] != 'fresh-only' or s['endpoint_selection'] != 'fixed-complete-only':
        raise ValueError('Unqualified GPU/initializer/selection path')
    if set(s['source_sha256']) != set(SOURCES): raise ValueError('Changed source set')
    for key in ('source_sha256', 'prerequisites', 'pins'):
        for p, h in s[key].items():
            if digest(p) != h: raise ValueError(f'Changed {key}: {p}')
    for p, key in [('ops/work-paused.md','pause_sha256'), ('ops/gpu-hold.md','hold_sha256'),
                   (PREPARED/'normalization.npz','normalization_sha256'),
                   ('configs/fullbody-muscle-groups.json','group_sha256')]:
        if digest(p) != s[key]: raise ValueError(f'Changed admission input: {p}')
    return s


def previous_segment(spec_path, segment):
    spec = load_spec(spec_path)
    folders = sorted((Path(spec['root'])/'segments').glob('segment-*'))
    if type(segment) is not int or segment != len(folders)+1:
        raise ValueError('Require exactly the next unstarted segment')
    if not folders: return None
    folder = folders[-1]
    result = json.loads((folder/'result.json').read_text())
    verified = json.loads((folder/'verified.json').read_text())
    if (folder/'failure.json').exists() or result['failed'] or result['status'] != 'ordinary-deadline':
        raise ValueError('Only a normal incomplete endpoint may continue')
    if not verified['passed'] or verified['result_sha256'] != digest(folder/'result.json'):
        raise ValueError('Actual previous exit/result not verified')
    if result['spec_sha256'] != digest(spec_path): raise ValueError('Changed segment identity')
    for p, h in result['checkpoint_artifacts'].items():
        if digest(folder/p) != h: raise ValueError(f'Changed checkpoint: {p}')
    return folder
