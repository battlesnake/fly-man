"""Task-command adapter and complete-endpoint guard; old native recorder unchanged."""
import copy
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from human_fly.common_native_review import ReviewWorld, record_case
from human_fly.connectome import PROCESSED
from human_fly.sequence_bank import write_json
from human_fly.task_graph_actor import TaskGraphActor
from human_fly.task_objective import command
from human_fly.task_replay import digest
from human_fly.task_run import ROOT, PREPARED, SETTINGS, load_spec

QUAL = Path('artifacts/verification/task-evaluation-interface-20261107')
OLD_QUAL = Path('artifacts/verification/common-native-review-20261106')
SOURCES = ('human_fly/task_evaluation.py', 'scripts/review_native_task.py',
           'scripts/qualify_task_evaluation.py', 'tests/test_task_evaluation.py',
           'ops/task-evaluation-interface-20261107.md')


def case_matrix():
    qualified = json.loads((OLD_QUAL / 'report.json').read_text())
    if not qualified['passed'] or digest(OLD_QUAL / 'cases.json') != qualified['cases_sha256']:
        raise ValueError('Original case matrix unqualified or changed')
    old = json.loads((OLD_QUAL / 'cases.json').read_text())
    if len(old['cases']) != 500 or old['horizon_seconds'] != 30.:
        raise ValueError('Require unchanged500 opened30s physical cases')
    rows = []
    for group, velocity in (('walk', [1., 0.]), ('stop', [0., 0.]), ('slow', [.5, 0.])):
        for item in old['cases']:
            if group != 'walk' and item['condition'] != 'calm': continue
            case = copy.deepcopy(item)
            case.update(id=group + '-' + item['id'], original_case_id=item['id'],
                        task_group=group, task_velocity=velocity.copy())
            rows.append(case)
    return dict(version='native-task-evaluation-v1', horizon_seconds=30., task_rate_field=0.,
                original_cases_sha256=qualified['cases_sha256'], cases=rows,
                interpretation='500 physical walk cases plus200 calm stop/slow command cases; ten source families.')


def require_complete(result, verified, *, spec_sha, result_sha):
    if (result.get('status') != 'complete' or result.get('failed') or result.get('mode') != 'production'
            or result.get('spec_sha256') != spec_sha or not verified.get('passed')
            or verified.get('result_sha256') != result_sha):
        raise ValueError('Only the verified complete production endpoint is reviewable')
    if result['learning_decisions'] != SETTINGS['learning_decisions'] or result['updates'] != SETTINGS['learning_decisions'] - SETTINGS['warmup']:
        raise ValueError('Fixed task-learning endpoint not reached')


class TaskMeanActor:
    def __init__(self, actor):
        self.actor = actor.eval().requires_grad_(False)

    def step(self, raw, hidden=None):
        if hidden is not None: raise ValueError('Task graph is stateless')
        if raw.ndim != 2 or raw.shape[-1] != 2304:
            raise ValueError('Expected current physical and task-command fields')
        suffix = raw[:, 2289:]
        if not torch.all(suffix[:, 0] == 1) or not torch.all(suffix[:, 1:12] == 0) or not torch.all(suffix[:, 14] == 0):
            raise ValueError('Task intent/rate differs; no privileged reference clock')
        return self.actor.deterministic(raw), None


class TaskReviewWorld(ReviewWorld):
    def set_case(self, case):
        super().set_case(case)
        self.command = command(case['task_velocity'])


def load_complete_actor(training):
    spec_path = ROOT / 'spec.json'
    spec = load_spec(spec_path)
    training = Path(training)
    if training.parent.resolve() != (ROOT / 'segments').resolve():
        raise ValueError('Task endpoint belongs to another run')
    result = json.loads((training / 'result.json').read_text())
    verified = json.loads((training / 'verified.json').read_text())
    if (training / 'failure.json').exists(): raise ValueError('Failed segment is excluded')
    require_complete(result, verified, spec_sha=digest(spec_path), result_sha=digest(training / 'result.json'))
    for name, sha in result['checkpoint_artifacts'].items():
        if digest(training / name) != sha: raise ValueError(f'Changed endpoint artifact: {name}')
    saved = torch.load(training / 'learner.pt', map_location='cpu', weights_only=True)
    if saved['mode'] != 'production' or saved['spec_sha256'] != digest(spec_path):
        raise ValueError('Engineering/foreign checkpoint cannot be evaluated as endpoint')
    if saved['learner']['updates'] != result['updates']: raise ValueError('Checkpoint update count differs')
    groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
    with np.load(PREPARED / 'normalization.npz') as a:
        mean, variance = a['mean'].copy(), a['variance'].copy()
    graph = PROCESSED / 'incoming_l2.npz'
    prior = json.loads(Path('artifacts/verification/common-students-cuda-20261106/report.json').read_text())
    if digest(graph) != prior['graph_sha256']: raise ValueError('Graph wiring differs')
    actor = TaskGraphActor(groups, mean, variance, matrix=sparse.load_npz(graph),
                          seed=SETTINGS['actor_seed'], graph_arithmetic=SETTINGS['graph_arithmetic'])
    actor.load_checked(dict(config=saved['learner']['config']['actor'], state_dict=saved['learner']['actor']))
    return TaskMeanActor(actor), result, spec


def command_metrics(times, com, velocity, outcome_time, goal):
    goal = command(goal)[12:14].astype(np.float64)
    valid = times <= outcome_time + 1e-8
    t, c, v = times[valid], com[valid], velocity[valid]
    if len(t) == 0 or not (np.isfinite(t).all() and np.isfinite(c).all() and np.isfinite(v).all()):
        raise ValueError('No finite recorded outcome frames')
    target = np.r_[goal, 0.]
    errors = np.linalg.norm(v - target, axis=1)
    mean_error = float(np.trapezoid(errors, t) / t[-1]) if t[-1] > 0 else float(errors[0])
    displacement = c[-1] - c[0]
    return dict(commanded_com_velocity_error_m_s=mean_error, com_displacement_m=displacement.tolist(),
                commanded_displacement_m=(goal * t[-1]).tolist(),
                horizontal_displacement_error_m=float(np.linalg.norm(displacement[:2] - goal * t[-1])))


def record_task_case(world, actor, case, folder):
    base = record_case(world, actor, case, folder)
    with np.load(Path(folder) / 'traces.npz', allow_pickle=False) as data:
        task = command_metrics(data['time'], data['com'], data['com_velocity'], base['outcome']['time'], case['task_velocity'])
    result = dict(base, task_metrics=task, task_command=command(case['task_velocity']).tolist(),
                  original_recorder_mean_1m_s_error=base['mean_com_velocity_error_m_s'],
                  mean_com_velocity_error_m_s=task['commanded_com_velocity_error_m_s'],
                  base_metrics_sha256=digest(Path(folder) / 'metrics.json'))
    # Preserve the unchanged recorder's report; consumers explicitly use this corrected command metric.
    write_json(Path(folder) / 'task-metrics.json', result)
    return result


def completed_task_case(folder, case, identity):
    folder = Path(folder)
    if json.loads((folder / 'identity.json').read_text()) != identity:
        raise ValueError('Saved case identity differs; never recollect')
    row = json.loads((folder / 'task-metrics.json').read_text())
    if not row['completed'] or row['case'] != case or row['engineering'] or row['teacher_calls']:
        raise ValueError('Incomplete or changed task case')
    if digest(folder / 'metrics.json') != row['base_metrics_sha256']: raise ValueError('Base metrics changed')
    for name, sha in row['files'].items():
        if digest(folder / name) != sha: raise ValueError('Saved trace changed')
    if digest(folder / 'task-metrics.json') != json.loads((folder / 'receipt.json').read_text())['metrics_sha256']:
        raise ValueError('Task metrics changed')
    return row
