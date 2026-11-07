"""Mobility endpoint routing and executed-command capture; training is unchanged."""
import copy
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from human_fly.common_native_review import ReviewWorld, record_case
from human_fly.connectome import PROCESSED
from human_fly.mobility_metrics import assess_velocity_trace
from human_fly.mobility_review_plan import HORIZON, program_velocity
from human_fly.mobility_run import ROOT, SETTINGS, PREPARED, load_spec
from human_fly.sequence_bank import write_json
from human_fly.task_evaluation import TaskMeanActor
from human_fly.task_graph_actor import TaskGraphActor
from human_fly.task_objective import command
from human_fly.task_replay import digest

PLAN = Path('artifacts/verification/mobility-review-plan-20261107')
QUAL = Path('artifacts/verification/mobility-evaluation-interface-20261107')
SOURCES = ('human_fly/mobility_evaluation.py', 'tests/test_mobility_evaluation.py',
           'scripts/qualify_mobility_evaluation.py', 'ops/mobility-evaluation-interface-20261107.md')


def require_complete(result, verified, *, spec_sha, result_sha):
    if (result.get('status') != 'complete' or result.get('failed') is not False
            or result.get('mode') != 'production' or result.get('spec_sha256') != spec_sha
            or verified.get('passed') is not True or verified.get('result_sha256') != result_sha
            or result.get('learning_decisions') != SETTINGS['learning_decisions']
            or result.get('updates') != SETTINGS['learning_decisions']-SETTINGS['warmup']):
        raise ValueError('Require the verified complete131072-row mobility endpoint')


def load_complete_actor(training):
    spec_path = ROOT/'spec.json'
    spec = load_spec(spec_path)
    training = Path(training)
    if training.parent.resolve() != (ROOT/'segments').resolve() or (training/'failure.json').exists():
        raise ValueError('Foreign or failed endpoint')
    result = json.loads((training/'result.json').read_text())
    verified = json.loads((training/'verified.json').read_text())
    require_complete(result, verified, spec_sha=digest(spec_path), result_sha=digest(training/'result.json'))
    for name, sha in result['checkpoint_artifacts'].items():
        if digest(training/name) != sha: raise ValueError(f'Changed checkpoint artifact: {name}')
    saved = torch.load(training/'learner.pt', map_location='cpu', weights_only=True)
    if (saved['mode'] != 'production' or saved['spec_sha256'] != digest(spec_path)
            or saved['learner']['updates'] != result['updates']):
        raise ValueError('Foreign, engineering or incomplete learner')
    groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
    with np.load(PREPARED/'normalization.npz') as norm:
        mean, variance = norm['mean'].copy(), norm['variance'].copy()
    graph = PROCESSED/'incoming_l2.npz'
    prior = json.loads(Path('artifacts/verification/common-students-cuda-20261106/report.json').read_text())
    if digest(graph) != prior['graph_sha256']: raise ValueError('Graph wiring differs')
    actor = TaskGraphActor(groups, mean, variance, matrix=sparse.load_npz(graph),
                          seed=SETTINGS['actor_seed'], graph_arithmetic=SETTINGS['graph_arithmetic'])
    actor.load_checked(dict(config=saved['learner']['config']['actor'], state_dict=saved['learner']['actor']))
    return TaskMeanActor(actor), result, spec


class MobilityReviewWorld(ReviewWorld):
    def set_case(self, case):
        super().set_case(case)
        self.mobility_program = copy.deepcopy(case['command_program'])
        self.mobility_tick = 0
        self.executed_velocity, self.executed_time = [], []
        self.command = command(program_velocity(self.mobility_program, 0))

    def step(self, action):
        expected = command(program_velocity(self.mobility_program, min(self.mobility_tick, HORIZON)))
        np.testing.assert_array_equal(self.command, expected)
        current = self.command[12:14].copy()
        # Only a successfully integrated interval receives a post-step sample.
        result = super().step(action)
        self.executed_velocity.append(current)
        self.executed_time.append(float(self.data.time-self.rollout_start))
        self.mobility_tick += 1
        self.command = command(program_velocity(self.mobility_program, min(self.mobility_tick, HORIZON)))
        return result


def aligned_metrics(base, traces, executed_velocity, executed_time):
    """Initial native t0 frame is separate from executed interval commands."""
    times = np.asarray(traces['time'], dtype=np.float64)
    velocity = np.asarray(executed_velocity, dtype=np.float32).reshape(-1, 2)
    recorded = np.asarray(executed_time, dtype=np.float64)
    n = base['successful_decisions']
    if (len(times) != n+1 or velocity.shape != (n, 2) or recorded.shape != (n,)
            or times[0] != 0. or not np.isfinite(velocity).all()):
        raise ValueError('Executed commands and post-step trace lengths differ')
    np.testing.assert_allclose(times[1:], recorded, rtol=0, atol=1e-8)
    invalid = base['invalid'] is not None
    program = base['case']['command_program']
    expected = np.asarray([program_velocity(program, min(i, HORIZON)) for i in range(n)], dtype=np.float32).reshape(-1, 2)
    np.testing.assert_array_equal(velocity, expected)
    transitions = [dict(end_time=s['end_tick']*.02, hold_end_time=s['hold_end_tick']*.02,
                        destination_velocity=s['destination_velocity']) for s in program['segments']]
    if n == 0:
        if not invalid: raise ValueError('Empty trajectory without recorded invalidity')
        # Keep a first-step fault in the denominator; no invented velocity sample.
        acquisition = dict(horizon_survivor=False, acquisition_success=False,
            velocity_success=False, numerical_invalid=True, failure_free_seconds=0.,
            fall_time=base['first_failure_time'], terminal_velocity_error=None,
            terminal_threshold=.10 if base['case']['mobility_family']=='stop' else .15,
            transitions=[dict(t, settled=False, settling_seconds=None, hold_observed_through=0.) for t in transitions],
            interpretation='First-step invalid; no integrated interval or velocity evidence.')
        mean_error = None
    else:
        acquisition = assess_velocity_trace(times[1:], traces['com_velocity'][1:], velocity,
            fall_time=base['first_failure_time'], numerical_invalid=invalid, transitions=transitions)
        before_outcome = times[1:] <= base['outcome']['time']+1e-8
        errors = np.linalg.norm(traces['com_velocity'][1:, :2]-velocity, axis=1)
        mean_error = float(errors[before_outcome].mean()) if before_outcome.any() else None
    until = times <= base['outcome']['time']+1e-8
    displacement = traces['com'][until][-1]-traces['com'][0]
    requested_displacement = velocity[times[1:] <= base['outcome']['time']+1e-8].sum(axis=0)*.02
    return dict(acquisition=acquisition, mean_executed_interval_velocity_error_m_s=mean_error,
                com_displacement_m=displacement.tolist(), requested_displacement_m=requested_displacement.tolist(),
                horizontal_displacement_error_m=float(np.linalg.norm(displacement[:2]-requested_displacement)),
                interval_convention='Command at interval start, measured COM velocity at interval end; t0 excluded.')


def record_mobility_case(world, actor, case, folder, *, horizon_ticks=HORIZON, engineering=False):
    base = record_case(world, actor, case, folder, horizon_ticks=horizon_ticks, engineering=engineering)
    folder = Path(folder)
    velocity = np.asarray(world.executed_velocity, dtype=np.float32).reshape(-1, 2)
    times = np.asarray(world.executed_time, dtype=np.float64)
    with np.load(folder/'traces.npz', allow_pickle=False) as traces:
        metrics = aligned_metrics(base, traces, velocity, times)
    np.savez_compressed(folder/'commands.npz', executed_velocity=velocity, post_step_time=times)
    result = dict(base, mobility_metrics=metrics,
        original_recorder_mean_1m_s_error=base['mean_com_velocity_error_m_s'],
        mean_com_velocity_error_m_s=metrics['mean_executed_interval_velocity_error_m_s'],
        base_metrics_sha256=digest(folder/'metrics.json'),
        files=dict(base['files'], **{'commands.npz': digest(folder/'commands.npz')}))
    write_json(folder/'mobility-metrics.json', result)
    return result


def completed_mobility_case(folder, case, identity):
    folder = Path(folder)
    if json.loads((folder/'identity.json').read_text()) != identity: raise ValueError('Saved case identity differs')
    row = json.loads((folder/'mobility-metrics.json').read_text())
    if not row['completed'] or row['case'] != case or row['engineering'] or row['teacher_calls']:
        raise ValueError('Incomplete, engineering or changed mobility case')
    if digest(folder/'metrics.json') != row['base_metrics_sha256']: raise ValueError('Base metrics changed')
    for name, sha in row['files'].items():
        if digest(folder/name) != sha: raise ValueError('Saved trace/command changed')
    if digest(folder/'mobility-metrics.json') != json.loads((folder/'receipt.json').read_text())['metrics_sha256']:
        raise ValueError('Mobility metrics changed')
    return row
