"""Bounded fitting-only native transition engineering; no learning or inference."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import time
from unittest.mock import patch

import numpy as np
import torch

from human_fly.common_native_review import Mechanics, raw_input
from human_fly.mocap_learning import InvalidPhysics
from human_fly.native_task_recording import TaskRecorder, METHOD_SOURCES
from human_fly.sequence_bank import digest, write_json, group_mapping, foot_loads
from human_fly.task_objective import command, reward
from human_fly.teacher_distillation import TeacherWorld, state
from scripts.search_balance_primitives import PINS, PAUSE_SHA

ROOT = Path('artifacts/verification/native-task-recorder-20261107')
SOURCES = list(METHOD_SOURCES)+['scripts/qualify_native_task_recorder.py',
    'tests/test_task_objective.py', 'ops/native-task-recorder-20261107.md']
MAX_DECISIONS = 265


def equal(left, right):
    if isinstance(left, dict):
        assert set(left) == set(right)
        for key in left: equal(left[key], right[key])
    else:
        np.testing.assert_array_equal(left, right)


def must_refuse(function, exception, text):
    try:
        function()
    except exception as exc:
        assert text in str(exc), repr(exc)
    else:
        raise AssertionError('Required refusal did not occur')


class BoundedWorld(TeacherWorld):
    def __init__(self, deadline, hold_sha):
        super().__init__()
        self.deadline, self.hold_sha, self.attempts = deadline, hold_sha, 0

    def teacher_action(self):
        raise AssertionError('Task-only boundary cannot query teacher')

    def step(self, action):
        assert self.attempts < MAX_DECISIONS and time.monotonic() < self.deadline, 'Engineering budget exhausted'
        assert digest('ops/work-paused.md') == PAUSE_SHA, 'Pause changed'
        assert digest('ops/gpu-hold.md') == self.hold_sha, 'Hold marker changed'
        self.attempts += 1
        return super().step(action)


def main():
    started = time.monotonic()
    ROOT.mkdir(parents=True, exist_ok=False)
    result = dict(passed=False, physical_decisions=0, integration_attempts=0,
                  teacher_queries=0, optimizer_updates=0, admitted_replay_rows=0, stages=[])
    world = None
    def interrupted(signum, frame):
        raise RuntimeError(f'Qualification signalled {signum}; no automatic resume')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        torch.set_num_threads(1)
        assert digest('ops/work-paused.md') == PAUSE_SHA
        for path, sha in PINS.items(): assert digest(path) == sha, path
        result['source_sha256'] = {p:digest(p) for p in SOURCES}
        result['pins'] = PINS
        episode = Path('artifacts/teaching/common-sequences-20261106/episodes/00000')
        metadata = json.loads((episode/'metrics.json').read_text())
        assert metadata['completed'] and metadata['admitted'] and metadata['invalid'] is None
        assert digest(episode/'sequence.npz') == metadata['sequence_sha256']
        with np.load(episode/'sequence.npz', allow_pickle=False) as a:
            actions = a['executed_group'][:8].copy()
        result['prerecorded_command_source_sha256'] = metadata['sequence_sha256']
        groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        _, mapping = group_mapping(groups)
        world = BoundedWorld(started+150, digest('ops/gpu-hold.md'))
        result['body_shape'] = [world.model.nq,world.model.nv,world.model.nu]
        mechanics = Mechanics(world)
        with ExitStack() as stack:
            stack.enter_context(patch.object(world.teacher, 'predict', side_effect=AssertionError('Teacher inference forbidden')))
            stack.enter_context(patch('human_fly.teacher_distillation.reference_fields', side_effect=AssertionError('Reference query forbidden')))
            for seed, index, velocity in ((26,271,(1.,0.)), (27,283,(.7,.1))):
                prefix = ROOT/f'case-{seed}-{index}'
                pulse = dict(body='thoracic1', force=[0.,15.,0.], start=.04, duration=.06)
                world.reset(seed, index=index, disturbance=pulse)
                world.command = command(velocity)
                direct = []
                for tick, action in enumerate(actions):
                    before = raw_input(world)
                    mb = mechanics.sample(world)
                    old_command = world.command.copy()
                    _, applied = world.step(action[mapping])
                    measured = mechanics.sample(world)
                    r, terms = reward(measured, applied['control'], old_command[12:14], False)
                    if tick == 3: world.command = command((.4,-.1))
                    direct.append(dict(observation=before,next_observation=raw_input(world),qpos=world.data.qpos.copy(),
                        command=old_command,next_command=world.command.copy(),reward=r,reward_terms=terms,
                        mechanics_before=mb,mechanics_after=measured,force=applied['force'],controls=applied['control'],
                        foot_load=foot_loads(world)))
                final = state(world.model, world.data)
                assert world.first_failure is None
                np.savez_compressed(ROOT/f'direct-{seed}.npz', final=final,
                    qpos=np.stack([r['qpos'] for r in direct]), next_observation=np.stack([r['next_observation'] for r in direct]))
                world.reset(seed, index=index, disturbance=pulse)
                recorder = TaskRecorder(world, groups, prefix, velocity=velocity, horizon_ticks=8)
                for tick, action in enumerate(actions):
                    row = recorder.step(action, next_velocity=(.4,-.1) if tick == 3 else None)
                    for key in direct[tick]: equal(row[key], direct[tick][key])
                    assert row['terminated'] is False and row['truncated'] == (tick == 7)
                    assert row['bootstrap'] is True
                    assert abs(row['time']-row['foot_load_time']-.002) < 1e-12
                    assert abs(row['time']-row['force_time']-.02) < 1e-9
                    if tick == 3: recorder.save_snapshot(prefix/'midpoint')
                equal(final, state(world.model, world.data))
                recorder.finish()
                must_refuse(lambda: recorder.step(actions[0]), RuntimeError, 'Episode ended')
                resumed = TaskRecorder(world, groups, ROOT/f'restored-{seed}', horizon_ticks=8)
                resumed.restore_snapshot(prefix/'midpoint')
                for tick in range(4,8): equal(resumed.step(actions[tick]), recorder.rows[tick])
                equal(final, state(world.model, world.data))
                resumed.finish()
                refusal = TaskRecorder(world, groups, ROOT/f'refusal-{seed}', horizon_ticks=8)
                must_refuse(lambda: refusal.restore_snapshot(prefix/'final'), ValueError, 'terminated task snapshot')
                changed = json.loads((prefix/'midpoint.json').read_text())
                changed['method_sha256'] = {}
                (prefix/'changed.npz').hardlink_to(prefix/'midpoint.npz')
                write_json(prefix/'changed.json', changed)
                must_refuse(lambda: refusal.restore_snapshot(prefix/'changed'), ValueError, 'method changed')
                result['stages'].append(dict(seed=seed,source_index=index,exact_direct_and_disk_restore=True,decisions=20))
                write_json(ROOT/'progress.json', result)

            world.reset(28, index=293)
            recorder = TaskRecorder(world, groups, ROOT/'physical-terminal', horizon_ticks=150)
            zero = np.zeros(138)
            while not recorder.ended:
                recorder.step(zero)
            last = recorder.rows[-1]
            assert last['bootstrap'] == (not last['terminated'])
            recorder.finish()
            must_refuse(lambda: recorder.step(zero), RuntimeError, 'Episode ended')
            result['physical_terminal_exercised'] = last['terminated']
            result['physical_terminal_seconds'] = world.first_failure
            result['full_fall_tail_decisions'] = 0
            if last['terminated']:
                tail = {key:[] for key in ('qpos','time','model_markers','com','com_velocity','angular_momentum','foot_load')}
                for tick in range(76):
                    sample = mechanics.sample(world)
                    tail['qpos'].append(world.data.qpos.copy())
                    tail['time'].append(float(world.data.time-world.rollout_start))
                    tail['model_markers'].append(world.view.xpos[world.marker_ids].copy())
                    for key in ('com','com_velocity','angular_momentum'): tail[key].append(sample[key])
                    tail['foot_load'].append(foot_loads(world))
                    if tick < 75: world.step(zero[mapping])
                np.savez_compressed(ROOT/'full-fall-tail.npz', **{k:np.asarray(v) for k,v in tail.items()})
                result['full_fall_tail_decisions'] = 75

            world.reset(26,index=271)
            fault = TaskRecorder(world, groups, ROOT/'expected-injected-fault', horizon_ticks=8)
            before = state(world.model,world.data)
            count = world.decisions
            exc = InvalidPhysics(before,before,np.zeros_like(world.data.warning.number))
            with patch.object(world,'step',side_effect=exc):
                must_refuse(lambda:fault.step(zero),InvalidPhysics,'')
            assert world.decisions == count and not fault.rows
            equal(before,state(world.model,world.data))
            must_refuse(lambda:fault.step(zero),RuntimeError,'Episode ended')
            fault.finish()
            assert json.loads((fault.folder/'result.json').read_text())['completed'] is False
            result['expected_fault_injection'] = dict(refused=True,physical_decisions=0,reusable_rows=0)
            assert world.teacher_calls == 0
        for path,sha in result['source_sha256'].items(): assert digest(path) == sha,path
        for path,sha in PINS.items(): assert digest(path) == sha,path
        result['passed'] = bool(result['physical_terminal_exercised'])
        result['interpretation'] = 'Recorder engineering only. No learning, task acquisition, actor admission or validated reward utility.'
        result['artifacts_sha256'] = {str(p.relative_to(ROOT)):digest(p) for p in ROOT.rglob('*')
            if p.is_file() and p.name not in ('report.json','progress.json')}
    except BaseException as exc:
        result['error'] = repr(exc)
        write_json(ROOT/'failure.json',dict(error=repr(exc),automatic_resume=False))
        raise
    finally:
        if world is not None:
            result.update(physical_decisions=world.decisions,integration_attempts=world.attempts,teacher_queries=world.teacher_calls)
            world.close()
        result['elapsed_seconds'] = time.monotonic()-started
        write_json(ROOT/'report.json',result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','artifacts_sha256')}),flush=True)


if __name__ == '__main__': main()
