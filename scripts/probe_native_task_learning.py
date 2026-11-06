"""Fresh, bounded CPU native/replay/SAC integration; all state engineering only."""
from contextlib import ExitStack
import copy
import gc
import json
import os
from pathlib import Path
import signal
import time
from unittest.mock import patch

import numpy as np
from scipy import sparse
import torch

from human_fly.common_native_review import raw_input
from human_fly.common_students import tensor_differences
from human_fly.connectome import PROCESSED
from human_fly.native_task_recording import TaskRecorder, METHOD_SOURCES
from human_fly.sequence_bank import digest, write_json, foot_loads
from human_fly.task_graph_actor import TaskGraphActor
from human_fly.task_replay import TaskReplay, BYTES_PER_ROW
from human_fly.task_sac import TaskSAC
from human_fly.teacher_distillation import TeacherWorld, state
from scripts.search_balance_primitives import PINS, PAUSE_SHA

ROOT = Path('artifacts/verification/native-task-learning-probe-20261107')
PREPARED = Path('artifacts/repertoire/common-students-20261106/prepared')
SOURCES = list(METHOD_SOURCES) + [
    'human_fly/task_graph_actor.py', 'human_fly/task_sac.py', 'human_fly/task_replay.py',
    'human_fly/common_students.py', 'human_fly/graph_policy.py',
    'scripts/probe_native_task_learning.py', 'ops/native-task-learning-probe-20261107.md']
UPDATE_AT = (32, 44, 56, 68, 80, 92, 104, 116)


class ProbeWorld(TeacherWorld):
    def __init__(self, deadline, hold_sha):
        super().__init__()
        self.deadline, self.hold_sha, self.attempts = deadline, hold_sha, 0

    def check(self):
        assert time.monotonic() < self.deadline, 'Engineering time budget exhausted'
        assert digest('ops/work-paused.md') == PAUSE_SHA, 'Pause changed'
        assert digest('ops/gpu-hold.md') == self.hold_sha, 'Hold changed'

    def teacher_action(self):
        raise AssertionError('No teacher inference in task loop')

    def step(self, action):
        self.check()
        assert self.attempts < 728, 'Physical budget exhausted'
        self.attempts += 1
        return super().step(action)


def main():
    started = time.monotonic()
    ROOT.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, engineering_only=True, production_rows=0, production_weights=False,
                  learning_decisions=0, tail_decisions=0, updates=0, episodes=[], update_metrics=[],
                  timings={k: [] for k in ('reset', 'inference', 'record', 'replay', 'update', 'tail', 'checkpoint')})
    world = recorder = learner = None
    def interrupted(signum, frame):
        raise RuntimeError(f'Engineering probe signalled {signum}; no automatic resume')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        assert digest('ops/work-paused.md') == PAUSE_SHA
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        report['source_sha256'] = {p: digest(p) for p in SOURCES}
        report['pins'] = PINS
        for p, h in PINS.items(): assert digest(p) == h, p
        report['prerequisites'] = {}
        for name in ('native-task-recorder-20261107', 'task-graph-interface-20261107',
                     'task-sac-engineering-20261107', 'task-host-replay-20261107'):
            root = Path('artifacts/verification') / name
            result = json.loads((root / 'report.json').read_text())
            verified = json.loads((root / 'verified.json').read_text())
            assert result['passed'] and verified['passed']
            assert digest(root / 'report.json') == verified['report_sha256']
            for p, h in result['source_sha256'].items(): assert digest(p) == h, p
            report['prerequisites'][name] = digest(root / 'report.json')
        prepared = json.loads((PREPARED / 'report.json').read_text())
        assert digest(PREPARED / 'normalization.npz') == prepared['normalization_sha256']
        with np.load(PREPARED / 'normalization.npz') as a:
            mean, variance = a['mean'].copy(), a['variance'].copy()
        groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        graph = PROCESSED / 'incoming_l2.npz'
        qualified = json.loads(Path('artifacts/verification/common-students-cuda-20261106/report.json').read_text())
        assert digest(graph) == qualified['graph_sha256']
        matrix = sparse.load_npz(graph)
        report['inputs_sha256'] = {str(graph): digest(graph), str(PREPARED / 'normalization.npz'): prepared['normalization_sha256'],
                                  'configs/fullbody-muscle-groups.json': digest('configs/fullbody-muscle-groups.json')}
        def fresh():
            actor = TaskGraphActor(groups, mean, variance, matrix=matrix, seed=71107051, graph_arithmetic='dense')
            return TaskSAC(actor, seed=71107052, gamma=.999, initial_alpha=.001)
        learner = fresh()
        report['config'] = learner.config
        behavior = torch.Generator().manual_seed(71107053)
        replay = TaskReplay(128, max_bytes=128 * BYTES_PER_ROW, seed=71107054)
        world = ProbeWorld(started + 210, digest('ops/gpu-hold.md'))
        global_rng = torch.get_rng_state().clone()
        episode = -1
        command_velocities = ((1., 0.), (.7, .1), (.7, -.1), (0., 0.))
        clipping = []

        def begin_episode():
            nonlocal episode
            world.check()
            episode += 1
            assert episode < 8, 'Engineering reset budget exhausted'
            before = time.monotonic()
            pulse = None if episode % 2 == 0 else dict(body='thoracic1', force=[0., 20., 0.], start=.2, duration=.1)
            seed, index = 30 + episode, 311 + 7 * episode
            world.reset(seed, index=index, disturbance=pulse)
            item = dict(episode=episode, seed=seed, index=index, source=copy.deepcopy(world.sources[seed]),
                        velocity=command_velocities[episode % 4], pulse=pulse, learning_ticks=0,
                        ended=False, terminated=False, truncated=False, physical_return=0.)
            report['episodes'].append(item)
            result = TaskRecorder(world, groups, ROOT / f'episode-{episode:02d}',
                                  velocity=item['velocity'], horizon_ticks=64)
            report['timings']['reset'].append(time.monotonic() - before)
            return result

        def close_episode(last_group):
            before = time.monotonic()
            recorder.finish()
            if recorder.rows[-1]['terminated']:
                fields = {k: [] for k in ('time', 'qpos', 'model_markers', 'com', 'com_velocity', 'angular_momentum', 'foot_load')}
                try:
                    for tick in range(76):
                        mechanics = recorder.mechanics.sample(world)
                        fields['time'].append(float(world.data.time - world.rollout_start))
                        fields['qpos'].append(world.data.qpos.copy())
                        fields['model_markers'].append(world.view.xpos[world.marker_ids].copy())
                        fields['foot_load'].append(foot_loads(world))
                        for key in ('com', 'com_velocity', 'angular_momentum'): fields[key].append(mechanics[key])
                        if tick < 75:
                            world.step(last_group[recorder.mapping])
                            report['tail_decisions'] += 1
                finally:
                    np.savez_compressed(recorder.folder / 'excluded-full-fall-tail.npz', **{k: np.asarray(v) for k, v in fields.items()})
            report['timings']['tail'].append(time.monotonic() - before)

        report['setup_seconds'] = time.monotonic() - started
        with ExitStack() as stack:
            stack.enter_context(patch.object(world.teacher, 'predict', side_effect=AssertionError('Teacher inference forbidden')))
            stack.enter_context(patch('human_fly.teacher_distillation.reference_fields', side_effect=AssertionError('Reference query forbidden')))
            recorder = begin_episode()
            for decision in range(1, 129):
                world.check()
                if recorder is None: recorder = begin_episode()
                before = time.monotonic()
                raw = raw_input(world)
                with torch.inference_mode():
                    tensor = torch.from_numpy(raw).float()[None]
                    normalized = (tensor[:, :2289] - learner.actor.features.mean) / learner.actor.features.scale
                    clipping.append(float((normalized.abs() > 10).float().mean()))
                    group = learner.actor.sample(tensor, generator=behavior)['group'][0].numpy().copy()
                report['timings']['inference'].append(time.monotonic() - before)
                before = time.monotonic()
                row = recorder.step(group)
                report['learning_decisions'] += 1
                report['timings']['record'].append(time.monotonic() - before)
                before = time.monotonic()
                replay.append(row, episode_id=episode)
                report['timings']['replay'].append(time.monotonic() - before)
                item = report['episodes'][-1]
                item.update(learning_ticks=recorder.tick, ended=recorder.ended,
                            terminated=row['terminated'], truncated=row['truncated'],
                            physical_return=item['physical_return'] + row['reward'])
                if decision in UPDATE_AT:
                    before = time.monotonic()
                    batch = {k: torch.from_numpy(v) for k, v in replay.sample(16).items()}
                    report['update_metrics'].append(learner.update(batch))
                    report['updates'] = learner.updates
                    report['timings']['update'].append(time.monotonic() - before)
                if recorder.ended:
                    close_episode(group)
                    recorder = None
                if decision == 64:
                    before = time.monotonic()
                    if recorder is None: recorder = begin_episode()
                    recorder.finish()
                    snapshot = recorder.folder / 'final'
                    checkpoint = ROOT / 'engineering-midpoint.pt'
                    torch.save(dict(engineering_only=True, decision=decision, episode=episode,
                                    learner=learner.snapshot(), behavior_rng=behavior.get_state()), checkpoint)
                    replay_sha = replay.save(ROOT / 'engineering-replay')
                    manifest = dict(engineering_only=True, learner_sha256=digest(checkpoint),
                                    replay_metadata_sha256=replay_sha, native_prefix=str(snapshot),
                                    native_metadata_sha256=digest(snapshot.with_suffix('.json')),
                                    source_sha256=report['source_sha256'], decision=decision, episode=episode)
                    write_json(ROOT / 'engineering-midpoint.json', manifest)
                    expected_input = raw_input(world).copy()
                    expected_integration = state(world.model, world.data).copy()
                    expected_native = json.loads(snapshot.with_suffix('.json').read_text())
                    del learner
                    gc.collect()
                    learner = fresh()
                    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
                    assert saved['engineering_only'] and digest(checkpoint) == manifest['learner_sha256']
                    learner.restore(saved['learner'])
                    differences = tensor_differences(saved['learner'], learner.snapshot())
                    assert not differences, json.dumps(differences[:8])
                    behavior = torch.Generator(); behavior.set_state(saved['behavior_rng'])
                    torch.testing.assert_close(behavior.get_state(), saved['behavior_rng'], rtol=0, atol=0)
                    restored = TaskReplay.restore(ROOT / 'engineering-replay', max_bytes=replay.nbytes,
                                                  expected_metadata_sha256=replay_sha)
                    assert replay.total == restored.total and replay.rng.bit_generator.state == restored.rng.bit_generator.state
                    for name in replay.arrays: np.testing.assert_array_equal(replay.arrays[name], restored.arrays[name])
                    replay = restored
                    recorder = TaskRecorder(world, groups, ROOT / f'episode-{episode:02d}-restored',
                                            velocity=command_velocities[episode % 4], horizon_ticks=64)
                    recorder.restore_snapshot(snapshot)
                    np.testing.assert_array_equal(raw_input(world), expected_input)
                    np.testing.assert_array_equal(state(world.model, world.data), expected_integration)
                    recorder.save_snapshot(ROOT / 'native-roundtrip')
                    actual_native = json.loads((ROOT / 'native-roundtrip.json').read_text())
                    # NPZ zip timestamps may differ; compare contained arrays instead.
                    expected_native.pop('arrays_sha256'); actual_native.pop('arrays_sha256')
                    assert expected_native == actual_native
                    with np.load(snapshot.with_suffix('.npz')) as a, np.load(ROOT / 'native-roundtrip.npz') as b:
                        assert set(a.files) == set(b.files)
                        for name in a.files: np.testing.assert_array_equal(a[name], b[name])
                    report['combined_roundtrip_exact'] = True
                    report['checkpoint_sha256'] = digest(checkpoint)
                    report['timings']['checkpoint'].append(time.monotonic() - before)
                    del saved
                if decision % 16 == 0:
                    write_json(ROOT / 'progress.json', dict(learning_decisions=report['learning_decisions'],
                               tail_decisions=report['tail_decisions'], updates=report['updates'], episode=episode))
            if recorder is not None: recorder.finish()
        assert learner.updates == 8 and replay.total == 128 and world.teacher_calls == 0
        torch.testing.assert_close(global_rng, torch.get_rng_state(), rtol=0, atol=0)
        report.update(passed=True, replay_rows=replay.size, replay_array_bytes=replay.nbytes,
                      global_rng_untouched=True, normalization_clipping=dict(mean=float(np.mean(clipping)), maximum=float(np.max(clipping))),
                      numerical_invalids=0,
                      interpretation='CPU integration/cost evidence only; no learned movement, recovery, production checkpoint or GPU admission.')
        for p, h in report['source_sha256'].items(): assert digest(p) == h, p
        for p, h in PINS.items(): assert digest(p) == h, p
    except BaseException as exc:
        report['passed'] = False
        report['error'] = repr(exc)
        write_json(ROOT / 'failure.json', dict(error=repr(exc), automatic_resume=False))
        if world is not None:
            np.savez_compressed(ROOT / 'failure-native-state.npz', integration=state(world.model, world.data))
        if recorder is not None and not (recorder.folder / 'result.json').exists():
            recorder.finish()
        raise
    finally:
        if world is not None:
            report.update(physical_decisions=world.decisions, integration_attempts=world.attempts, teacher_queries=world.teacher_calls)
            world.close()
        report['elapsed_seconds'] = time.monotonic() - started
        write_json(ROOT / 'report.json', report)
        print(json.dumps({k: v for k, v in report.items() if k not in ('config', 'source_sha256', 'timings')}), flush=True)


if __name__ == '__main__': main()
