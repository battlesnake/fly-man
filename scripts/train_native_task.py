"""One bounded CPU segment of the immutable fresh native task-learning run."""
import argparse
from contextlib import ExitStack
import fcntl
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
from human_fly.connectome import PROCESSED
from human_fly.native_task_recording import TaskRecorder
from human_fly.sequence_bank import write_json, foot_loads
from human_fly.task_graph_actor import TaskGraphActor
from human_fly.task_replay import TaskReplay, BYTES_PER_ROW, digest
from human_fly.task_run import SETTINGS, PREPARED, load_spec, previous_segment, reset_case
from human_fly.task_sac import TaskSAC
from human_fly.teacher_distillation import TeacherWorld, state


class TaskWorld(TeacherWorld):
    def __init__(self, spec, deadline, counters):
        super().__init__()
        self.spec, self.deadline, self.counters = spec, deadline, counters

    def check(self):
        if time.monotonic() >= self.deadline: raise RuntimeError('Worker hard deadline; no resume')
        if digest('ops/work-paused.md') != self.spec['pause_sha256']: raise RuntimeError('Pause changed')
        if digest('ops/gpu-hold.md') != self.spec['hold_sha256']: raise RuntimeError('Hold changed')

    def teacher_action(self):
        raise AssertionError('Task run forbids teacher inference')

    def step(self, action):
        self.check()
        if self.counters['physical_attempts'] >= SETTINGS['physical_limit']:
            raise RuntimeError('Fixed physical cost limit exhausted; no extension')
        self.counters['physical_attempts'] += 1
        before = self.decisions
        try:
            return super().step(action)
        finally:
            self.counters['physical_decisions'] += self.decisions - before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--segment', type=int, required=True)
    parser.add_argument('--seconds', type=float, default=900.)
    parser.add_argument('--engineering-zero', action='store_true')
    args = parser.parse_args()
    spec = load_spec(args.spec)
    if not 120 <= args.seconds <= 900: raise ValueError('Bound worker to120..900seconds')
    if args.engineering_zero != (spec['mode'] == 'engineering'):
        raise ValueError('Engineering weights and zero-work routing cannot enter production')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert str(torch.__version__) == '2.10.0+cpu'
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(spec['root'])
    with (root / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = previous_segment(args.spec, args.segment)
        output = root / 'segments' / f'segment-{args.segment:04d}'
        output.mkdir(parents=True, exist_ok=False)
        execute(args, spec, previous, output)


def execute(args, spec, previous, output):
    started = time.monotonic()
    world = recorder = learner = replay = None
    counters = dict(learning_decisions=0, physical_decisions=0, physical_attempts=0,
                    tail_decisions=0, episode_id=-1, completed_episodes=0,
                    falls=0, truncations=0, clip_sum=0., clip_max=0.)
    result = dict(mode=spec['mode'], spec_sha256=digest(args.spec), segment=args.segment,
                  status='failed', failed=True, cuda_used=False, teacher_queries=0)
    native_prefix = None
    def interrupted(signum, frame): raise RuntimeError(f'Signalled {signum}; failed actors cannot resume')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    metrics = (output / 'updates.jsonl').open('x')
    events = (output / 'episodes.jsonl').open('x')
    try:
        if previous:
            prior_state = json.loads((previous / 'run-state.json').read_text())
            counters = prior_state['counters']
            if prior_state['native_prefix']:
                native_prefix = previous / prior_state['native_prefix']
        initial_counters = dict(counters)
        with np.load(PREPARED / 'normalization.npz') as a:
            mean, variance = a['mean'].copy(), a['variance'].copy()
        groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        graph = PROCESSED / 'incoming_l2.npz'
        qualified = json.loads(Path('artifacts/verification/common-students-cuda-20261106/report.json').read_text())
        if digest(graph) != qualified['graph_sha256']: raise ValueError('Graph changed')
        matrix = sparse.load_npz(graph)
        actor = TaskGraphActor(groups, mean, variance, matrix=matrix,
                              seed=SETTINGS['actor_seed'], graph_arithmetic=SETTINGS['graph_arithmetic'])
        learner = TaskSAC(actor, seed=SETTINGS['critic_seed'], widths=tuple(SETTINGS['critic_widths']),
                          gamma=SETTINGS['gamma'], tau=SETTINGS['tau'], initial_alpha=SETTINGS['initial_alpha'],
                          target_entropy=SETTINGS['target_entropy'], learning_rate=SETTINGS['learning_rate'])
        behavior = torch.Generator().manual_seed(SETTINGS['behavior_seed'])
        capacity = spec['replay_capacity']
        restored_global_rng = None
        if previous:
            saved = torch.load(previous / 'learner.pt', map_location='cpu', weights_only=True)
            if saved['mode'] != spec['mode'] or saved['spec_sha256'] != digest(args.spec):
                raise ValueError('Checkpoint belongs to another method/mode')
            learner.restore(saved['learner'])
            behavior.set_state(saved['behavior_rng'])
            restored_global_rng = saved['global_torch_rng'].clone()
            replay = TaskReplay.restore(previous / 'replay', max_bytes=capacity * BYTES_PER_ROW,
                                        expected_metadata_sha256=prior_state['replay_metadata_sha256'])
            if replay.total != counters['learning_decisions']: raise ValueError('Replay/runner count mismatch')
            if learner.updates != max(0, replay.total - SETTINGS['warmup']): raise ValueError('Optimizer count mismatch')
            del saved
        else:
            replay = TaskReplay(capacity, max_bytes=capacity * BYTES_PER_ROW, seed=SETTINGS['replay_seed'])
        world = TaskWorld(spec, started + args.seconds, counters)
        if restored_global_rng is not None: torch.set_rng_state(restored_global_rng)

        def begin_episode(*, restore=None):
            if restore is None: counters['episode_id'] += 1
            case = reset_case(counters['episode_id'])
            # Keep only the current cached reset state; the long run has many starts.
            world.source_cache.clear()
            world.reset(case['seed'], index=case['index'], disturbance=case['pulse'])
            folder = output / 'episodes' / f"{counters['episode_id']:06d}"
            rec = TaskRecorder(world, groups, folder, velocity=case['velocity'], horizon_ticks=SETTINGS['episode_ticks'])
            write_json(folder / 'case.json', dict(case=case, source=world.sources[case['seed']], restored_from=str(restore) if restore else None))
            if restore is not None: rec.restore_snapshot(restore)
            return rec

        def finish_episode(last_group):
            recorder.finish()
            last = recorder.rows[-1]
            counters['completed_episodes'] += 1
            counters['falls'] += int(last['terminated'])
            counters['truncations'] += int(last['truncated'])
            events.write(json.dumps(dict(episode=counters['episode_id'], time=last['time'],
                terminated=last['terminated'], truncated=last['truncated'], cumulative_learning=counters['learning_decisions'])) + '\n')
            events.flush()
            if last['terminated']:
                fields = {k: [] for k in ('time', 'qpos', 'model_markers', 'com', 'com_velocity', 'angular_momentum', 'foot_load')}
                try:
                    for tick in range(SETTINGS['tail_ticks'] + 1):
                        sample = recorder.mechanics.sample(world)
                        fields['time'].append(float(world.data.time - world.rollout_start))
                        fields['qpos'].append(world.data.qpos.copy())
                        fields['model_markers'].append(world.view.xpos[world.marker_ids].copy())
                        fields['foot_load'].append(foot_loads(world))
                        for k in ('com', 'com_velocity', 'angular_momentum'): fields[k].append(sample[k])
                        if tick < SETTINGS['tail_ticks']:
                            world.step(last_group[recorder.mapping])
                            counters['tail_decisions'] += 1
                finally:
                    np.savez_compressed(recorder.folder / 'excluded-full-fall-tail.npz', **{k: np.asarray(v) for k, v in fields.items()})

        with ExitStack() as stack:
            stack.enter_context(patch.object(world.teacher, 'predict', side_effect=AssertionError('Teacher query forbidden')))
            stack.enter_context(patch('human_fly.teacher_distillation.reference_fields', side_effect=AssertionError('Reference query forbidden')))
            if native_prefix is not None: recorder = begin_episode(restore=native_prefix)
            elif previous is None: recorder = begin_episode()
            result['setup_seconds'] = time.monotonic() - started
            while not args.engineering_zero and counters['learning_decisions'] < SETTINGS['learning_decisions']:
                if time.monotonic() >= started + args.seconds - 35: break
                world.check()
                if recorder is None: recorder = begin_episode()
                with torch.inference_mode():
                    raw = torch.from_numpy(raw_input(world)).float()[None]
                    scaled = (raw[:, :2289] - actor.features.mean) / actor.features.scale
                    clip = float((scaled.abs() > 10).float().mean())
                    group = actor.sample(raw, generator=behavior)['group'][0].numpy().copy()
                row = recorder.step(group)
                replay.append(row, episode_id=counters['episode_id'])
                counters['learning_decisions'] += 1
                counters['clip_sum'] += clip; counters['clip_max'] = max(counters['clip_max'], clip)
                n = counters['learning_decisions']
                if n > SETTINGS['warmup']:
                    batch = {k: torch.from_numpy(v) for k, v in replay.sample(SETTINGS['batch_size']).items()}
                    metric = learner.update(batch)
                    metrics.write(json.dumps(dict(decision=n, **metric)) + '\n')
                if recorder.ended:
                    finish_episode(group)
                    recorder = None
                if n % 128 == 0:
                    metrics.flush()
                    write_json(output / 'progress.json', dict(counters=counters, updates=learner.updates,
                               elapsed_seconds=time.monotonic() - started, teacher_queries=world.teacher_calls))
            if recorder is not None:
                recorder.finish()
                native_prefix = str((recorder.folder / 'final').relative_to(output))
            else: native_prefix = None
        assert world.teacher_calls == 0 and replay.total == counters['learning_decisions']
        assert learner.updates == max(0, replay.total - SETTINGS['warmup'])
        load_spec(args.spec)  # No source/method changes during work.
        before = time.monotonic()
        torch.save(dict(mode=spec['mode'], spec_sha256=digest(args.spec), learner=learner.snapshot(),
                        behavior_rng=behavior.get_state(), global_torch_rng=torch.get_rng_state()), output / 'learner.pt')
        replay_sha = replay.save(output / 'replay')
        write_json(output / 'run-state.json', dict(counters=counters, native_prefix=native_prefix,
                   replay_metadata_sha256=replay_sha, spec_sha256=digest(args.spec)))
        names = ['learner.pt', 'replay.npz', 'replay.json', 'run-state.json']
        if native_prefix: names += [native_prefix + '.json', native_prefix + '.npz']
        result.update(checkpoint_artifacts={p: digest(output / p) for p in names},
                      status='engineering-zero' if args.engineering_zero else (
                          'complete' if replay.total == SETTINGS['learning_decisions'] else 'ordinary-deadline'),
                      failed=False, checkpoint_seconds=time.monotonic() - before,
                      learning_decisions=replay.total, updates=learner.updates, counters=counters,
                      segment_learning_decisions=replay.total - initial_counters['learning_decisions'],
                      segment_physical_decisions=counters['physical_decisions'] - initial_counters['physical_decisions'],
                      previous_result_sha256=digest(previous / 'result.json') if previous else None,
                      replay_array_bytes=replay.nbytes)
    except BaseException as exc:
        result.update(error=repr(exc), failed=True, status='failed', counters=counters,
                      learning_decisions=counters['learning_decisions'], updates=learner.updates if learner else 0)
        write_json(output / 'failure.json', dict(error=repr(exc), automatic_resume=False, counters=counters))
        if world is not None:
            np.savez_compressed(output / 'failed-native-state.npz', integration=state(world.model, world.data))
        if recorder is not None and not (recorder.folder / 'result.json').exists(): recorder.finish()
        if learner is not None:
            torch.save(dict(excluded_failed=True, learner=learner.snapshot()), output / 'excluded-failed-learner.pt')
        raise
    finally:
        metrics.close(); events.close()
        if world is not None:
            result['teacher_queries'] = world.teacher_calls
            result['segment_world_decisions'] = world.decisions
            world.close()
        result['elapsed_seconds'] = time.monotonic() - started
        write_json(output / 'result.json', result)
        print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
