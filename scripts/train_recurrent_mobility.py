"""CPU full-connectome recurrent mobility; exact partial-rollout continuation."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import signal
import time
import traceback
from unittest.mock import patch

import numpy as np
from scipy import sparse
import torch

from human_fly.common_native_review import raw_input
from human_fly.connectome import PROCESSED
from human_fly.mobility_curriculum import reset_case
from human_fly.mobility_recording import MobilityRecorder
from human_fly.recurrent_connectome import RecurrentActorCritic
from human_fly.recurrent_ppo import SequencePPO
from human_fly.recurrent_mobility_run import PREPARED, load_spec, previous_segment
from human_fly.sequence_bank import write_json, foot_loads
from human_fly.task_replay import digest
from human_fly.teacher_distillation import TeacherWorld, state


class RecurrentWorld(TeacherWorld):
    def __init__(self, spec, deadline, counters):
        super().__init__()
        self.spec, self.deadline, self.counters = spec, deadline, counters

    def check(self):
        if time.monotonic() >= self.deadline: raise RuntimeError('Hard worker deadline; no resume')
        for p, key in [('ops/work-paused.md','pause_sha256'), ('ops/gpu-hold.md','hold_sha256')]:
            if digest(p) != self.spec[key]: raise RuntimeError(f'Pause/hold changed: {p}')

    def teacher_action(self): raise AssertionError('No recurrent teacher inference')

    def step(self, action):
        self.check()
        if self.counters['physical_attempts'] >= self.spec['settings']['physical_limit']:
            raise RuntimeError('Fixed physical budget exhausted')
        self.counters['physical_attempts'] += 1
        before = self.decisions
        try: return super().step(action)
        finally: self.counters['physical_decisions'] += self.decisions-before


def make_model(settings):
    with np.load(PREPARED/'normalization.npz') as a:
        mean, variance = a['mean'].copy(), a['variance'].copy()
    groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
    from human_fly.recurrent_mobility_run import GRAPH_SHA
    graph = PROCESSED/'incoming_l2.npz'
    if digest(graph) != GRAPH_SHA: raise ValueError('Changed full anatomical graph')
    return RecurrentActorCritic(sparse.load_npz(graph), groups, mean, variance, seed=settings['actor_seed']), groups


def save_fall_tail(world, recorder, group, counters, ticks):
    fields = {k: [] for k in ('time','qpos','model_markers','com','com_velocity','angular_momentum','foot_load')}
    try:
        for tick in range(ticks+1):
            sample = recorder.mechanics.sample(world)
            fields['time'].append(float(world.data.time-world.rollout_start))
            fields['qpos'].append(world.data.qpos.copy())
            fields['model_markers'].append(world.view.xpos[world.marker_ids].copy())
            fields['foot_load'].append(foot_loads(world))
            for k in ('com','com_velocity','angular_momentum'): fields[k].append(sample[k])
            if tick < ticks:
                world.step(group[recorder.mapping]); counters['tail_decisions'] += 1
    finally:
        np.savez_compressed(recorder.folder/'excluded-full-fall-tail.npz', **{k: np.asarray(v) for k,v in fields.items()})


def execute(args, spec, previous, output):
    started = time.monotonic(); s = spec['settings']
    counters = dict(learning_decisions=0, physical_attempts=0, physical_decisions=0,
                    tail_decisions=0, episode_id=-1, completed_episodes=0, falls=0, truncations=0)
    world = recorder = learner = None
    result = dict(failed=True, status='failed', mode=spec['mode'], spec_sha256=digest(args.spec),
                  segment=args.segment, cuda_used=False, teacher_queries=0)
    def interrupted(signum, frame): raise RuntimeError(f'Signalled{signum}; failed actor cannot resume')
    signal.signal(signal.SIGTERM, interrupted); signal.signal(signal.SIGINT, interrupted)
    try:
        model, groups = make_model(s)
        learner = SequencePPO(model, seed=s['shuffle_seed'], settings=s['ppo'])
        behavior = torch.Generator().manual_seed(s['behavior_seed'])
        hidden = model.core.initial_state()
        native_prefix, new_episode = None, True
        global_rng = None
        if previous:
            prior = json.loads((previous/'run-state.json').read_text())
            saved = torch.load(previous/'learner.pt', map_location='cpu', weights_only=True)
            if saved['spec_sha256'] != digest(args.spec) or saved['mode'] != spec['mode']:
                raise ValueError('Wrong recurrent checkpoint identity/mode')
            learner.restore(saved['learner']); hidden = saved['hidden'].clone()
            behavior.set_state(saved['behavior_rng']); global_rng = saved['global_rng'].clone()
            counters = prior['counters']; new_episode = prior['new_episode']
            native_prefix = previous/prior['native_prefix'] if prior['native_prefix'] else None
            if (native_prefix is None) != new_episode: raise ValueError('Native/neural episode boundary differs')
            del saved
        initial = dict(counters)
        world = RecurrentWorld(spec, started+args.seconds, counters)
        if global_rng is not None: torch.set_rng_state(global_rng)

        def begin(restore=None):
            if restore is None: counters['episode_id'] += 1
            case = reset_case(counters['episode_id'])
            # The recorder restore below preserves an episode's original program.
            world.source_cache.clear(); world.reset(case['seed'], index=case['index'], disturbance=case['pulse'])
            folder = output/'episodes'/f"{counters['episode_id']:06d}"
            rec = MobilityRecorder(world, groups, folder, velocity=case['velocity'], horizon_ticks=s['episode_ticks'])
            write_json(folder/'case.json', dict(case=case, source=world.sources[case['seed']], restored_from=str(restore) if restore else None))
            if restore: rec.restore_snapshot(restore)
            return rec

        with (output/'updates.jsonl').open('x') as metrics, (output/'episodes.jsonl').open('x') as events, ExitStack() as stack:
            stack.enter_context(patch.object(world.teacher, 'predict', side_effect=AssertionError('Teacher forbidden')))
            stack.enter_context(patch('human_fly.teacher_distillation.reference_fields', side_effect=AssertionError('Reference forbidden')))
            if native_prefix: recorder = begin(native_prefix)
            result['setup_seconds'] = time.monotonic()-started
            while counters['learning_decisions'] < s['learning_decisions'] or learner.pending:
                if time.monotonic() >= started+args.seconds-60: break
                world.check()
                if args.stop_rows is not None and counters['learning_decisions'] >= args.stop_rows: break
                if args.stop_updates is not None and learner.updates >= args.stop_updates: break
                if learner.pending:
                    metric = learner.update_one()
                    metrics.write(json.dumps(metric)+'\n'); metrics.flush()
                else:
                    if recorder is None:
                        recorder = begin(); hidden = model.core.initial_state(); new_episode = True
                    before = hidden.clone()
                    with torch.no_grad():
                        raw = torch.from_numpy(raw_input(world)).float()[None]
                        sample = model.sample(raw, hidden, behavior, torch.tensor([new_episode]))
                        hidden = sample['hidden'].detach()
                    group = sample['group'][0].numpy().copy()
                    row = recorder.step(group)
                    np.testing.assert_array_equal(row['observation'], raw[0].numpy())
                    with torch.no_grad():
                        next_value = 0. if row['terminated'] else float(model.step(
                            torch.from_numpy(row['next_observation'])[None], hidden)[2][0])
                    learner.append(raw=raw[0], hidden=before[0], reset=new_episode,
                        pre_tanh=sample['pre_tanh'][0], log_prob=sample['log_prob'][0], value=sample['value'][0],
                        reward=row['reward'], next_value=next_value, terminated=row['terminated'], truncated=row['truncated'])
                    new_episode = False; counters['learning_decisions'] += 1
                    if recorder.ended:
                        recorder.finish()
                        counters['completed_episodes'] += 1
                        counters['falls'] += int(row['terminated']); counters['truncations'] += int(row['truncated'])
                        events.write(json.dumps(dict(episode=counters['episode_id'], time=row['time'],
                            terminated=row['terminated'], truncated=row['truncated'], cumulative_learning=counters['learning_decisions']))+'\n')
                        events.flush()
                        if row['terminated']: save_fall_tail(world, recorder, group, counters, s['tail_ticks'])
                        recorder = None; hidden = model.core.initial_state(); new_episode = True
                if counters['learning_decisions'] % 32 == 0 or learner.pending:
                    write_json(output/'progress.json', dict(counters=counters, updates=learner.updates,
                        rollouts=learner.rollouts, partial_rows=len(learner.rows), update_cursor=learner.cursor,
                        elapsed_seconds=time.monotonic()-started, teacher_queries=world.teacher_calls))
            if recorder:
                recorder.finish(); native_prefix = str((recorder.folder/'final').relative_to(output))
            else: native_prefix = None
        assert world.teacher_calls == 0
        assert learner.rollouts*s['ppo']['rollout'] + len(learner.rows) == counters['learning_decisions']
        load_spec(args.spec)
        before_save = time.monotonic()
        torch.save(dict(mode=spec['mode'], spec_sha256=digest(args.spec), learner=learner.snapshot(),
            hidden=hidden, behavior_rng=behavior.get_state(), global_rng=torch.get_rng_state()), output/'learner.pt')
        write_json(output/'run-state.json', dict(counters=counters, native_prefix=native_prefix,
                   new_episode=new_episode, spec_sha256=digest(args.spec)))
        files = ['learner.pt','run-state.json']
        if native_prefix: files += [native_prefix+'.json',native_prefix+'.npz']
        complete = counters['learning_decisions'] == s['learning_decisions'] and not learner.rows
        result.update(failed=False, status='complete' if complete else 'ordinary-deadline',
            counters=counters, learning_decisions=counters['learning_decisions'], updates=learner.updates,
            rollouts=learner.rollouts, partial_rows=len(learner.rows), update_cursor=learner.cursor,
            checkpoint_artifacts={p:digest(output/p) for p in files}, checkpoint_seconds=time.monotonic()-before_save,
            segment_learning_decisions=counters['learning_decisions']-initial['learning_decisions'],
            segment_physical_decisions=counters['physical_decisions']-initial['physical_decisions'],
            previous_result_sha256=digest(previous/'result.json') if previous else None)
    except BaseException as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc())
        write_json(output/'failure.json', dict(error=repr(exc), resume_allowed=False)); raise
    finally:
        result.update(elapsed_seconds=time.monotonic()-started, partial_counters=counters,
                      partial_updates=learner.updates if learner else 0)
        if world:
            result['teacher_queries'] = world.teacher_calls
            if result['failed']:
                np.savez_compressed(output/'failed-native-state.npz', integration_state=state(world.model,world.data))
            world.close()
        write_json(output/'result.json', result)
        print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', type=Path, required=True); p.add_argument('--segment', type=int, required=True)
    p.add_argument('--seconds', type=float, default=900)
    p.add_argument('--stop-rows', type=int); p.add_argument('--stop-updates', type=int)
    args = p.parse_args(); spec = load_spec(args.spec)
    if spec['mode'] == 'production' and (args.stop_rows is not None or args.stop_updates is not None):
        raise ValueError('No production intermediate selection')
    if not 120 <= args.seconds <= 900: raise ValueError('Unbounded recurrent worker')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or str(torch.__version__) != '2.10.0+cpu':
        raise ValueError('Only the pinned CPU path is admitted')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.manual_seed(spec['settings']['actor_seed'] + 100)
    root = Path(spec['root'])
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = previous_segment(args.spec, args.segment)
        output = root/'segments'/f'segment-{args.segment:04d}'
        output.mkdir(parents=True, exist_ok=False)
        execute(args, spec, previous, output)


if __name__ == '__main__': main()
