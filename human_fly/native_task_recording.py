"""Explicit current/next native transitions; no learner or teacher queries."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from human_fly.common_native_review import Mechanics, raw_input
from human_fly.free_teacher import Measurement
from human_fly.sequence_bank import group_mapping, foot_loads, digest, write_json
from human_fly.teacher_distillation import state
from human_fly.task_objective import VERSION, command, reward, boundaries

METHOD_SOURCES = ('human_fly/native_task_recording.py', 'human_fly/task_objective.py',
                  'human_fly/common_native_review.py', 'human_fly/teacher_distillation.py',
                  'human_fly/sequence_bank.py')


class TaskRecorder:
    def __init__(self, world, groups, folder, *, velocity=(1., 0.), horizon_ticks=1500):
        if not isinstance(horizon_ticks, int) or not 1 <= horizon_ticks <= 1500:
            raise ValueError('Bound the task episode to 1..1500 control intervals')
        self.world, self.folder = world, Path(folder)
        self.reps, self.mapping = group_mapping(groups)
        self.mapping_sha = hashlib.sha256(self.mapping.tobytes()).hexdigest()
        self.method_sha = {p:digest(p) for p in METHOD_SOURCES}
        self.command = command(velocity)
        self.horizon_ticks, self.tick, self.start_tick = horizon_ticks, 0, 0
        self.ended, self.rows = False, []
        self.mechanics = Mechanics(world)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.world.command = self.command.copy()
        if world.first_failure is not None:
            raise ValueError('Reset to a nonterminated physical state before task recording')
        self.teacher_calls, self.initial_decisions = world.teacher_calls, world.decisions
        self.attempts = 0
        if world.model.opt.timestep != .002:
            raise ValueError('This recorder requires the qualified 2 ms physics timestep')
        write_json(self.folder/'started.json', dict(version=VERSION, horizon_ticks=horizon_ticks,
            velocity=self.command[12:14].tolist(), seed=world.seed, source_index=world.source_index,
            mapping_sha256=self.mapping_sha, teacher_queries_allowed=False))
        self.save_snapshot(self.folder/'initial')

    def step(self, groups, *, next_velocity=None):
        if self.ended:
            raise RuntimeError('Episode ended; never step or auto-reset through a boundary')
        groups = np.asarray(groups)
        if groups.shape != (138,) or not np.isfinite(groups).all() or np.max(np.abs(groups)) > 1:
            raise ValueError('Expected bounded 138 group commands; no silent clipping')
        next_command = self.command.copy() if next_velocity is None else command(next_velocity)
        w = self.world
        w.command = self.command.copy()
        before = state(w.model, w.data)
        observation = raw_input(w)
        measured_before = self.mechanics.sample(w)
        np.testing.assert_array_equal(before, state(w.model, w.data))
        action = groups[self.mapping].copy()
        try:
            self.attempts += 1
            _, applied = w.step(action)
            self.tick += 1
            after = state(w.model, w.data)
            measured = self.mechanics.sample(w)
            np.testing.assert_array_equal(after, state(w.model, w.data))
            if w.teacher_calls != self.teacher_calls:
                raise AssertionError('Teacher queried inside task recorder')
            np.testing.assert_array_equal(w.data.ctrl, applied['control'])
            terminated, truncated = boundaries(w.first_failure is not None, self.tick, self.horizon_ticks)
            value, terms = reward(measured, applied['control'], self.command[12:14], terminated)
            old_command = self.command.copy()
            self.command, w.command = next_command.copy(), next_command.copy()
            following = raw_input(w)  # Actual post-step input, captured before any reset.
            row = dict(tick=self.tick, observation=observation, next_observation=following,
                command=old_command, next_command=next_command.copy(), sampled_group=groups.copy(),
                executed_group=action[self.reps].copy(), controls=applied['control'].copy(),
                reward=value, reward_terms=terms, terminated=terminated, truncated=truncated,
                bootstrap=not terminated, time=float(w.data.time-w.rollout_start),
                force=applied['force'].copy(), force_body=applied['body'],
                force_time=float(applied['time']-w.rollout_start),
                foot_load=foot_loads(w), foot_load_time=float(w.data.time-w.rollout_start-.002),
                mechanics_before=measured_before, mechanics_after=measured,
                qpos=w.data.qpos.copy(), model_markers=w.view.xpos[w.marker_ids].copy())
            np.testing.assert_array_equal(row['sampled_group'], row['executed_group'])
            self.rows.append(row)
            self.ended = terminated or truncated
            return row
        except BaseException as exc:
            self.ended = True
            arrays = dict(before=before, after=state(w.model, w.data), action=action,
                          observation=observation)
            if hasattr(exc, 'warnings'): arrays['warnings'] = exc.warnings
            np.savez_compressed(self.folder/'fault.npz', **arrays)
            write_json(self.folder/'failure.json', dict(error=repr(exc),
                attempted_tick=self.start_tick+self.attempts, integration_attempts=self.attempts,
                physical_decisions=w.decisions-self.initial_decisions,
                completed_recorded_transitions=len(self.rows), reuse_allowed=False))
            raise

    def save_snapshot(self, prefix):
        prefix = Path(prefix)
        if prefix.with_suffix('.json').exists() or prefix.with_suffix('.npz').exists():
            raise ValueError('Never overwrite a task snapshot')
        w = self.world
        packet = w.packet()
        arrays = {f'measurement_{k}':v for k,v in asdict(packet.pop('measurement')).items()}
        arrays['integration_state'] = packet.pop('integration_state')
        arrays['initial_pelvis'] = w.initial_pelvis.copy()
        np.savez_compressed(prefix.with_suffix('.npz'), **arrays)
        meta = dict(version=VERSION, packet=packet, tick=self.tick, horizon_ticks=self.horizon_ticks,
            command=self.command.tolist(), ended=self.ended, rollout_start=w.rollout_start,
            first_failure=w.first_failure, monitor_low_since=w.monitor.low_since,
            monitor_first=copy.deepcopy(w.monitor.first), mapping_sha256=self.mapping_sha,
            method_sha256=self.method_sha,
            arrays_sha256=digest(prefix.with_suffix('.npz')))
        write_json(prefix.with_suffix('.json'), meta)

    def restore_snapshot(self, prefix):
        if self.rows:
            raise ValueError('Restore only into a new output segment')
        prefix = Path(prefix)
        m = json.loads(prefix.with_suffix('.json').read_text())
        if (m['version'] != VERSION or m['ended'] or m['first_failure'] is not None
                or m['horizon_ticks'] != self.horizon_ticks or m['mapping_sha256'] != self.mapping_sha
                or not 0 <= m['tick'] < self.horizon_ticks):
            raise ValueError('Wrong or terminated task snapshot')
        if digest(prefix.with_suffix('.npz')) != m['arrays_sha256']:
            raise ValueError('Task snapshot arrays changed')
        if m['method_sha256'] != self.method_sha or any(digest(p) != h for p,h in self.method_sha.items()):
            raise ValueError('Task snapshot method changed')
        with np.load(prefix.with_suffix('.npz'), allow_pickle=False) as a:
            packet = dict(m['packet'], integration_state=a['integration_state'].copy(),
                measurement=Measurement(**{k.removeprefix('measurement_'):a[k].copy()
                    for k in a.files if k.startswith('measurement_')}))
            self.world.restore(packet)
            self.world.initial_pelvis = a['initial_pelvis'].copy()
        w = self.world
        w.rollout_start, w.first_failure = m['rollout_start'], m['first_failure']
        w.monitor.low_since, w.monitor.first = m['monitor_low_since'], copy.deepcopy(m['monitor_first'])
        self.command = command(np.asarray(m['command'])[12:14])
        np.testing.assert_array_equal(self.command, np.asarray(m['command'], dtype=np.float32))
        w.command = self.command.copy()
        self.tick = self.start_tick = m['tick']
        write_json(self.folder/'restored.json', dict(snapshot=str(prefix), metadata_sha256=digest(prefix.with_suffix('.json')),
            arrays_sha256=m['arrays_sha256'], start_tick=self.start_tick))

    def finish(self):
        if (self.folder/'result.json').exists():
            raise ValueError('Segment already published')
        arrays = {}
        if self.rows:
            for key in self.rows[0]:
                if isinstance(self.rows[0][key], dict):
                    for field in self.rows[0][key]:
                        arrays[f'{key}__{field}'] = np.asarray([r[key][field] for r in self.rows])
                else:
                    arrays[key] = np.asarray([r[key] for r in self.rows])
        np.savez_compressed(self.folder/'transitions.npz', **arrays)
        self.save_snapshot(self.folder/'final')
        write_json(self.folder/'result.json', dict(completed=not (self.folder/'failure.json').exists(),
            version=VERSION, transitions=len(self.rows), start_tick=self.start_tick, end_tick=self.tick,
            episode_ended=self.ended, teacher_queries=self.world.teacher_calls-self.teacher_calls,
            transitions_sha256=digest(self.folder/'transitions.npz'), optimizer_updates=0,
            physical_decisions=self.world.decisions-self.initial_decisions,
            integration_attempts=self.attempts, scope='Task recorder; no learner or actor admission'))
