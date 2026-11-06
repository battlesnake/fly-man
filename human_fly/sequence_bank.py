"""Stream physically executed teacher sequences for matched student comparisons.

The training fields contain current physical state and commands only. Privileged
teacher state is stored separately in reset provenance, never appended to inputs.
"""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

VERSION = 'common-physical-sequences-v1'
STRATA = ('calm', 'wind', 'jab', 'double')
TRAIN_SOURCES = tuple(range(10, 40))
HORIZON = 250
FALL_TAIL = 75
PILOT_EPISODES = 128
MAX_EPISODES = 8000
TARGET_ROWS = 1_600_000


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    """Publish a durable record only after all of its bytes are written."""
    path = Path(path)
    pending = path.with_suffix(path.suffix+'.pending')
    with pending.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def case_spec(episode):
    if not 0 <= episode < MAX_EPISODES:
        raise ValueError('Episode ID outside the declared campaign')
    rng = np.random.default_rng(61060000+episode)
    stratum = STRATA[episode % len(STRATA)]
    case = dict(episode=episode, stratum=stratum, rng_seed=61060000+episode,
                source_seed=int(rng.choice(TRAIN_SOURCES)),
                source_index=int(rng.integers(50, 301)), pulses=[])
    if stratum in ('jab', 'double'):
        starts = [(50, 126)] if stratum == 'jab' else [(25, 61), (100, 136)]
        for low, high in starts:
            start = int(rng.integers(low, high))
            duration = int(rng.integers(5, 11))
            angle = float(rng.uniform(-np.pi, np.pi))
            strength = float(rng.uniform(20., 40.) if stratum == 'jab' else rng.uniform(15., 35.))
            case['pulses'].append(dict(start_tick=start, duration_ticks=duration,
                body=str(rng.choice(('humerus_r', 'humerus_l', 'thoracic1'))),
                force=[strength*np.cos(angle), strength*np.sin(angle), 0.]))
    return case


def force_schedule(case):
    forces = np.zeros((HORIZON+FALL_TAIL, 3), dtype=np.float64)
    bodies = ['thoracic1']*len(forces)
    if case['stratum'] == 'wind':
        rng = np.random.default_rng(case['rng_seed']+1_000_000)
        eta = np.zeros(2)
        for tick in range(25, 200):
            eta = np.clip(.98*eta+5.*np.sqrt(1-.98**2)*rng.standard_normal(2), -15., 15.)
            forces[tick, :2] = eta
    for pulse in case['pulses']:
        start, end = pulse['start_tick'], pulse['start_tick']+pulse['duration_ticks']
        if np.any(forces[start:end]):
            raise ValueError('Simultaneous body loads are not declared')
        forces[start:end] = pulse['force']
        bodies[start:end] = [pulse['body']]*(end-start)
    return forces, bodies


def group_mapping(groups):
    if len(groups) != 138 or sorted(i for g in groups for i in g) != list(range(700)):
        raise ValueError('The common action mapping must partition all 700 muscles')
    mapping = np.empty(700, dtype=np.int32)
    for index, members in enumerate(groups):
        mapping[members] = index
    return np.asarray([g[0] for g in groups], dtype=np.int32), mapping


def worker_initialize(root, deadline, stop):
    # Imports and native/teacher state are private to each spawned process.
    import torch
    from human_fly.teacher_distillation import TeacherWorld
    global _WORLD, _ROOT, _DEADLINE, _STOP, _REPS, _MAPPING
    torch.set_num_threads(1)
    _ROOT, _DEADLINE, _STOP = Path(root), deadline, stop

    class ScheduledWorld(TeacherWorld):
        def force(self):
            tick = round((self.data.time-self.origin_time)/.02)
            if self.first_failure is not None or not 0 <= tick < len(self.scheduled_forces):
                return self.model.body('thoracic1').id, np.zeros(3)
            return self.model.body(self.scheduled_bodies[tick]).id, self.scheduled_forces[tick].copy()

    _WORLD = ScheduledWorld()
    _REPS, _MAPPING = group_mapping(json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups'])


def foot_loads(world):
    """Actual final solver sample, at current state time minus 2 ms."""
    import mujoco
    model, data = world.model, world.data
    if not hasattr(world, 'load_bodies'):
        world.load_bodies = [{model.body(f'{name}_{side}').id for name in ('talus', 'calcn', 'toes')}
                             for side in ('r', 'l')]
    floor = model.geom('floor').id
    loads, wrench = np.zeros(2), np.empty(6)
    for index, contact in enumerate(data.contact[:data.ncon]):
        if floor not in (contact.geom1, contact.geom2):
            continue
        geom = contact.geom2 if contact.geom1 == floor else contact.geom1
        for side, bodies in enumerate(world.load_bodies):
            if int(model.geom_bodyid[geom]) in bodies:
                mujoco.mj_contactForce(model, data, index, wrench)
                loads[side] += max(0., float(wrench[0]))
    return loads


def collect_episode(episode):
    from human_fly.free_mocap import physical_state
    from human_fly.free_teacher import ScalarChartError
    from human_fly.mocap_learning import InvalidPhysics
    from human_fly.retarget import LANDMARKS
    from human_fly.teacher_distillation import state
    world = _WORLD
    if _STOP.is_set() or time.monotonic() >= _DEADLINE-25:
        return dict(episode=episode, skipped_at_deadline=True)
    folder = _ROOT/'episodes'/f'{episode:05d}'
    if folder.exists():
        raise ValueError('Existing episode must be verified/skipped by the parent')
    folder.mkdir(parents=True)
    spec = case_spec(episode)
    started = time.monotonic()
    write_json(folder/'started.json', dict(spec=spec, pid=os.getpid(), started_monotonic=started))
    arrays = {name: [] for name in ('raw_x', 'teacher_group', 'executed_group', 'control_group', 'held',
              'time', 'qpos', 'model_markers', 'force', 'force_body', 'force_time', 'foot_load', 'foot_load_time')}
    result = dict(episode=episode, spec=spec, completed=False, admitted=False,
                  decisions=0, teacher_calls=0, invalid=None, teacher_chart_error=None,
                  first_failure_time=None, privileged_teacher=True, actor_calls=0, optimizer_updates=0)
    before_decisions, before_teacher = world.decisions, world.teacher_calls
    try:
        world.reset(spec['source_seed'], index=spec['source_index'], disturbance=None)
        world.scheduled_forces, world.scheduled_bodies = force_schedule(spec)
        packet = world.packet()
        reset_meta = {k: v for k, v in packet.items() if k not in ('integration_state', 'measurement')}
        write_json(folder/'reset.json', reset_meta)
        np.savez_compressed(folder/'reset.npz', integration_state=packet['integration_state'],
                            **asdict(packet['measurement']))
        result['source'] = world.sources[spec['source_seed']]
        def frame():
            arrays['time'].append(float(world.data.time-world.origin_time))
            arrays['qpos'].append(world.data.qpos.copy())
            arrays['model_markers'].append(world.view.xpos[world.marker_ids].copy())
        frame()
        first_fall_tick = None
        last = None
        for tick in range(HORIZON+FALL_TAIL):
            if first_fall_tick is None and tick >= HORIZON:
                break
            if first_fall_tick is not None and tick >= first_fall_tick+FALL_TAIL:
                break
            raw = np.r_[physical_state(world.model, world.view, world.key_ids), world.command].astype(np.float32)
            if raw.shape != (2304,) or not np.isfinite(raw).all():
                raise ValueError('Invalid raw physical input')
            held = False
            try:
                action = world.teacher_action()
            except ScalarChartError as error:
                result['teacher_chart_error'] = dict(time=tick*.02, message=str(error))
                if first_fall_tick is None or last is None:
                    break
                action, held = last.copy(), True
            np.testing.assert_array_equal(action, action[_REPS][_MAPPING])
            try:
                _, applied = world.step(action)
            except InvalidPhysics as error:
                result['invalid'] = dict(time=tick*.02, warnings=error.warnings.tolist())
                np.savez_compressed(folder/'invalid.npz', before=error.before, after=error.after,
                                    warnings=error.warnings)
                _STOP.set()
                break
            expected = np.zeros(3) if first_fall_tick is not None else world.scheduled_forces[tick]
            np.testing.assert_array_equal(applied['force'], expected)
            arrays['raw_x'].append(raw)
            arrays['teacher_group'].append(action[_REPS].copy())
            arrays['executed_group'].append(action[_REPS].copy())
            np.testing.assert_array_equal(applied['control'], applied['control'][_REPS][_MAPPING])
            arrays['control_group'].append(applied['control'][_REPS].copy())
            arrays['held'].append(held)
            arrays['force'].append(applied['force'])
            arrays['force_body'].append(applied['body'])
            arrays['force_time'].append(applied['time']-world.origin_time)
            arrays['foot_load'].append(foot_loads(world))
            arrays['foot_load_time'].append(float(world.data.time-world.origin_time-world.model.opt.timestep))
            last = action.copy()
            frame()
            if first_fall_tick is None and world.first_failure is not None:
                first_fall_tick = tick+1
            if (tick+1) % 25 == 0:
                write_json(folder/'progress.json', dict(completed_decisions=tick+1,
                           first_failure_time=world.first_failure))
        points = np.asarray(arrays['model_markers'])[:, 0]
        within = np.asarray(arrays['time']) <= HORIZON*.02+1e-8
        delta = points[within][-1]-points[0]
        minimum = float(points[within, 2].min())
        result.update(completed=True, decisions=world.decisions-before_decisions,
                      teacher_calls=world.teacher_calls-before_teacher,
                      first_failure_time=world.first_failure,
                      recorded_seconds=arrays['time'][-1], minimum_pelvis_height_m=minimum,
                      forward_progress_m=float(delta[0]), lateral_displacement_m=float(delta[1]),
                      physical_rows=len(arrays['raw_x']), elapsed_seconds=time.monotonic()-started,
                      body_sha256=digest('artifacts/verification/free-root-20261104/model.mjb'))
        result['admitted'] = bool(result['invalid'] is None and result['teacher_chart_error'] is None
            and world.first_failure is None and len(arrays['raw_x']) == HORIZON
            and minimum >= .65 and delta[0] >= .7*HORIZON*.02 and abs(delta[1]) <= .75)
        # Whole failed episodes and all tails remain evidence, with zero fit labels.
        arrays = {k: np.asarray(v) for k, v in arrays.items()}
        arrays['fit_mask'] = np.full(len(arrays['raw_x']), result['admitted'], dtype=bool)
        arrays['marker_names'] = np.asarray(list(LANDMARKS))
        np.savez_compressed(folder/'sequence.npz', **arrays)
        result['sequence_sha256'] = digest(folder/'sequence.npz')
        result['admitted_rows'] = int(arrays['fit_mask'].sum())
        result['applied_impulse_Ns'] = (arrays['force'].sum(axis=0)*.02).tolist()
        result['step_pose_writes'] = result['root_assistance'] = 0
        result['foot_load_measurement_lag_seconds'] = .002
        write_json(folder/'metrics.json', result)
        return result
    except BaseException as error:
        result.update(error=repr(error), decisions=world.decisions-before_decisions,
                      teacher_calls=world.teacher_calls-before_teacher)
        write_json(folder/'failure.json', result)
        _STOP.set()
        raise
