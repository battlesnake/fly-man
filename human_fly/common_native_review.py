"""Unassisted native common-student recorder; diagnostics use private MjData."""
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy import sparse
import torch

from human_fly.common_evaluation import DT, HORIZON, FALL_TAIL, schedule, should_continue, failure_outcome
from human_fly.common_students import CommonStudent, VERSION
from human_fly.connectome import PROCESSED
from human_fly.foot_feedback import FootFeedbackSampler
from human_fly.free_balance_features import BalanceFeatures
from human_fly.free_mocap import physical_state
from human_fly.mocap_learning import InvalidPhysics
from human_fly.retarget import LANDMARKS
from human_fly.sequence_bank import digest, write_json, foot_loads
from human_fly.teacher_distillation import TeacherWorld, state


def load_actor(checkpoint, normalization):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = dict(saved['config'])
    if config.pop('version') != VERSION:
        raise ValueError('Wrong common student version')
    wiring = config.pop('wiring_sha256')
    config['graph_arithmetic'] = 'sparse'
    matrix = sparse.load_npz(PROCESSED/'incoming_l2.npz') if config['kind'] == 'graph' else None
    with np.load(normalization) as norm:
        actor = CommonStudent(mean=norm['mean'], variance=norm['variance'], matrix=matrix, **config)
    if actor.config['wiring_sha256'] != wiring:
        raise ValueError('Different physical evaluator wiring')
    # Loading learned parameters must not silently overwrite fixed normalization.
    for name in ('mean', 'scale', 'group_index'):
        if not torch.equal(actor.state_dict()[name], saved['state_dict'][name]):
            raise ValueError(f'Changed fixed evaluator buffer: {name}')
    actor.load_state_dict(saved['state_dict'])
    actor.eval()
    return actor, saved


class ReviewWorld(TeacherWorld):
    def teacher_action(self):
        raise RuntimeError('Native student review cannot query a teacher')

    def set_case(self, case):
        self.scheduled_force, self.scheduled_bodies = schedule(case)
        self.reset(case['source_seed'], index=case['source_index'], disturbance=None)

    def force(self):
        tick = round((self.data.time-self.rollout_start)/DT)
        if self.first_failure is not None or not 0 <= tick < len(self.scheduled_force):
            return self.model.body('thoracic1').id, np.zeros(3)
        return self.model.body(self.scheduled_bodies[tick]).id, self.scheduled_force[tick].copy()


def raw_input(world):
    raw = np.r_[physical_state(world.model, world.view, world.key_ids), world.command].astype(np.float32)
    if raw.shape != (2304,) or not np.isfinite(raw).all():
        raise ValueError('Invalid physical student observation')
    return raw


class Mechanics:
    def __init__(self, world):
        self.balance = BalanceFeatures(world.model)
        self.foot = FootFeedbackSampler(world.model)

    def sample(self, world):
        # The private copy refreshes positions/velocities, never the live solver.
        features = self.balance.sample(world.data)
        data, root = self.balance.data, self.balance.root
        foot = self.foot.physical(data, expected_time=float(world.data.time)).reshape(2, 4)
        return dict(com=data.subtree_com[root].copy(), com_velocity=data.subtree_linvel[root].copy(),
                    linear_momentum=(self.balance.mass*data.subtree_linvel[root]).copy(),
                    angular_momentum=data.subtree_angmom[root].copy(),
                    foot_positions=np.stack([data.xpos[self.balance.heel[s]] for s in ('r', 'l')]),
                    toe_heel_clearance=foot[:, :2].copy(), toe_velocity_xz=foot[:, 2:].copy(),
                    upright=float(features[-2]), pelvis_height=float(features[-1]))


def record_case(world, actor, case, folder, *, horizon_ticks=HORIZON, engineering=False):
    if horizon_ticks != HORIZON and not engineering:
        raise ValueError('Production physical horizon is fixed at 30 seconds')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder/'started.json', dict(case=case, engineering=engineering, horizon_ticks=horizon_ticks))
    started = time.monotonic()
    world.set_case(case)
    initial_state = state(world.model, world.data)
    np.savez_compressed(folder/'initial.npz', integration_state=initial_state)
    mechanics = Mechanics(world)
    arrays = {k: [] for k in ('time', 'qpos', 'model_markers', 'com', 'com_velocity', 'linear_momentum',
              'angular_momentum', 'foot_positions', 'toe_heel_clearance', 'toe_velocity_xz', 'upright',
              'pelvis_height', 'action', 'force', 'force_body', 'force_time', 'foot_load', 'foot_load_time')}
    calls, decisions = world.teacher_calls, world.decisions
    hidden, first_fall_tick, invalid = None, None, None
    def frame():
        arrays['time'].append(float(world.data.time-world.rollout_start))
        arrays['qpos'].append(world.data.qpos.copy())
        arrays['model_markers'].append(world.view.xpos[world.marker_ids].copy())
        for key, value in mechanics.sample(world).items():
            arrays[key].append(value)
    frame()
    tick = 0
    while should_continue(tick, first_fall_tick, horizon_ticks):
        raw = raw_input(world)
        with torch.inference_mode():
            command, hidden = actor.step(torch.from_numpy(raw)[None], hidden)
        action = command[0].cpu().numpy().copy()
        if action.shape != (700,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1.000001:
            invalid = dict(reason='actor_nonfinite_or_out_of_bounds', time=tick*DT)
            np.savez_compressed(folder/'invalid.npz', before=state(world.model, world.data), raw_x=raw, action=action)
            break
        expected_body, expected_force = world.force()
        try:
            _, applied = world.step(action)
        except InvalidPhysics as exc:
            invalid = dict(reason='native_numerical_guard', time=tick*DT, warnings=exc.warnings.tolist(),
                           after_physical_fall=world.first_failure is not None)
            np.savez_compressed(folder/'invalid.npz', before=exc.before, after=exc.after,
                                warnings=exc.warnings, raw_x=raw, action=action,
                                attempted_force=expected_force, attempted_force_body=expected_body)
            break
        np.testing.assert_array_equal(applied['force'], expected_force)
        if applied['body'] != expected_body:
            raise AssertionError('Applied force body differs from schedule')
        expected_load = np.zeros_like(world.data.xfrc_applied)
        expected_load[expected_body, :3] = expected_force
        np.testing.assert_array_equal(world.data.xfrc_applied, expected_load)
        np.testing.assert_array_equal(world.data.ctrl, applied['control'])
        arrays['action'].append(action)
        arrays['force'].append(applied['force'])
        arrays['force_body'].append(applied['body'])
        arrays['force_time'].append(applied['time']-world.rollout_start)
        arrays['foot_load'].append(foot_loads(world))
        arrays['foot_load_time'].append(float(world.data.time-world.rollout_start-world.model.opt.timestep))
        tick += 1
        frame()
        if first_fall_tick is None and world.first_failure is not None:
            first_fall_tick = tick
    if world.teacher_calls != calls:
        raise AssertionError('Teacher inference occurred during student review')
    values = {key: np.asarray(value) for key, value in arrays.items()}
    outcome = failure_outcome(world.first_failure, None if invalid is None else invalid['time'],
                              float(values['time'][-1]), horizon_ticks*DT)
    until = values['time'] <= outcome['time'] + 1e-8
    points = values['model_markers'][until, 0]
    velocity_error = np.linalg.norm(values['com_velocity'][until]-[1., 0., 0.], axis=1)
    elapsed = values['time'][until]
    mean_error = (float(np.trapezoid(velocity_error, elapsed)/elapsed[-1]) if elapsed[-1] > 0
                  else float(velocity_error[0]))
    impulses = values['force'].reshape(-1, 3).sum(0)*DT
    pulses = []
    for pulse in case['pulses']:
        active = (values['force_time'] >= pulse['start_tick']*DT-1e-8) & (values['force_time'] < (pulse['start_tick']+pulse['duration_ticks'])*DT-1e-8)
        pulses.append(dict(pulse=pulse, applied_ticks=int(np.sum(np.linalg.norm(values['force'].reshape(-1, 3)[active], axis=1) > 0)),
                           applied_impulse_Ns=(values['force'].reshape(-1, 3)[active].sum(0)*DT).tolist()))
    result = dict(completed=True, engineering=engineering, case=case, outcome=outcome, invalid=invalid,
                  first_failure_time=world.first_failure, decisions=world.decisions-decisions,
                  successful_decisions=tick, recorded_seconds=float(values['time'][-1]),
                  forward_progress_m=float(points[-1, 0]-points[0, 0]),
                  lateral_displacement_m=float(points[-1, 1]-points[0, 1]),
                  mean_com_velocity_error_m_s=mean_error, applied_impulse_Ns=impulses.tolist(), pulses=pulses,
                  foot_load_measurement_lag_seconds=float(world.model.opt.timestep),
                  mass_kg=mechanics.balance.mass, teacher_calls=world.teacher_calls-calls,
                  step_pose_writes=0, root_assistance=0, actor_reference_queries=0,
                  elapsed_seconds=time.monotonic()-started)
    np.savez_compressed(folder/'traces.npz', **values, marker_names=list(LANDMARKS),
                        final_integration_state=state(world.model, world.data))
    result['files'] = {p.name: digest(p) for p in folder.glob('*.npz')}
    write_json(folder/'metrics.json', result)
    return result
