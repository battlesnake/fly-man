"""Matched privileged-teacher recorder; never a phase-free graph actor or data bank."""
import time
from pathlib import Path
import numpy as np
from human_fly.common_native_review import ReviewWorld, Mechanics, raw_input
from human_fly.common_evaluation import DT, HORIZON, should_continue, failure_outcome
from human_fly.free_teacher import ScalarChartError
from human_fly.mocap_learning import InvalidPhysics
from human_fly.retarget import LANDMARKS
from human_fly.sequence_bank import digest, write_json, foot_loads
from human_fly.teacher_distillation import TeacherWorld, state

class TeacherReviewWorld(ReviewWorld):
    teacher_action = TeacherWorld.teacher_action


def teacher_command(world, last_action, first_fall_tick, elapsed):
    """Only an already-observed fall permits a held command for its aftermath."""
    try:
        return np.asarray(world.teacher_action()).copy(), None, False
    except ScalarChartError as error:
        event = dict(time=elapsed, message=str(error), after_physical_fall=first_fall_tick is not None)
        if first_fall_tick is None or last_action is None:
            return None, event, False
        return last_action.copy(), event, True


def teacher_outcome(fall, invalid, chart, observed, horizon):
    outcome = failure_outcome(fall, min([x['time'] for x in (invalid, chart) if x is not None], default=None), observed, horizon)
    if outcome['reason']=='invalid' and chart is not None and chart['time']==outcome['time'] and (invalid is None or chart['time']<invalid['time']):
        outcome['reason']='teacher_chart'
    return outcome


def record_teacher_case(world, case, folder, *, horizon_ticks=HORIZON, engineering=False):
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
    first_fall_tick, invalid = None, None
    chart_event, last_action, held_ticks = None, None, 0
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
        action, event, held = teacher_command(world, last_action, first_fall_tick, tick*DT)
        if event is not None and chart_event is None:
            chart_event = event
        if action is None:
            break
        held_ticks += int(held)
        if action.shape != (700,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1.000001:
            invalid = dict(reason='teacher_nonfinite_or_out_of_bounds', time=tick*DT)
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
        last_action = action.copy()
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
    if not 0 <= world.teacher_calls-calls <= tick+1:
        raise AssertionError('Teacher call counter exceeds attempted control intervals')
    values = {key: np.asarray(value) for key, value in arrays.items()}
    outcome = teacher_outcome(world.first_failure, invalid, chart_event,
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
                  step_pose_writes=0, root_assistance=0, actor_calls=0, optimizer_updates=0,
                  privileged_teacher=True, fitting_rows=0, teacher_chart_error=chart_event,
                  post_fall_held_ticks=held_ticks,
                  elapsed_seconds=time.monotonic()-started)
    np.savez_compressed(folder/'traces.npz', **values, marker_names=list(LANDMARKS),
                        final_integration_state=state(world.model, world.data))
    result['files'] = {p.name: digest(p) for p in folder.glob('*.npz')}
    write_json(folder/'metrics.json', result)
    return result
