"""Offline muscle-search screen, not a learned or deployed motor controller."""
import numpy as np

DT = .02
HORIZON = 3.2
KNOTS = np.array([0., .25, .75, 1.25, 1.6])
JOINTS = tuple(f'{joint}_{side}' for side in ('r', 'l') for joint in
               ('hip_flexion', 'hip_adduction', 'knee_angle', 'ankle_angle', 'subtalar_angle')) + (
                   'L5_S1_FE', 'L5_S1_LB', 'shoulder_elv_r', 'shoulder_elv_l')
SHAPE = (3, len(JOINTS))


def offset(plan, basis, elapsed):
    plan, basis = np.asarray(plan), np.asarray(basis)
    if plan.shape != SHAPE or basis.shape != (138, len(JOINTS)):
        raise ValueError('Wrong declared primitive plan or basis shape')
    if not np.isfinite(plan).all() or not np.isfinite(basis).all() or np.max(np.abs(plan)) > .18000001:
        raise ValueError('Invalid primitive plan')
    if not np.isfinite(elapsed):
        raise ValueError('Invalid time')
    if elapsed <= 0 or elapsed >= KNOTS[-1]:
        return np.zeros(138)
    i = np.searchsorted(KNOTS, elapsed, side='right')-1
    padded = np.vstack([np.zeros(len(JOINTS)), plan, np.zeros(len(JOINTS))])
    a = (elapsed-KNOTS[i])/(KNOTS[i+1]-KNOTS[i])
    return np.clip(basis @ ((1-a)*padded[i]+a*padded[i+1]), -.22, .22)


def apply_offset(teacher, delta, mapping):
    teacher, delta, mapping = np.asarray(teacher), np.asarray(delta), np.asarray(mapping)
    if teacher.shape != (700,) or delta.shape != (138,) or mapping.shape != (700,):
        raise ValueError('Wrong muscle command mapping')
    if not np.isfinite(teacher).all() or not np.isfinite(delta).all() or np.max(np.abs(teacher)) > 1.000001:
        raise ValueError('Nonfinite or invalid teacher command')
    if np.any(mapping < 0) or np.any(mapping >= 138):
        raise ValueError('Out of range muscle group')
    if not np.any(delta):
        return teacher.copy()  # Exact native zero-plan parity, including dtype.
    return np.clip(teacher + delta[mapping].astype(teacher.dtype), -1., 1.)


def landings(values, side, end=1.6):
    """Censored initial support; unload + clearance + 100 ms actual solver load.

    Solver loads at t-.002 and aligned physical samples at t remain distinct.
    Events are associated with the next recorded physical frame, never claimed
    as exact geometric touchdown. One airborne-to-loaded event per excursion.
    """
    load = np.asarray(values['foot_load'])[:, side]
    times = np.asarray(values['time'])[1:]
    gaps = np.asarray(values['toe_heel_clearance'])[1:, side].min(axis=1)
    feet, com = np.asarray(values['foot_positions'])[1:, side], np.asarray(values['com'])[1:]
    unloaded, airborne, loaded, events = 0, False, 0, []
    for i, (t, force, gap) in enumerate(zip(times, load, gaps)):
        if t > end + 1e-9:
            break
        if force < 30.:
            unloaded += 1
            if unloaded >= 3 and gap >= .01:
                airborne = True
            loaded = 0
        elif force >= 60. and airborne:
            loaded += 1
            if loaded == 5:
                start = i-4
                position = feet[start:i+1].mean(0)
                events.append(dict(side=side, time=float(times[start]),
                    confirmed_time=float(t), lateral_support=float((feet[start:i+1, 1]-com[start:i+1, 1]).mean()),
                    position=position.tolist()))
                airborne, unloaded, loaded = False, 0, 0
        else:
            unloaded, loaded = 0, 0
    return events


def metrics(values, result):
    times = np.asarray(values['time'])
    tail = (times >= 2.2-1e-8) & (times <= HORIZON+1e-8)
    active = (times >= .4-1e-8) & (times <= 1.4+1e-8)
    velocity = np.asarray(values['com_velocity'])
    complete = times[-1] >= HORIZON-1e-8
    stable = (complete and result['first_failure_time'] is None and result['invalid'] is None
              and result['teacher_chart_error'] is None and tail.any()
              and np.min(np.asarray(values['pelvis_height'])[tail]) >= .65
              and np.min(np.asarray(values['upright'])[tail]) >= .8
              and np.linalg.norm(velocity[tail, :2].mean(0)-[1., 0.]) <= .35
              and np.max(np.linalg.norm(np.asarray(values['angular_momentum'])[tail], axis=1)) <= 20.)
    return dict(stable_tail=bool(stable), complete=bool(complete),
        active_vx=float(velocity[active, 0].mean()) if active.any() else None,
        final_com_y=float(np.asarray(values['com'])[-1, 1]),
        tail_vx=float(velocity[tail, 0].mean()) if tail.any() else None,
        tail_min_height=float(np.asarray(values['pelvis_height'])[tail].min()) if tail.any() else None,
        landings=[landings(values, s) for s in (0, 1)])


def evaluate(task, measured, baseline, side):
    """Frozen acquisition criteria, not recovery or held-out admission gates."""
    if task not in ('lateral', 'brake'):
        raise ValueError('Unknown primitive')
    events = measured['landings'][side]
    base_events = baseline['landings'][side]
    if not base_events:
        raise ValueError('Baseline must have a qualified loading event')
    event = events[0] if events else None
    lateral = None if event is None else event['lateral_support']-base_events[0]['lateral_support']
    shift = measured['final_com_y']-baseline['final_com_y']
    reduction = None if measured['active_vx'] is None else baseline['active_vx']-measured['active_vx']
    stable = measured['stable_tail']
    if task == 'lateral':
        success = stable and lateral is not None and lateral >= .06 and shift >= .04
        error = ((.08-(lateral if lateral is not None else -.1))/.08)**2 + ((.08-shift)/.08)**2
    else:
        success = stable and event is not None and reduction is not None and reduction >= .2 and .4 <= measured['active_vx'] <= .8
        error = 10. if measured['active_vx'] is None else ((measured['active_vx']-.65)/.25)**2
        error += 0. if event is not None else 10.
    # A falling or numerically invalid candidate never outranks any stable one.
    score = (100. if stable else -100.) - min(90., float(error))
    return dict(passed=bool(success), score=score, lateral_support_change_m=lateral,
                final_lateral_com_change_m=shift, active_speed_reduction_m_s=reduction)


class PrimitiveCEM:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.mean, self.std = np.zeros(SHAPE), np.full(SHAPE, .055)

    def propose(self):
        # No reevaluation of a zero baseline or an existing elite.
        return np.clip(self.rng.normal(self.mean, self.std, size=(12, *SHAPE)), -.18, .18)

    def update(self, plans, scores):
        if np.asarray(scores).shape != (12,) or not np.isfinite(scores).all():
            raise ValueError('Twelve finite search outcomes required')
        elite = plans[np.argsort(scores, kind='stable')[-4:]]
        self.mean = .5*self.mean + .5*elite.mean(0)
        self.std = np.maximum(.015, .5*self.std + .5*elite.std(0))
