"""Declared current-body task objective; no trajectory or teacher inputs."""
import numpy as np

VERSION = 'native-command-task-v1'


def command(velocity):
    velocity = np.asarray(velocity, dtype=np.float32)
    if velocity.shape != (2,) or not np.isfinite(velocity).all() or np.linalg.norm(velocity) > 2:
        raise ValueError('Expected a finite horizontal velocity command of at most 2 m/s')
    result = np.zeros(15, dtype=np.float32)
    result[0] = 1.  # Existing walk_forward intent; no reference phase/rate change.
    result[12:14] = velocity
    return result


def boundaries(fallen, tick, horizon_ticks):
    if not isinstance(fallen, (bool, np.bool_)) or not 1 <= tick <= horizon_ticks:
        raise ValueError('Invalid physical transition boundary')
    terminal = bool(fallen)
    return terminal, bool(tick == horizon_ticks and not terminal)


def reward(mechanics, controls, velocity, fallen):
    """20 ms reward hypothesis; same physical scales as the earlier centroidal task.

Pose reward and action-rate cost are absent. The latter would introduce previous
command dependence beyond this version's observation. No individual limb-L cost.
"""
    goal = command(velocity)[12:14].astype(np.float64)
    v = np.asarray(mechanics['com_velocity'], dtype=np.float64)
    angular = np.asarray(mechanics['angular_momentum'], dtype=np.float64)
    controls = np.asarray(controls, dtype=np.float64)
    upright, height = float(mechanics['upright']), float(mechanics['pelvis_height'])
    if (v.shape != (3,) or angular.shape != (3,) or controls.shape != (700,)
            or not np.isfinite(np.r_[v, angular, controls, upright, height]).all()
            or np.any((controls < 0) | (controls > 1)) or not isinstance(fallen, (bool, np.bool_))):
        raise ValueError('Nonfinite or malformed physical task measurement')
    scaled = np.abs((v[:2]-goal)/.5)
    huber = np.where(scaled <= 1, .5*scaled**2, scaled-.5).sum()
    terms = dict(alive=-10. if fallen else .2,
        velocity=.8-.4*float(min(huber, 10.)),
        upright=.3*float(np.clip(upright, 0., 1.)),
        height=.2*float(np.clip((height-.5)/.4, 0., 1.)),
        effort=-.005*float(np.mean(controls**2)),
        excess_net_angular_momentum=-.04*float(min(25., max(np.linalg.norm(angular)/10.-1., 0.)**2)))
    return float(sum(terms.values())), terms
