"""Offline teacher targets only; never change the plant or a graph observation.

The first editor changes reference progression, not foot placement. The source
trajectory uses nearest-frame sampling: a smooth clock does not imply smooth
poses, dynamic feasibility, or successful braking.
"""
from dataclasses import dataclass

import numpy as np

from human_fly.free_teacher import reference_fields


@dataclass(frozen=True)
class SpeedTransition:
    rate: float = 1.
    onset: float = .2
    ramp: float = .3
    hold: float = .8

    def __post_init__(self):
        values = (self.rate, self.onset, self.ramp, self.hold)
        if (not np.isfinite(values).all() or not .5 <= self.rate <= 1.25
                or self.onset < 0 or self.ramp <= 0 or self.hold < 0):
            raise ValueError('Invalid bounded reference-speed transition')

    def time_offset(self, elapsed):
        """Integral of a smooth speed pulse; retain phase lag after recovery.

        Speed ramps to `rate`, holds, then returns to one. Resetting the final
        phase offset to zero would instead introduce a target-position jump.
        """
        elapsed = np.asarray(elapsed, dtype=float)
        if not np.isfinite(elapsed).all():
            raise ValueError('Nonfinite reference time')
        x = elapsed - self.onset

        def ramp_integral(t):
            u = np.clip(t / self.ramp, 0., 1.)
            return self.ramp * (u**3 - .5*u**4) + np.maximum(t-self.ramp, 0.)

        area = ramp_integral(x) - ramp_integral(x-self.ramp-self.hold)
        return (self.rate-1.) * area


def edited_reference_fields(base, time, initial_reference_time, trajectory_index,
                            origin_time, transition):
    """Use a single warped clock for all six poses and current relative targets."""
    if not np.isfinite([time, initial_reference_time, origin_time, base.dt]).all() or base.dt <= 0:
        raise ValueError('Invalid reference clock')
    if transition.rate == 1.:
        # Preserve even the original floating-point operation ordering.
        return reference_fields(base, time, initial_reference_time, trajectory_index)
    physical_times = time + base.dt + np.arange(6)*base.dt
    nominal_times = time + initial_reference_time + base.dt + np.arange(6)*base.dt
    times = nominal_times + transition.time_offset(physical_times-origin_time)
    poses, positions, _ = base.trajectory.query_batch(times, trajectory_index)
    relative = positions[0, base.key_body_ids] - positions[0, base.pelvis_id]
    return poses[0], poses[1:], relative


def edited_teacher_action(world, transition):
    """Privileged offline inference, with the existing physical sensing/frame.

    CycleFrame uses the nominal clock for both current and target coordinates.
    Its common translation must not become an extra effect of this experiment.
    No clock or reference is added to world.observe() or the student inputs.
    """
    import torch

    refs = edited_reference_fields(world.base, world.data.time,
        world.initial_reference, world.trajectory, world.origin_time, transition)
    raw = world.adapter.observe(world.data, world.measurement, *refs)
    framed, _, _ = world.frame.transform(raw, world.base,
        reference_time=float(world.data.time)+world.initial_reference+world.base.dt)
    with torch.inference_mode():
        action, _ = world.teacher.predict(world.normalization.normalize_obs(framed), deterministic=True)
    world.teacher_calls += 1
    return action
