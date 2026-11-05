"""Explicit observation-frame experiments for the cyclic reference tracker."""

import numpy as np


class CycleFrame:
    def __init__(self, base, keep_cycle=1):
        if keep_cycle < 0:
            raise ValueError("A nonnegative retained reference cycle is required")
        self.keep_cycle = keep_cycle
        _, parts = base._get_obs()
        self.slices = {}
        offset = 0
        for name, values in parts.items():
            self.slices[name] = slice(offset, offset + np.asarray(values).size)
            offset += np.asarray(values).size
        self.size = offset
        self.nq = base.model.nq
        for name in ("qpos", "qpos_ref"):
            span = self.slices[name]
            if span.stop - span.start != self.nq:
                raise ValueError("Unexpected observation layout")
        # These are the two horizontal slide coordinates in the pinned model.
        expected = {"pelvis_tz": 0, "pelvis_tx": 2}
        for name, address in expected.items():
            if base.model.joint(name).qposadr[0] != address:
                raise ValueError("Unexpected pelvis translation coordinates")

    def transform(self, observation, base, *, reference_time=None):
        if observation.shape != (self.size,):
            raise ValueError("Observation shape differs from the pinned schema")
        # Upstream reset uses the current phase; subsequent observations use
        # a reference one control interval ahead. Match that convention exactly.
        if reference_time is None:
            reference_time = base.init_time + base.data.time + (base.dt if base.data.time > 0 else 0.)
        trajectory = base.trajectory.trajectories[base.current_traj_index]
        removed = max(0, int(np.floor(reference_time / trajectory["terminate_time"])) - self.keep_cycle)
        translation = removed * trajectory["qpos_traj"][-1, [0, 2]]
        result = observation.copy()
        for name in ("qpos", "qpos_ref"):
            result[self.slices[name]][[0, 2]] -= translation
        future = result[self.slices["qpos_ref_future"]].reshape(-1, self.nq)
        future[:, [0, 2]] -= translation
        return result, np.asarray(translation), removed
