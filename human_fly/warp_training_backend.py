"""Training extension of the resident Warp task backend (GPU night plan P2).

Adds, without changing the qualified calm backend:
- raw student observations: the 2,289 physical features (`physical_batch`, the
  same as native `free_mocap.physical_state`) followed by the 15-entry command,
  i.e. exactly the 2,304 inputs `common_native_review.raw_input` gives a
  CommonStudent, with no normalisation or clipping;
- the environment's action transform: student actions in [-1, 1] become muscle
  controls sigmoid(5 (a - 0.5)), as msgym's MuscleNormWrapper does natively;
- per-world external force schedules, applied exactly as the native review world
  does: before each 20 ms decision, xfrc_applied is zeroed and the scheduled
  world-frame force is placed on the scheduled body for that decision's tick;
  schedules are replaced for every reset world through `choose_schedules`;
- optional synchronisation once per decision instead of after every substep
  (the substep counters then advance per decision).
"""
import torch

from human_fly.warp_observations import physical_batch
from human_fly.warp_task_backend import WarpTaskBackend


def controls_from_actions(actions):
    """msgym MuscleNormWrapper: [-1, 1] actions -> [0, 1] excitations."""
    return torch.sigmoid(5.*(actions-.5))


class WarpTrainingBackend(WarpTaskBackend):
    def __init__(self, *args, force, force_body, choose_schedules, sync_substeps=False, **kwargs):
        self.sync_substeps = sync_substeps
        self.choose_schedules = choose_schedules
        self.force, self.force_body = force.clone(), force_body.clone()
        super().__init__(*args, **kwargs)
        n = self.data.nworld
        if (self.force.shape[:1] != (n,) or self.force.ndim != 3 or self.force.shape[2] != 3
                or self.force_body.shape != self.force.shape[:2] or self.force_body.dtype != torch.int64
                or self.force.device != self.ticks.device or not torch.isfinite(self.force).all()):
            raise ValueError('Invalid force schedule batch')
        self.xfrc = self.wp.to_torch(self.data.xfrc_applied)
        self.rows = torch.arange(n, device=self.ticks.device)

    def _refresh(self):
        # Raw 2,304-entry student input: physical features + command.
        d, wp = self.data, self.wp
        # Same cache refresh as warp_observations.refreshed_warp_batch.
        self.mjw.fwd_position(self.model, d)
        self.mjw.fwd_velocity(self.model, d)
        wp.synchronize()
        values = {k: wp.to_torch(getattr(d, k)) for k in ('qpos', 'qvel', 'act', 'xpos', 'xmat',
                                                          'actuator_length', 'actuator_velocity')}
        raw = torch.cat((physical_batch(values, self.key_ids, self.pelvis), self.commands), dim=1)
        self._sync_torch()
        from human_fly.batched_mechanics import refreshed_warp_measurements
        mechanics = refreshed_warp_measurements(wp, self.mjw, self.model, d, **self.mechanical_args)
        return raw, mechanics

    def _apply_forces(self):
        tick = self.ticks.clamp_max(self.force.shape[1]-1)
        inside = self.ticks < self.force.shape[1]
        force = self.force[self.rows, tick]*inside[:, None]
        body = self.force_body[self.rows, tick]
        self.xfrc.zero_()
        self.xfrc[self.rows, body, :3] = force.to(self.xfrc.dtype)

    @torch.no_grad()
    def step(self, actions):
        """`actions` are student actions in [-1, 1] (700 muscles)."""
        self._check()
        try:
            if (actions.shape != self.controls.shape or not torch.isfinite(actions).all()
                    or ((actions < -1)|(actions > 1)).any() or self.needs_reset.any()):
                raise ValueError('Invalid action or unreset episode boundary')
            self._apply_forces()
            controls = controls_from_actions(actions).to(self.controls.dtype)
            if self.sync_substeps:
                return super().step(controls)
            self.controls.copy_(controls)
            previous_time = self.wp.to_torch(self.data.time).clone()
            self._sync_torch()
            for _ in range(10):
                self.mjw.step(self.model, self.data)
            self.wp.synchronize()
            self.attempted_substeps += 10*self.data.nworld
            self.completed_substeps += 10*self.data.nworld
            return self._finish(previous_time)
        except BaseException:
            self.failed = True
            raise

    def _finish(self, previous_time):
        from human_fly.batched_task import reward, boundaries
        if self.wp.to_torch(self.data.overflow).any():
            raise RuntimeError('Warp capacity overflow')
        clock = self.wp.to_torch(self.data.time)
        if not torch.isfinite(clock).all() or ((clock-previous_time-.02).abs() > .002).any():
            raise RuntimeError('Incorrect physical clock advance')
        for name in ('qpos', 'qvel', 'qacc', 'act'):
            if not torch.isfinite(self.wp.to_torch(getattr(self.data, name))).all():
                raise RuntimeError('Nonfinite physical state: '+name)
        if (self.wp.to_torch(self.data.qvel).abs() > 500).any():
            raise RuntimeError('Excessive physical velocity')
        self.ticks += 1
        self.observation, self.mechanics = self._refresh()
        fallen = self._fall_sample()
        term, trunc = boundaries(fallen, self.ticks, self.horizons)
        values, self.reward_terms = reward(self.mechanics, self.controls, self.commands[:, 12:14], fallen)
        self.needs_reset = term | trunc
        return self.observation, values, term, trunc

    @torch.no_grad()
    def reset(self, indices):
        result = super().reset(indices)
        force, body = self.choose_schedules(indices.clone())
        self.force[indices], self.force_body[indices] = force.to(self.force.dtype), body
        return result
