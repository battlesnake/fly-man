"""High-throughput Warp training backend with fused refresh and optional CUDA graph capture.

Eliminates redundant kinematics/COM recomputation and multiple host-device
synchronization barriers per 20 ms control interval while preserving exact
physics, observation, fall, and reward semantics of WarpTrainingBackend.
"""
import os
from pathlib import Path
import time
import torch

from human_fly.batched_mechanics import measurements
from human_fly.batched_task import boundaries, reward
from human_fly.warp_observations import physical_batch
from human_fly.warp_training_backend import WarpTrainingBackend, controls_from_actions


class WarpFastBackend(WarpTrainingBackend):
    def __init__(self, wp, mjw, model, data, *args, use_cuda_graph=False, pacer=None, substep_chunk=5, **kwargs):
        is_wsl = Path('/dev/dxg').exists() or 'microsoft' in os.uname().release.lower()
        if use_cuda_graph and is_wsl:
            raise ValueError('CUDA graph capture is forbidden on this WSL2/WDDM host (locks up desktop)')
        self._step_graph = None
        self._refresh_graph = None
        self._use_cuda_graph = bool(use_cuda_graph and not is_wsl)
        self.pacer = None
        self.roll_grace_mask = None
        self.substep_chunk = max(1, min(10, int(substep_chunk)))
        # Pre-load all lazy MuJoCo-Warp CUDA modules cleanly on a side-effect-free 1-substep probe
        # with synchronized pauses before enabling the runtime pacer.
        saved = {
            k: wp.to_torch(getattr(data, k)).clone()
            for k in ('time', 'qpos', 'qvel', 'act', 'qacc', 'qacc_warmstart', 'ctrl', 'xfrc_applied')
        }
        mjw.step(model, data)
        wp.synchronize()
        if is_wsl:
            time.sleep(0.015)
        mjw.fwd_position(model, data)
        mjw.fwd_velocity(model, data)
        mjw.subtree_vel(model, data)
        wp.synchronize()
        for k, v in saved.items():
            wp.to_torch(getattr(data, k)).copy_(v)
        wp.synchronize()
        if self._use_cuda_graph:
            with wp.ScopedCapture() as cap:
                for _ in range(10):
                    mjw.step(model, data)
                mjw.fwd_position(model, data)
                mjw.fwd_velocity(model, data)
                mjw.subtree_vel(model, data)
            self._step_graph = cap.graph
            for k, v in saved.items():
                wp.to_torch(getattr(data, k)).copy_(v)
            wp.synchronize()
        elif is_wsl:
            time.sleep(0.015)
        super().__init__(wp, mjw, model, data, *args, **kwargs)
        self.pacer = pacer
        if self.pacer is not None:
            self.pacer.mark_start()

    def _extract_obs_and_mechanics(self):
        d, wp = self.data, self.wp
        obs_vals = {
            k: wp.to_torch(getattr(d, k))
            for k in ('qpos', 'qvel', 'act', 'xpos', 'xmat', 'actuator_length', 'actuator_velocity')
        }
        raw = torch.cat((physical_batch(obs_vals, self.key_ids, self.pelvis), self.commands), dim=1)
        mech_vals = {
            k: wp.to_torch(getattr(d, k))
            for k in ('xpos', 'geom_xpos', 'subtree_com', 'subtree_linvel', 'subtree_angmom')
        }
        mech = measurements(mech_vals, **self.mechanical_args)
        return raw, mech

    def _refresh(self):
        d, wp, m = self.data, self.wp, self.model
        if self.pacer is not None:
            self.pacer.mark_start()
        self.mjw.fwd_position(m, d)
        self.mjw.fwd_velocity(m, d)
        self.mjw.subtree_vel(m, d)
        wp.synchronize()
        out = self._extract_obs_and_mechanics()
        if self.pacer is not None:
            self.pacer.sync_and_yield(substep=False)
        return out

    def _fall_sample(self, indices=None):
        fallen = super()._fall_sample(indices)
        if self.roll_grace_mask is not None:
            grace = self.roll_grace_mask
            if indices is not None:
                g_idx = indices[grace[indices]]
                if len(g_idx):
                    self.falls.fallen[g_idx] = False
                    self.falls.low_since[g_idx] = -1
            else:
                self.falls.fallen.masked_fill_(grace, False)
                self.falls.low_since.masked_fill_(grace, -1)
            fallen = fallen & (~grace)
        return fallen

    @torch.no_grad()
    def step(self, actions):
        self._check()
        try:
            if (actions.shape != self.controls.shape or actions.device != self.controls.device
                    or ((actions < -1.0) | (actions > 1.0)).any() or self.needs_reset.any()):
                raise ValueError('Invalid action or unreset episode boundary')
            if self.pacer is not None:
                self.pacer.mark_start()
            self._apply_forces()
            self.controls.copy_(controls_from_actions(actions).to(self.controls.dtype))
            previous_time = self.wp.to_torch(self.data.time).clone()
            self._sync_torch()

            if self._use_cuda_graph and self._step_graph is not None:
                self.wp.capture_launch(self._step_graph)
                self.attempted_substeps += 10 * self.data.nworld
                self.completed_substeps += 10 * self.data.nworld
                self.wp.synchronize()
            else:
                # Split 10 physics substeps into short WDDM-preemptible micro-bursts (<1.5 ms each)
                done_sub = 0
                while done_sub < 10:
                    k = min(self.substep_chunk, 10 - done_sub)
                    for _ in range(k):
                        self.mjw.step(self.model, self.data)
                    done_sub += k
                    self.attempted_substeps += k * self.data.nworld
                    self.completed_substeps += k * self.data.nworld
                    if done_sub < 10 and self.pacer is not None:
                        self.pacer.sync_and_yield(substep=True)

                self.mjw.fwd_position(self.model, self.data)
                self.mjw.fwd_velocity(self.model, self.data)
                self.mjw.subtree_vel(self.model, self.data)
                if self.pacer is not None:
                    self.pacer.sync_and_yield(substep=True)
                else:
                    self.wp.synchronize()

            d, wp = self.data, self.wp
            clock = wp.to_torch(d.time)
            qpos, qvel, qacc, act = (wp.to_torch(getattr(d, k)) for k in ('qpos', 'qvel', 'qacc', 'act'))
            # Fused single GPU boolean reduction instead of 8 host-blocking .any()/.all() syncs
            bad = (
                wp.to_torch(d.overflow).any()
                | (~torch.isfinite(clock).all())
                | ((clock - previous_time - 0.02).abs() > 0.002).any()
                | (~torch.isfinite(qpos).all())
                | (~torch.isfinite(qvel).all())
                | (~torch.isfinite(qacc).all())
                | (~torch.isfinite(act).all())
                | (qvel.abs() > 500.0).any()
            )
            if bool(bad.item()):
                raise RuntimeError('WarpFastBackend physical guard triggered (overflow, clock, NaN, or |qvel|>500)')

            self.ticks += 1
            self.observation, self.mechanics = self._extract_obs_and_mechanics()
            fallen = self._fall_sample()
            if self.roll_grace_mask is not None:
                fallen = fallen & (~self.roll_grace_mask)
            term, trunc = boundaries(fallen, self.ticks, self.horizons)
            values, self.reward_terms = reward(self.mechanics, self.controls, self.commands[:, 12:14], fallen)
            self.needs_reset = term | trunc
            if self.pacer is not None:
                self.pacer.sync_and_yield(substep=False)
            return self.observation, values, term, trunc
        except BaseException:
            self.failed = True
            raise
