"""Resident calm task backend for bounded collector engineering, not admission.

Consumes700 actual muscle excitations in[0,1]. Policy/group transformations belong
outside this backend. Fixed commands and caller-selected resident reset templates;
perturbations, reference rewards, checkpoint/RNG restore and PPO are not supplied.
Every failed/partially advanced call latches refusal, with attempted/completed
physical substep counters. The caller must preserve and audit failures.
"""
import torch

from human_fly.batched_falls import BatchedFalls
from human_fly.batched_task import reward, boundaries
from human_fly.warp_observations import refreshed_warp_batch
from human_fly.batched_mechanics import refreshed_warp_measurements


class WarpTaskBackend:
    def __init__(self, wp, mjw, model, data, bank, *, key_ids, pelvis, upper,
                 floor, fall_geoms, mass, mean, variance, commands, horizons,
                 choose_templates):
        self.wp,self.mjw,self.model,self.data,self.bank = wp,mjw,model,data,bank
        self.key_ids,self.pelvis = key_ids,pelvis
        self.mechanical_args = dict(pelvis=pelvis,upper=upper,floor=floor,mass=mass)
        self.mean,self.variance,self.commands = mean.clone(),variance.clone(),commands.clone()
        self.horizons = horizons.clone()
        self.choose_templates = choose_templates
        n,device = data.nworld,commands.device
        if (commands.shape != (n,15) or horizons.shape != (n,) or horizons.dtype != torch.int64
                or horizons.device != device or ((horizons < 1)|(horizons > 1500)).any()
                or not torch.isfinite(commands).all()):
            raise ValueError('Invalid fixed command/horizon batch')
        self.ticks = torch.zeros(n,device=device,dtype=torch.int64)
        self.needs_reset = torch.zeros(n,device=device,dtype=torch.bool)
        self.falls = BatchedFalls(n,device,floor=floor,fall_geoms=fall_geoms)
        self.failed = False
        self.attempted_substeps = self.completed_substeps = 0
        self.wp.synchronize()
        if not torch.allclose(wp.to_torch(model.opt.timestep),
                              torch.full_like(wp.to_torch(model.opt.timestep),.002),rtol=0,atol=1e-10):
            raise ValueError('Require the2ms physics timestep')
        self.controls = wp.to_torch(data.ctrl)
        if self.controls.shape != (n,700) or self.controls.device != device:
            raise ValueError('Wrong muscle control layout')
        # This first adapter explicitly supports calm engineering only.
        if wp.to_torch(data.xfrc_applied).any() or wp.to_torch(data.qfrc_applied).any():
            raise ValueError('Undeclared external forces')
        self.observation,self.mechanics = self._refresh()
        if self._fall_sample().any():
            raise ValueError('Initially fallen template')

    def _sync_torch(self):
        if self.commands.device.type == 'cuda':
            torch.cuda.synchronize(self.commands.device)

    def _refresh(self):
        # Both return detached tensor storage; physical integration state stays put.
        obs = refreshed_warp_batch(self.wp,self.mjw,self.model,self.data,self.key_ids,
            self.pelvis,self.mean,self.variance,self.commands)
        self._sync_torch()  # Finish reading geometry before Warp rewrites caches.
        mechanics = refreshed_warp_measurements(self.wp,self.mjw,self.model,self.data,
            **self.mechanical_args)
        return obs,mechanics

    def _fall_sample(self, indices=None):
        d,wp = self.data,self.wp
        return self.falls.sample(wp.to_torch(d.xpos)[:,self.pelvis,2],
            self.mechanics['upright'],self.ticks,wp.to_torch(d.contact.worldid),
            wp.to_torch(d.contact.geom),int(wp.to_torch(d.nacon)[0]),indices)

    def _check(self):
        if self.failed:
            raise RuntimeError('Backend failed previously; audit before reuse')

    @torch.no_grad()
    def step(self, controls):
        self._check()
        try:
            if (controls.shape != self.controls.shape or controls.dtype != self.controls.dtype
                    or controls.device != self.controls.device or not torch.isfinite(controls).all()
                    or ((controls < 0)|(controls > 1)).any() or self.needs_reset.any()):
                raise ValueError('Invalid action or unreset episode boundary')
            self.controls.copy_(controls)
            previous_time = self.wp.to_torch(self.data.time).clone()
            self._sync_torch()
            for _ in range(10):
                self.attempted_substeps += self.data.nworld
                self.mjw.step(self.model,self.data)
                # Synchronize each substep so partial-work counts are honest.
                self.wp.synchronize()
                self.completed_substeps += self.data.nworld
            if self.wp.to_torch(self.data.overflow).any():
                raise RuntimeError('Warp capacity overflow')
            clock = self.wp.to_torch(self.data.time)
            if not torch.isfinite(clock).all() or ((clock-previous_time-.02).abs() > .002).any():
                raise RuntimeError('Incorrect physical clock advance')
            for name in ('qpos','qvel','qacc','act'):
                if not torch.isfinite(self.wp.to_torch(getattr(self.data,name))).all():
                    raise RuntimeError('Nonfinite physical state: '+name)
            if (self.wp.to_torch(self.data.qvel).abs() > 500).any():
                raise RuntimeError('Excessive physical velocity')
            self.ticks += 1
            self.observation,self.mechanics = self._refresh()
            fallen = self._fall_sample()
            term,trunc = boundaries(fallen,self.ticks,self.horizons)
            values,self.reward_terms = reward(self.mechanics,self.controls,self.commands[:,12:14],fallen)
            self.needs_reset = term | trunc
            return self.observation,values,term,trunc
        except BaseException:
            self.failed = True
            raise

    @torch.no_grad()
    def reset(self, indices):
        self._check()
        try:
            if (indices.ndim != 1 or indices.dtype != torch.int64
                    or indices.device != self.ticks.device or len(indices) == 0
                    or (indices < 0).any() or (indices >= len(self.ticks)).any()
                    or len(indices.unique()) != len(indices) or not self.needs_reset[indices].all()):
                raise ValueError('Invalid selective reset request')
            choices = self.choose_templates(indices.clone())
            self.bank.reset(indices,choices)
            self.ticks[indices] = 0
            self.falls.reset(indices)
            self.observation,self.mechanics = self._refresh()
            init_fallen = self._fall_sample(indices)
            grace = getattr(self, 'roll_grace_mask', None)
            if grace is not None:
                init_fallen = init_fallen & (~grace)
            if init_fallen[indices].any():
                raise ValueError('Reset selected an initially fallen template')
            self.needs_reset[indices] = False
            return self.observation[indices].clone()
        except BaseException:
            self.failed = True
            raise
