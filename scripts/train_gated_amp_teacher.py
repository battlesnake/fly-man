"""Gated 37-DOF Agile AMP Recovery Teacher on top of frozen 73/80 `skill-v3` FlyWire walking.

Combines:
1. Frozen `73/80 skill-v3` FlyWire student on all clean unperturbed walking ticks (`~in_rec`),
   preserving ~32m forward gait and baseline calm/wind/lateral/back behavior bit-for-bit.
2. Gated hysteresis takeover (`trigger_now` -> 30 clean ticks -> 10-tick linear blend back to
   `skill-v3`, always advancing `causal_delta_v1` temporal state on every tick).
3. Underdamped agile 37-DOF PD + `MuscleMapper` excitation solver + AMP LSGAN style
   discriminator trained on 24 retargeted athletic recovery clips (`omni_clip_bank.npz`) and
   crisp walking (`teacher_walk380.npz`), with explicit anti-foot-drag penalty and zero static
   arm-spread reward hack.
"""
from __future__ import annotations

import os
import sys

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
if __name__ == '__main__' and '--device' in sys.argv and os.path.exists('/usr/lib/wsl/lib'):
    _di = sys.argv.index('--device')
    if _di + 1 < len(sys.argv) and sys.argv[_di + 1].startswith('cuda'):
        _ld = os.environ.get('LD_LIBRARY_PATH', '')
        if _ld.split(':')[0] != '/usr/lib/wsl/lib':
            _env = dict(os.environ)
            _env['LD_LIBRARY_PATH'] = '/usr/lib/wsl/lib' + (f':{_ld}' if _ld else '')
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.train_gated_amp_teacher', *sys.argv[1:]], _env)

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from human_fly.muscle_mapper import (
    MuscleMapper,
    SkeletonStructure,
    extract_cpu_moment,
    extract_skeleton_structure,
    extract_warp_moment,
)
from scripts.train_hier_omni_teacher import (
    ACT_DIM,
    OBS_DIM,
    LatticeActor,
    LatticeValueNet,
    RunningObsNorm,
    actions_to_qdes,
    build_default_pose_and_spans,
    compute_hier_obs,
    ppo_lattice_update,
    qdes_to_actions,
)
from scripts.train_standalone_teacher import (
    StandaloneCaseSim,
    _build_heavy_showcase_cases,
    _schedule_aux_v3,
    parse_mix_v3,
)

AMP_FEAT_DIM = 109
AMP_PAIR_DIM = 2 * AMP_FEAT_DIM


def compute_gate_signals(obs_2314: torch.Tensor, *, settle_clean: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(trigger_now, clean_now)` boolean masks from raw 2314-D observations."""
    raw = obs_2314[..., :2304]
    frc = obs_2314[..., 2304:2307]
    imp = obs_2314[..., 2307:2310]
    boh = obs_2314[..., 2310:2314]

    f_xy = torch.linalg.vector_norm(frc[..., :2], dim=-1)
    imp_xy = torch.linalg.vector_norm(imp[..., :2], dim=-1)

    hn = torch.hypot(raw[..., 1], raw[..., 3]).clamp_min(1e-6)
    c_h = raw[..., 1] / hn
    s_h = raw[..., 3] / hn
    vx, vy_w = raw[..., 86], raw[..., 87]
    v_fwd = c_h * vx + s_h * vy_w
    v_lat = -s_h * vx + c_h * vy_w
    w_yaw = raw[..., 91]
    pz = raw[..., 0]
    up_r = raw[..., 6]

    arm_hit = ((boh[..., 1] > 0.5) | (boh[..., 2] > 0.5)) & ((f_xy >= 115.0) | (imp_xy >= 22.0))
    head_hit = boh[..., 3] > 0.5

    trigger_now = (
        (f_xy >= 145.0)
        | (imp_xy >= 42.0)
        | head_hit
        | arm_hit
        | (v_fwd < 0.25)
        | (v_lat.abs() > 1.25)
        | (up_r < 0.93)
        | (c_h < 0.88)
        | (s_h.abs() > 0.44)
        | (w_yaw.abs() > 4.2)
        | (pz < 0.80)
    )
    clean_now = (
        (f_xy < 25.0)
        & (imp_xy < 8.0)
        & (v_fwd > 0.45)
        & (v_lat.abs() < 0.90)
        & (up_r > 0.955)
        & (c_h > 0.92)
        & (s_h.abs() < 0.34)
        & (w_yaw.abs() < 2.8)
        & (pz > 0.83)
    )
    if settle_clean:
        st_l = -s_h * raw[..., 2271] + c_h * raw[..., 2272]
        hd_f = c_h * raw[..., 2274] + s_h * raw[..., 2275]
        hd_l = -s_h * raw[..., 2274] + c_h * raw[..., 2275]
        hd_z = raw[..., 2276]
        trigger_now = trigger_now | (
            (hd_l.abs() > 0.064)
            | (st_l.abs() > 0.066)
            | (hd_f > 0.060)
            | (hd_f < -0.155)
            | (hd_z < 0.472)
        )
        clean_now = clean_now & (
            (pz > 0.855)
            & (v_fwd < 1.45)
            & (hd_f > -0.140)
            & (hd_f < 0.045)
            & (hd_l.abs() < 0.058)
            & (hd_z > 0.490)
        )
    return trigger_now, clean_now


class AMPDiscriminator(nn.Module):
    """LSGAN motion-prior discriminator over `(phi_t, phi_{t+1})` (`218`-D)."""

    def __init__(self, feat_dim: int = AMP_FEAT_DIM):
        super().__init__()
        self.feat_dim = int(feat_dim)
        pair_dim = 2 * self.feat_dim
        self.register_buffer('amp_mean', torch.zeros(self.feat_dim, dtype=torch.float32))
        self.register_buffer('amp_std', torch.ones(self.feat_dim, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(pair_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    @torch.no_grad()
    def fit_normalizer(self, phi_samples: torch.Tensor) -> None:
        self.amp_mean.copy_(phi_samples.float().mean(dim=0))
        self.amp_std.copy_(phi_samples.float().std(dim=0, unbiased=False).clamp_min(1e-2))

    def encode_pair(self, phi_curr: torch.Tensor, phi_next: torch.Tensor) -> torch.Tensor:
        nc = ((phi_curr.float() - self.amp_mean) / self.amp_std).clamp(-8.0, 8.0)
        nn_ = ((phi_next.float() - self.amp_mean) / self.amp_std).clamp(-8.0, 8.0)
        return torch.cat((nc, nn_), dim=-1)

    def forward(self, pair_feat: torch.Tensor) -> torch.Tensor:
        return self.net(pair_feat).squeeze(-1)

    @torch.no_grad()
    def style_reward(self, phi_curr: torch.Tensor, phi_next: torch.Tensor) -> torch.Tensor:
        logits = self.forward(self.encode_pair(phi_curr, phi_next))
        return (1.0 - 0.25 * (logits - 1.0).square()).clamp(0.0, 1.0)


class AMPReplayRing:
    """Fixed-capacity GPU ring buffer storing `(phi_t, phi_{t+1})` recovery transitions."""

    def __init__(self, capacity: int, feat_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.feat_dim = int(feat_dim)
        self.device = device
        self.phi_c = torch.empty((capacity, feat_dim), dtype=torch.float16, device=device)
        self.phi_n = torch.empty((capacity, feat_dim), dtype=torch.float16, device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add_batch(self, phi_curr: torch.Tensor, phi_next: torch.Tensor) -> None:
        n = len(phi_curr)
        if n == 0:
            return
        if n >= self.capacity:
            self.phi_c.copy_(phi_curr[-self.capacity:].half())
            self.phi_n.copy_(phi_next[-self.capacity:].half())
            self.ptr = 0
            self.size = self.capacity
            return
        if self.ptr + n <= self.capacity:
            sl = slice(self.ptr, self.ptr + n)
            self.phi_c[sl].copy_(phi_curr.half())
            self.phi_n[sl].copy_(phi_next.half())
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.phi_c[self.ptr:].copy_(phi_curr[:first].half())
            self.phi_n[self.ptr:].copy_(phi_next[:first].half())
            self.phi_c[:rem].copy_(phi_curr[first:].half())
            self.phi_n[:rem].copy_(phi_next[first:].half())
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.phi_c[idx].float(), self.phi_n[idx].float()


def update_amp_discriminator(
    disc: AMPDiscriminator,
    opt: torch.optim.Optimizer,
    real_c: torch.Tensor,
    real_n: torch.Tensor,
    fake_ring: AMPReplayRing,
    *,
    steps: int = 8,
    batch_size: int = 512,
    r1_coef: float = 5.0,
) -> dict[str, float]:
    """Run LSGAN + R1 gradient-penalty discriminator updates."""
    if fake_ring.size < max(64, batch_size // 4):
        return dict(amp_loss=0.0, amp_d_real=0.0, amp_d_fake=0.0)

    disc.train()
    loss_sum, dr_sum, df_sum = 0.0, 0.0, 0.0
    n_real = len(real_c)
    bsz_f = min(batch_size, fake_ring.size)
    bsz_r = min(batch_size, n_real)

    for _ in range(steps):
        ri = torch.randint(0, n_real, (bsz_r,), device=real_c.device)
        x_real = (
            disc.encode_pair(real_c[ri], real_n[ri]).detach()
            + 0.08 * torch.randn((bsz_r, 2 * disc.feat_dim), device=real_c.device)
        ).requires_grad_(True)
        fc, fn = fake_ring.sample(bsz_f)
        x_fake = (
            disc.encode_pair(fc, fn).detach()
            + 0.08 * torch.randn((bsz_f, 2 * disc.feat_dim), device=real_c.device)
        )

        d_real = disc(x_real)
        d_fake = disc(x_fake)
        lsgan = 0.5 * (d_real - 1.0).square().mean() + 0.5 * (d_fake + 1.0).square().mean()
        grad_real = torch.autograd.grad(d_real.sum(), x_real, create_graph=True)[0]
        r1_pen = 0.5 * r1_coef * grad_real.square().sum(dim=-1).mean()
        loss = lsgan + r1_pen

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
        opt.step()

        loss_sum += float(loss.detach())
        dr_sum += float(d_real.detach().mean())
        df_sum += float(d_fake.detach().mean())

    denom = max(1, steps)
    return dict(
        amp_loss=loss_sum / denom,
        amp_d_real=dr_sum / denom,
        amp_d_fake=df_sum / denom,
    )


class GatedHierRecoveryController:
    """Shared stateful gated `skill-v3` + 37-DOF `LatticeActor`/`MuscleMapper` controller."""

    def __init__(
        self,
        n_worlds: int,
        base_student: nn.Module | None,
        actor: LatticeActor,
        obs_norm: RunningObsNorm,
        mapper: MuscleMapper,
        struct: SkeletonStructure,
        *,
        alpha_smooth: float = 0.65,
        clean_exit_ticks: int = 18,
        ramp_ticks: int = 15,
        yaw_compass: bool = True,
        settle_clean: bool = False,
        device: torch.device = torch.device('cpu'),
    ):
        self.n_worlds = int(n_worlds)
        self.base_student = base_student
        self.actor = actor
        self.obs_norm = obs_norm
        self.mapper = mapper
        self.struct = struct
        self.alpha = float(alpha_smooth)
        self.clean_exit_ticks = int(clean_exit_ticks)
        self.ramp_ticks = int(ramp_ticks)
        self.yaw_compass = bool(yaw_compass)
        self.settle_clean = bool(settle_clean)
        self.device = device

        q_def_np, pos_span_np, neg_span_np, half_rng_np = build_default_pose_and_spans(struct)
        self.q_def_t = torch.from_numpy(q_def_np).to(device)
        self.pos_span_t = torch.from_numpy(pos_span_np).to(device)
        self.neg_span_t = torch.from_numpy(neg_span_np).to(device)
        self.half_rng_t = torch.from_numpy(half_rng_np).to(device)
        self.indep_q_t = torch.from_numpy(struct.indep_qpos_idx).to(device)
        self.indep_d_t = torch.from_numpy(struct.indep_dof_idx).to(device)
        self.jnt_lo_t = torch.from_numpy(struct.jnt_lo).to(device)
        self.jnt_hi_t = torch.from_numpy(struct.jnt_hi).to(device)
        self.vel_cmd_fix = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=torch.float32)

        self.in_rec = torch.zeros((self.n_worlds,), device=device, dtype=torch.bool)
        self.calm_streak = torch.zeros((self.n_worlds,), device=device, dtype=torch.int64)
        self.ramp_step = torch.zeros((self.n_worlds,), device=device, dtype=torch.int64)
        self.a_filt = torch.zeros((self.n_worlds, ACT_DIM), device=device, dtype=torch.float32)
        self.stud_state = None

    def reset_worlds(self, idx: torch.Tensor | list[int]) -> None:
        idx_t = torch.as_tensor(idx, device=self.device, dtype=torch.long)
        if len(idx_t) == 0:
            return
        self.in_rec[idx_t] = False
        self.calm_streak[idx_t] = 0
        self.ramp_step[idx_t] = 0
        self.a_filt[idx_t] = 0.0
        if self.stud_state is not None:
            self.stud_state[idx_t] = 0.0

    @torch.no_grad()
    def step_batch(
        self,
        raw_2314: torch.Tensor,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        act_len: torch.Tensor,
        act_vel: torch.Tensor,
        J_m: torch.Tensor,
        foot_clr_4: torch.Tensor,
        *,
        active_idx: torch.Tensor | None = None,
        sample_dist: bool = False,
        force_trigger: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        dev = self.device
        idx = torch.arange(self.n_worlds, device=dev, dtype=torch.long) if active_idx is None else active_idx
        bsz = len(idx)

        # Always advance base student temporal state even when gated to recovery
        if self.base_student is not None:
            with torch.no_grad():
                if len(idx) == self.n_worlds:
                    act_base, self.stud_state = self.base_student.step(raw_2314[:, :2304], self.stud_state)
                else:
                    sub_state = None if self.stud_state is None else self.stud_state[idx]
                    act_base, next_sub = self.base_student.step(raw_2314[:, :2304], sub_state)
                    if next_sub is not None:
                        if self.stud_state is None:
                            self.stud_state = torch.zeros((self.n_worlds, next_sub.shape[1]), device=dev, dtype=next_sub.dtype)
                        self.stud_state[idx] = next_sub
                act_base = act_base.clamp(-1.0, 1.0)
        else:
            act_base = torch.zeros((bsz, 700), device=dev, dtype=torch.float32)

        trigger_now, clean_now = compute_gate_signals(raw_2314, settle_clean=self.settle_clean)
        if force_trigger is not None:
            trigger_now = trigger_now | force_trigger.to(dev).bool()
        prev_rec = self.in_rec[idx]
        prev_cs = self.calm_streak[idx]
        prev_rs = self.ramp_step[idx]

        fresh_enter = (~prev_rec) & trigger_now
        still_or_new_rec = prev_rec | trigger_now

        # Reset calm_streak & ramp on trigger; increment calm_streak on clean walk
        cs_next = torch.where(trigger_now, torch.zeros_like(prev_cs), torch.where(clean_now, prev_cs + 1, torch.zeros_like(prev_cs)))
        cs_next = torch.where(still_or_new_rec, cs_next, torch.zeros_like(cs_next))

        start_ramp = still_or_new_rec & (~trigger_now) & (cs_next >= self.clean_exit_ticks)
        rs_next = torch.where(
            trigger_now | (~still_or_new_rec),
            torch.zeros_like(prev_rs),
            torch.where(start_ramp | (prev_rs > 0), prev_rs + 1, torch.zeros_like(prev_rs)),
        )
        just_handed_back = prev_rec & (~trigger_now) & (rs_next > self.ramp_ticks)
        next_rec = still_or_new_rec & (~just_handed_back)
        rs_next = torch.where(next_rec, rs_next, torch.zeros_like(rs_next))
        cs_next = torch.where(next_rec, cs_next, torch.zeros_like(cs_next))
        ramp_frac = (rs_next.float() / float(max(1, self.ramp_ticks))).clamp(0.0, 1.0)
        w_rec = torch.where(
            next_rec,
            0.5 * (1.0 + torch.cos(math.pi * ramp_frac)),
            torch.zeros((bsz,), device=dev, dtype=torch.float32),
        )

        # Bumpless initialization of a_filt on False -> True entry
        a_prev = self.a_filt[idx]
        if bool(fresh_enter.any()):
            q_init_a = qdes_to_actions(qpos[:, self.indep_q_t].float(), self.q_def_t, self.pos_span_t, self.neg_span_t)
            a_prev = torch.where(fresh_enter.unsqueeze(-1), q_init_a, a_prev)

        cue_mask = torch.ones((bsz,), device=dev, dtype=torch.float32) if self.yaw_compass else (~next_rec).float()
        vel_cmds = self.vel_cmd_fix.unsqueeze(0).expand(bsz, -1)
        obs163, _, _ = compute_hier_obs(
            raw_2314, qpos, qvel, self.indep_q_t, self.indep_d_t,
            self.q_def_t, self.half_rng_t, foot_clr_4, a_prev, vel_cmds, cue_mask,
        )
        nobs = self.obs_norm(obs163)

        if sample_dist:
            dist = self.actor.dist(nobs)
            a_cmd = dist.sample().clamp(-1.0, 1.0)
            lp = dist.log_prob(a_cmd)
        else:
            a_cmd = self.actor.mean_only(nobs)
            lp = torch.zeros((bsz,), device=dev, dtype=torch.float32)

        af_nxt = (1.0 - self.alpha) * a_prev + self.alpha * a_cmd.clamp(-1.0, 1.0)
        self.a_filt[idx] = torch.where(next_rec.unsqueeze(-1), af_nxt, torch.zeros_like(af_nxt))
        self.in_rec[idx] = next_rec
        self.calm_streak[idx] = cs_next
        self.ramp_step[idx] = rs_next

        act_out = act_base.clone()
        rec_local = torch.nonzero(next_rec, as_tuple=False).flatten()
        if len(rec_local):
            q_des = actions_to_qdes(af_nxt[rec_local], self.q_def_t, self.pos_span_t, self.neg_span_t, self.jnt_lo_t, self.jnt_hi_t)
            act_rec = self.mapper.pd_targets_to_actions(
                qpos[rec_local], qvel[rec_local], act_len[rec_local], act_vel[rec_local], J_m[rec_local], q_des,
            )
            wr = w_rec[rec_local].unsqueeze(-1)
            act_out[rec_local] = ((1.0 - wr) * act_base[rec_local] + wr * act_rec).clamp(-1.0, 1.0)

        return dict(
            actions=act_out,
            obs163=obs163,
            nobs=nobs,
            a_cmd=a_cmd,
            log_prob=lp,
            in_rec=next_rec,
            w_rec=w_rec,
            just_handed_back=just_handed_back,
            calm_streak=cs_next,
        )


def load_mocap_amp_and_bc_data(
    model,
    struct: SkeletonStructure,
    body_id: dict[str, int],
    key_ids: list[int],
    omni_clips_npz: Path,
    walk_clip_npz: Path,
    dev: torch.device,
) -> dict[str, torch.Tensor]:
    """Load real `(phi_t, phi_{t+1})` AMP transitions and BC lookahead targets from clips."""
    import mujoco
    from human_fly.warp_observations import physical_batch

    q_def_np, pos_span_np, neg_span_np, half_rng_np = build_default_pose_and_spans(struct)
    q_def_t = torch.from_numpy(q_def_np).to(dev)
    pos_span_t = torch.from_numpy(pos_span_np).to(dev)
    neg_span_t = torch.from_numpy(neg_span_np).to(dev)
    half_rng_t = torch.from_numpy(half_rng_np).to(dev)
    indep_q_t = torch.from_numpy(struct.indep_qpos_idx).to(dev)
    indep_d_t = torch.from_numpy(struct.indep_dof_idx).to(dev)
    jnt_lo_t = torch.from_numpy(struct.jnt_lo).to(dev)
    jnt_hi_t = torch.from_numpy(struct.jnt_hi).to(dev)

    pelv_id = body_id['pelvis']
    floor_z = float(model.geom_pos[model.geom('floor').id, 2])
    tr_id, cr_id = body_id['toes_r'], body_id['calcn_r']
    tl_id, cl_id = body_id['toes_l'], body_id['calcn_l']
    d_cpu = mujoco.MjData(model)

    def _extract_clip_bank(npz_path: Path, is_walk: bool):
        z = np.load(npz_path, allow_pickle=True)
        q_all = z['qpos']
        v_all = z['qvel']
        act_const = z['act'] if 'act' in z.files else np.full((model.nu,), 0.05, dtype=np.float64)
        ranges = json.loads(str(z['ranges'].item() if hasattr(z['ranges'], 'item') else z['ranges']))
        nf = len(q_all)
        qpos_c = np.zeros((nf, model.nq), dtype=np.float32)
        qvel_c = np.zeros((nf, model.nv), dtype=np.float32)
        act_c = np.zeros((nf, model.nu), dtype=np.float32)
        xpos_c = np.zeros((nf, model.nbody, 3), dtype=np.float32)
        xmat_c = np.zeros((nf, model.nbody, 3, 3), dtype=np.float32)
        alen_c = np.zeros((nf, model.nu), dtype=np.float32)
        avel_c = np.zeros((nf, model.nu), dtype=np.float32)

        for fi in range(nf):
            mujoco.mj_resetData(model, d_cpu)
            d_cpu.qpos[:] = q_all[fi]
            d_cpu.qvel[:] = v_all[fi]
            d_cpu.act[:] = act_const[fi] if act_const.ndim == 2 else act_const
            mujoco.mj_forward(model, d_cpu)
            qpos_c[fi] = d_cpu.qpos
            qvel_c[fi] = d_cpu.qvel
            act_c[fi] = d_cpu.act
            xpos_c[fi] = d_cpu.xpos
            xmat_c[fi] = d_cpu.xmat.reshape(model.nbody, 3, 3)
            alen_c[fi] = d_cpu.actuator_length
            avel_c[fi] = d_cpu.actuator_velocity

        vals_all = dict(
            qpos=torch.from_numpy(qpos_c).to(dev),
            qvel=torch.from_numpy(qvel_c).to(dev),
            act=torch.from_numpy(act_c).to(dev),
            xpos=torch.from_numpy(xpos_c).to(dev),
            xmat=torch.from_numpy(xmat_c).to(dev),
            actuator_length=torch.from_numpy(alen_c).to(dev),
            actuator_velocity=torch.from_numpy(avel_c).to(dev),
        )
        phys_all = physical_batch(vals_all, key_ids, pelv_id)
        raw_all = torch.cat((phys_all, torch.zeros((nf, 25), device=dev, dtype=torch.float32)), dim=1)
        fc4_all = torch.stack((
            vals_all['xpos'][:, tr_id, 2] - floor_z, vals_all['xpos'][:, cr_id, 2] - floor_z,
            vals_all['xpos'][:, tl_id, 2] - floor_z, vals_all['xpos'][:, cl_id, 2] - floor_z,
        ), dim=-1)
        hn = torch.hypot(phys_all[:, 1], phys_all[:, 3]).clamp_min(1e-6)
        c_h, s_h = phys_all[:, 1] / hn, phys_all[:, 3] / hn
        if is_walk:
            vel_cmd = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float32).unsqueeze(0).expand(nf, -1)
            cue = torch.ones((nf,), device=dev, dtype=torch.float32)
        else:
            vel_cmd = torch.stack((
                c_h * phys_all[:, 86] + s_h * phys_all[:, 87],
                -s_h * phys_all[:, 86] + c_h * phys_all[:, 87],
                phys_all[:, 91],
            ), dim=-1)
            cue = torch.zeros((nf,), device=dev, dtype=torch.float32)

        q_ind = vals_all['qpos'][:, indep_q_t].float()
        a_cur = qdes_to_actions(q_ind, q_def_t, pos_span_t, neg_span_t)
        obs163_all, _, _ = compute_hier_obs(
            raw_all, vals_all['qpos'], vals_all['qvel'], indep_q_t, indep_d_t,
            q_def_t, half_rng_t, fc4_all, a_cur, vel_cmd, cue,
        )
        phi_all = obs163_all[:, :AMP_FEAT_DIM]

        idx_c, idx_n, idx_la = [], [], []
        for item in ranges:
            s_i, e_i = int(item['start']), int(item['end'])
            for fi in range(s_i, e_i - 2):
                idx_c.append(fi)
                idx_n.append(fi + 1)
                idx_la.append(fi + 2)
        ic = torch.as_tensor(idx_c, device=dev, dtype=torch.long)
        in_ = torch.as_tensor(idx_n, device=dev, dtype=torch.long)
        ila = torch.as_tensor(idx_la, device=dev, dtype=torch.long)

        q_des_la = (q_ind[ic] + 1.4 * (q_ind[ila] - q_ind[ic])).clamp(jnt_lo_t, jnt_hi_t)
        a_targ = qdes_to_actions(q_des_la, q_def_t, pos_span_t, neg_span_t)
        return dict(
            obs=obs163_all[ic],
            act=a_targ,
            phi_curr=phi_all[ic],
            phi_next=phi_all[in_],
        )

    omni_d = _extract_clip_bank(omni_clips_npz, is_walk=False)
    walk_d = _extract_clip_bank(walk_clip_npz, is_walk=True)
    real_c = torch.cat((omni_d['phi_curr'], walk_d['phi_curr']), dim=0)
    real_n = torch.cat((omni_d['phi_next'], walk_d['phi_next']), dim=0)
    return dict(
        omni_obs=omni_d['obs'],
        omni_act=omni_d['act'],
        walk_obs=walk_d['obs'],
        walk_act=walk_d['act'],
        walk_phi_curr=walk_d['phi_curr'],
        walk_phi_next=walk_d['phi_next'],
        real_phi_curr=real_c,
        real_phi_next=real_n,
    )


def _bc_recovery_main(a):
    """Fit `RunningObsNorm` and `LatticeActor` on athletic recovery clips + crisp walking."""
    import mujoco
    from human_fly.free_mocap import BODY, PREPARED

    a.out.mkdir(parents=True, exist_ok=True)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(int(rng.integers(2**62)))

    model = mujoco.MjModel.from_binary_path(str(BODY))
    struct = extract_skeleton_structure(model)
    body_id = {model.body(i).name: i for i in range(model.nbody)}
    key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])

    data = load_mocap_amp_and_bc_data(
        model, struct, body_id, key_ids, a.omni_clips_npz, a.walk_clip_npz, dev,
    )
    o_obs, o_act = data['omni_obs'], data['omni_act']
    w_obs, w_act = data['walk_obs'], data['walk_act']
    print(f'[BC Recovery] omni={len(o_obs)} transitions, walk={len(w_obs)} transitions', flush=True)

    obs_norm = RunningObsNorm(OBS_DIM).to(dev)
    obs_norm.update(o_obs)
    w_rep = max(1, round((0.35 / 0.65) * len(o_obs) / max(1, len(w_obs))))
    for _ in range(w_rep):
        obs_norm.update(w_obs)

    actor = LatticeActor().to(dev)
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.bc_epochs), eta_min=1e-4)
    bsz = 512
    n_o_b = int(round(0.65 * bsz))
    n_w_b = bsz - n_o_b
    steps_per_ep = max(20, (len(o_obs) * 4) // bsz)

    for ep in range(1, a.bc_epochs + 1):
        actor.train()
        mse_sum = 0.0
        for _ in range(steps_per_ep):
            io = torch.randint(0, len(o_obs), (n_o_b,), device=dev)
            iw = torch.randint(0, len(w_obs), (n_w_b,), device=dev)
            xb = obs_norm(torch.cat((o_obs[io], w_obs[iw]), dim=0))
            yb = torch.cat((o_act[io], w_act[iw]), dim=0)
            pred = actor.mean_only(xb)
            loss = 0.5 * F.mse_loss(pred, yb) + 0.5 * F.smooth_l1_loss(pred, yb, beta=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            mse_sum += float(F.mse_loss(pred.detach(), yb).item())
        sched.step()
        if ep == 1 or ep % 15 == 0 or ep == a.bc_epochs:
            actor.eval()
            with torch.no_grad():
                om = float(F.mse_loss(actor.mean_only(obs_norm(o_obs)), o_act).item())
                wm = float(F.mse_loss(actor.mean_only(obs_norm(w_obs)), w_act).item())
            print(f'[BC ep {ep:2d}/{a.bc_epochs}] batch_mse={mse_sum/steps_per_ep:.5f} omni_mse={om:.5f} walk_mse={wm:.5f}', flush=True)

    payload = dict(
        algo='ppo_lattice',
        phase='bc',
        obs_dim=OBS_DIM,
        act_dim=ACT_DIM,
        alpha_smooth=float(a.alpha_smooth),
        hold_ticks=1,
        mapper_iters=int(a.mapper_iters),
        iteration=int(a.bc_epochs),
        steps=int(len(o_obs) + len(w_obs)),
        mixed_scale=float(a.mixed_scale_start),
        actor_state_dict={k: v.detach().cpu() for k, v in actor.state_dict().items()},
        obs_norm_state_dict={k: v.detach().cpu() for k, v in obs_norm.state_dict().items()},
        config={k: str(v) for k, v in vars(a).items()},
    )
    out_pt = a.out / 'teacher-bc.pt'
    torch.save(payload, out_pt, _use_new_zipfile_serialization=False)
    print(f'Saved BC recovery checkpoint -> {out_pt}', flush=True)


def parse_mix_gated(spec: str) -> tuple[list[str], np.ndarray]:
    """Parse condition weights such as `mixed:0.55,heavy:0.25,back:0.10,lateral:0.10`."""
    names, vals = [], []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(':')
        names.append(k.strip())
        vals.append(float(v))
    arr = np.asarray(vals, dtype=np.float64)
    arr /= arr.sum()
    return names, arr


def step_mixed_scale_curriculum(
    window: deque[int],
    cur_scale: float,
    cooldown: int,
    iters_at_scale: int = 0,
    *,
    scale_start: float,
    scale_end: float,
    min_episodes: int = 120,
    min_retreat_iters: int = 18,
    advance_rate: float = 0.34,
    retreat_rate: float = 0.12,
    step_up: float = 0.10,
    step_down: float = 0.05,
    cooldown_iters: int = 2,
) -> tuple[float, int, int]:
    """Advance or retreat `mixed_scale` from a rolling window of current-scale episodes."""
    next_iters = iters_at_scale + 1
    if cooldown > 0:
        return cur_scale, cooldown - 1, next_iters
    if len(window) < min_episodes:
        return cur_scale, 0, next_iters
    rate = sum(window) / len(window)
    if rate >= advance_rate and cur_scale < scale_end - 1e-6:
        new_scale = round(min(scale_end, cur_scale + step_up), 4)
        window.clear()
        return new_scale, cooldown_iters, 0
    if next_iters >= min_retreat_iters and rate < retreat_rate and cur_scale > scale_start + 1e-6:
        new_scale = round(max(scale_start, cur_scale - step_down), 4)
        window.clear()
        return new_scale, cooldown_iters, 0
    return cur_scale, 0, next_iters


def _train_main(a):
    import mujoco
    from human_fly.batched_task import advantages
    from human_fly.common_evaluation import schedule as make_schedule
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.free_mocap import BODY, PREPARED
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.mocap_learning import rate_command
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_resident_reset import ResidentResetBank
    from scripts.gpu_dapg import load_graph_student
    from scripts.review_sampler import training_case

    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cloud_unthrottled:
        if Path('/dev/dxg').exists() or 'microsoft' in os.uname().release.lower():
            raise RuntimeError('Refusing --cloud-unthrottled on WSL2/WDDM host!')
        import importlib.metadata
        import warp as wp
        import mujoco_warp as mjw
        wp.init()
        wp.set_device(a.device)
        versions = {name: importlib.metadata.version(name) for name in ('mujoco', 'mujoco-warp', 'warp-lang')}
        from scripts.mjwarp_tools import put_pinned_model
    else:
        from scripts.mjwarp_tools import load_warp, put_pinned_model
        wp, mjw, versions = load_warp(a.device)

    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(int(rng.integers(2**62)))

    heartbeat = guard = None
    if cuda:
        from human_fly.vram_heartbeat import Heartbeat
        from scripts.benchmark_mjwarp import AllocationBudget
        heartbeat = Heartbeat(torch)
        wdev = wp.get_device(a.device)
        guard = AllocationBudget(wdev.get_allocator(), int(max(a.warp_limit, 14e9)) if a.cloud_unthrottled else int(a.warp_limit))
        wp.set_device_allocator(wdev, guard)

    model = mujoco.MjModel.from_binary_path(str(BODY))
    struct = extract_skeleton_structure(model)
    mapper = MuscleMapper(struct, reg=1e-3, n_iters=a.mapper_iters, compensate_passive=True).to(dev)
    knee_r_idx = struct.indep_names.index('knee_angle_r')
    knee_l_idx = struct.indep_names.index('knee_angle_l')

    key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
    body_id = {model.body(i).name: i for i in range(model.nbody)}
    cmd_vec = rate_command('walk_forward', (1.0, 0.0), 1.0)
    helper = BalanceFeatures(model)
    wm, _ = put_pinned_model(model, mjw, wp)

    mocap_bank = load_mocap_amp_and_bc_data(
        model, struct, body_id, key_ids, a.omni_clips_npz, a.walk_clip_npz, dev,
    )
    real_c = mocap_bank['real_phi_curr']
    real_n = mocap_bank['real_phi_next']
    amp_disc = AMPDiscriminator(AMP_FEAT_DIM).to(dev)
    amp_disc.fit_normalizer(real_c)
    amp_opt = torch.optim.AdamW(amp_disc.parameters(), lr=2e-5, weight_decay=1e-4)
    fake_ring = AMPReplayRing(200_000, AMP_FEAT_DIM, dev)
    walk_amp_disc = walk_amp_opt = walk_fake_ring = None
    if a.settle_mode:
        walk_amp_disc = AMPDiscriminator(AMP_FEAT_DIM).to(dev)
        walk_amp_disc.fit_normalizer(mocap_bank['walk_phi_curr'])
        walk_amp_opt = torch.optim.AdamW(walk_amp_disc.parameters(), lr=5e-5, weight_decay=1e-4)
        walk_fake_ring = AMPReplayRing(200_000, AMP_FEAT_DIM, dev)

    zt = np.load(a.templates_npz, allow_pickle=False)
    n_tpl = min(64, len(zt['qpos']))  # Walking templates only for crisp skill-v3 baseline
    template_arrays, first = None, None
    for row_i in range(n_tpl):
        d = mujoco.MjData(model)
        d.qpos[:] = zt['qpos'][row_i]
        d.qvel[:] = zt['qvel'][row_i]
        d.act[:] = zt['act'][row_i] if zt['act'].ndim == 2 else zt['act']
        d.xfrc_applied[:] = 0
        mujoco.mj_fwdPosition(model, d)
        mujoco.mj_fwdVelocity(model, d)
        one = mjw.put_data(model, d, nworld=1, nconmax=128, njmax=512)
        wp.synchronize()
        arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
        template_arrays = {nm: [v] for nm, v in arrays.items()} if template_arrays is None else {
            nm: template_arrays[nm] + [arrays[nm]] for nm in arrays
        }
        first = first or d

    templates = {nm: torch.cat(v) for nm, v in template_arrays.items()}
    n = a.worlds
    wd = mjw.put_data(model, first, nworld=n, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=2_000_000_000)
    bank.reset(torch.arange(n, device=dev), torch.arange(n, device=dev) % n_tpl)

    base_student = load_graph_student(a.base_ckpt, arithmetic=('dense' if cuda else 'sparse')).to(dev).eval()
    for prm in base_student.parameters():
        prm.requires_grad_(False)

    mix_names, mix_probs = parse_mix_gated(a.mix_gated)
    world_kind = ['mixed'] * n
    world_scale = [float(a.mixed_scale_start)] * n
    world_cell = [None] * n
    next_horizons = np.full(n, a.horizon, dtype=np.int64)
    recent_imp_sched = torch.zeros((n, a.horizon + 75, 3), dtype=torch.float32, device=dev)
    arrest_mask_sched = torch.zeros((n, a.horizon + 75), dtype=torch.float32, device=dev)
    body_oh_sched = torch.zeros((n, a.horizon + 75, 4), dtype=torch.float32, device=dev)
    force_trig_sched = torch.zeros((n, a.horizon + 75), dtype=torch.bool, device=dev)
    cell_fail_ema = np.full((4, 4, 4), 0.50, dtype=np.float64)
    cur_mixed_scale = [float(a.mixed_scale_start)]
    _BODY_MAP = ('thoracic1', 'humerus_l', 'humerus_r', 'head_neck')
    _IMP_RANGES = ((10.0, 32.0), (32.0, 62.0), (62.0, 98.0), (98.0, 145.0))

    def _classify_cell(fx: float, fy: float, imp: float, bname: str) -> tuple[int, int, int]:
        ib = 0 if imp < 32.0 else (1 if imp < 62.0 else (2 if imp < 98.0 else 3))
        ang = math.atan2(fy, fx)
        if abs(ang) >= 0.75 * math.pi:
            dq = 0
        elif ang < -0.25 * math.pi:
            dq = 1
        elif abs(ang) <= 0.25 * math.pi:
            dq = 2
        else:
            dq = 3
        bi = _BODY_MAP.index(bname) if bname in _BODY_MAP else 0
        return (ib, dq, bi)

    def make_world_schedule(i: int):
        sc = float(cur_mixed_scale[0])
        cond = str(rng.choice(mix_names, p=mix_probs))
        world_kind[i] = cond
        world_scale[i] = sc
        world_cell[i] = None
        off = 0
        ftrig = np.zeros(a.horizon + 75, dtype=bool)

        if cond in ('calm', 'wind', 'lateral', 'back'):
            tc = training_case(rng, cond)
            force, bodies = make_schedule(tc)
            if cond in ('calm', 'wind'):
                hz = min(a.horizon, 320)
            else:
                if sc < 0.75:
                    force = force * float(0.45 + 0.70 * sc)
                p0 = int(tc['pulses'][0]['start_tick']) if tc['pulses'] else 100
                off = max(0, p0 - int(rng.integers(14, 28)))
                hz = min(a.horizon - off, 360)
                t0_p = max(0, p0 - off)
                if t0_p < len(ftrig):
                    ftrig[t0_p:min(len(ftrig), t0_p + 6)] = True
        elif cond == 'handoff':
            force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            t_p = int(rng.integers(14, 28))
            hz = 260
            if rng.random() >= 0.30:
                bname = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r')))
                dur = int(rng.integers(6, 19))
                strength = float(rng.uniform(25.0, 55.0))
                ang = float(rng.uniform(-math.pi, math.pi))
                fx, fy = strength * math.cos(ang), strength * math.sin(ang)
                if t_p + dur <= a.horizon:
                    force[t_p:t_p + dur, :2] = [fx, fy]
                    bodies[t_p:t_p + dur] = [bname] * dur
            ftrig[t_p:t_p + 6] = True
        elif cond == 'heavy':
            force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            ep_sc = float(rng.uniform(0.50, 1.05)) * sc
            n_p = 1 if sc < 0.70 else int(rng.choice((1, 2)))
            hz = 320 if n_p == 1 else 450
            t_p = int(rng.integers(12, 28))
            first_cell = None
            use_nm = rng.random() < 0.50
            for p_i in range(n_p):
                if use_nm and p_i == 0:
                    probs = cell_fail_ema.ravel() + 0.15
                    probs /= probs.sum()
                    ib, dq, bi = np.unravel_index(int(rng.choice(64, p=probs)), (4, 4, 4))
                    bname = _BODY_MAP[bi]
                    ang_lo = (-math.pi, -0.75 * math.pi, -0.25 * math.pi, 0.25 * math.pi)[dq]
                    ang = float(rng.uniform(ang_lo, ang_lo + 0.5 * math.pi))
                    if dq == 0 and rng.random() < 0.5:
                        ang = float(rng.uniform(0.75 * math.pi, math.pi))
                    dur = int(rng.integers(4, 9)) if bname == 'head_neck' else int(rng.integers(12, 41))
                    lo_i, hi_i = _IMP_RANGES[ib]
                    imp_t = float(rng.uniform(lo_i, hi_i)) * ep_sc
                    strength = float(np.clip(imp_t / (dur * 0.02), 80.0, 380.0))
                else:
                    rh = rng.random()
                    if rh < 0.45:
                        bname, dur = 'head_neck', int(rng.integers(4, 9))
                        strength = float(rng.uniform(180.0, 380.0)) * ep_sc
                        ang = float(rng.uniform(-math.pi, math.pi))
                    elif rh < 0.78:
                        bname = str(rng.choice(('humerus_l', 'humerus_r')))
                        dur = int(rng.integers(15, 41))
                        strength = float(rng.uniform(100.0, 180.0)) * ep_sc
                        ang = float(rng.uniform(-math.pi, math.pi))
                    else:
                        bname, dur = 'thoracic1', int(rng.integers(25, 55))
                        strength = float(rng.uniform(120.0, 340.0)) * ep_sc
                        ang = float(rng.uniform(math.pi - 0.55, math.pi + 0.55))
                fx, fy = strength * math.cos(ang), strength * math.sin(ang)
                if t_p + dur <= a.horizon:
                    force[t_p:t_p + dur, :2] = [fx, fy]
                    bodies[t_p:t_p + dur] = [bname] * dur
                    ftrig[t_p:min(len(ftrig), t_p + 6)] = True
                if first_cell is None:
                    first_cell = _classify_cell(fx, fy, strength * dur * 0.02, bname)
                t_p += dur + int(rng.integers(90, 150))
            world_cell[i] = first_cell
        else:
            force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            lo_m = max(0.35, sc - 0.15)
            hi_m = min(1.15, sc + 0.15)
            ep_sc = float(rng.uniform(lo_m, max(lo_m, hi_m)))
            if sc < 0.48:
                n_p = 1
            elif sc < 0.72:
                n_p = int(rng.choice((1, 2)))
            else:
                n_p = int(rng.choice((1, 2, 3, 5)))
            hz = 360 if n_p == 1 else (620 if n_p <= 3 else 1050)
            t_p = int(rng.integers(12, 28))
            first_cell = None
            use_nm = rng.random() < 0.50
            for p_i in range(n_p):
                if use_nm and p_i == 0:
                    probs = cell_fail_ema[:, :, :3].ravel() + 0.15
                    probs /= probs.sum()
                    ib, dq, bi = np.unravel_index(int(rng.choice(48, p=probs)), (4, 4, 3))
                    bname = _BODY_MAP[bi]
                    ang_lo = (-math.pi, -0.75 * math.pi, -0.25 * math.pi, 0.25 * math.pi)[dq]
                    ang = float(rng.uniform(ang_lo, ang_lo + 0.5 * math.pi))
                    dur = int(rng.integers(8, 41))
                    lo_i, hi_i = _IMP_RANGES[ib]
                    imp_t = float(rng.uniform(lo_i, hi_i)) * ep_sc
                    strength = float(np.clip(imp_t / (dur * 0.02), 30.0, 180.0))
                else:
                    bname = str(rng.choice(('humerus_r', 'humerus_l', 'thoracic1')))
                    ang = float(rng.uniform(-math.pi, math.pi))
                    dur = int(rng.integers(5, 41))
                    strength = float(rng.uniform(30.0, 180.0)) * ep_sc
                fx, fy = strength * math.cos(ang), strength * math.sin(ang)
                if t_p + dur <= a.horizon:
                    force[t_p:t_p + dur, :2] = [fx, fy]
                    bodies[t_p:t_p + dur] = [bname] * dur
                    ftrig[t_p:min(len(ftrig), t_p + 6)] = True
                if first_cell is None:
                    first_cell = _classify_cell(fx, fy, strength * dur * 0.02, bname)
                t_p += dur + int(rng.integers(95, 175))
            world_cell[i] = first_cell

        if off > 0:
            force = np.vstack((force[off:], np.zeros((off, 3), dtype=np.float64)))
            bodies = bodies[off:] + ['thoracic1'] * off

        rimp, arrest, boh = _schedule_aux_v3(force, bodies)
        recent_imp_sched[i] = torch.from_numpy(rimp).to(dev)
        arrest_mask_sched[i] = torch.from_numpy(arrest).to(dev)
        body_oh_sched[i] = torch.from_numpy(boh).to(dev)
        force_trig_sched[i] = torch.from_numpy(ftrig).to(dev)
        next_horizons[i] = int(hz)
        bids = np.asarray([body_id[b] for b in bodies], dtype=np.int64)
        return torch.from_numpy(force).to(dev, dtype=torch.float32), torch.from_numpy(bids).to(dev)

    f_list, b_list = zip(*[make_world_schedule(i) for i in range(n)])
    f0, b0 = torch.stack(f_list), torch.stack(b_list)
    commands = torch.as_tensor(cmd_vec, device=dev, dtype=torch.float32).unsqueeze(0).expand(n, -1).contiguous()
    backend_holder = [None]

    def schedules(indices):
        idx_l = indices.tolist()
        fs, bs = [], []
        for i in idx_l:
            fi, bi = make_world_schedule(i)
            fs.append(fi)
            bs.append(bi)
        if backend_holder[0] is not None:
            backend_holder[0].horizons[indices] = torch.as_tensor(next_horizons[idx_l], device=dev, dtype=torch.int64)
        return torch.stack(fs), torch.stack(bs)

    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=key_ids, pelvis=helper.root, upper=helper.upper,
        floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=commands,
        horizons=torch.tensor(next_horizons.copy(), device=dev, dtype=torch.int64),
        choose_templates=lambda indices: torch.randint(0, n_tpl, indices.shape, device=dev),
        force=f0, force_body=b0, choose_schedules=schedules,
        use_cuda_graph=bool(cuda and a.cloud_unthrottled),
        pacer=GentleGpuPacer(torch, wp, enabled=(cuda and not a.cloud_unthrottled), pause_ms=a.pause_ms, substep_pause_ms=a.substep_pause_ms),
        substep_chunk=5,
    )
    backend_holder[0] = backend

    qpos_live = wp.to_torch(wd.qpos)
    qvel_live = wp.to_torch(wd.qvel)
    actlen_live = wp.to_torch(wd.actuator_length)
    actvel_live = wp.to_torch(wd.actuator_velocity)
    xpos_live = wp.to_torch(wd.xpos)
    floor_z = float(first.geom_xpos[model.geom('floor').id, 2])
    toes_r_id, calcn_r_id = body_id['toes_r'], body_id['calcn_r']
    toes_l_id, calcn_l_id = body_id['toes_l'], body_id['calcn_l']

    obs_norm = RunningObsNorm(OBS_DIM).to(dev)
    actor = LatticeActor().to(dev)
    critic = LatticeValueNet().to(dev)
    a_opt = torch.optim.Adam(actor.parameters(), lr=a.lr)
    c_opt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)

    if a.resume_ckpt is not None:
        ck = torch.load(a.resume_ckpt, map_location='cpu', weights_only=False)
        actor.load_state_dict(ck['actor_state_dict'])
        obs_norm.load_state_dict(ck['obs_norm_state_dict'])
        if ck.get('phase') == 'bc':
            actor.log_std_h.data.fill_(math.log(0.28))
            actor.log_std_a.data.fill_(math.log(0.18))
        else:
            if a.settle_mode:
                actor.log_std_h.data.clamp_(math.log(0.16), math.log(0.28))
                actor.log_std_a.data.clamp_(math.log(0.14), math.log(0.22))
            else:
                actor.log_std_h.data.clamp_(-2.5, math.log(0.28))
                actor.log_std_a.data.clamp_(-2.5, math.log(0.20))
            if 'critic_state_dict' in ck:
                critic.load_state_dict(ck['critic_state_dict'])
            if not a.reset_amp_disc and 'amp_disc_state_dict' in ck:
                amp_disc.load_state_dict(ck['amp_disc_state_dict'])
        if not ck.get('yaw_compass', False):
            with torch.no_grad():
                obs_norm.mean[151:153].zero_()
                obs_norm.var[151:153].fill_(1.0)
                actor.trunk[0].weight[:, 151:153].zero_()
                critic.net[0].weight[:, 151:153].zero_()

    r5_anchor = copy.deepcopy(actor).eval() if a.settle_mode else None
    if r5_anchor is not None:
        for prm in r5_anchor.parameters():
            prm.requires_grad_(False)

    ctrl = GatedHierRecoveryController(
        n, base_student, actor, obs_norm, mapper, struct,
        alpha_smooth=a.alpha_smooth,
        clean_exit_ticks=(999999 if a.no_handback else (12 if a.settle_mode else 18)),
        ramp_ticks=(12 if a.settle_mode else 15),
        yaw_compass=True,
        settle_clean=bool(a.settle_mode),
        device=dev,
    )
    (a.out / 'config.json').write_text(json.dumps(dict({k: str(v) for k, v in vars(a).items()}, versions=versions), indent=2))
    log = (a.out / 'metrics.jsonl').open('a')

    prev_toes_r = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_toes_l = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_dist_cap = torch.zeros((n,), device=dev, dtype=torch.float32)
    prev_stance = torch.ones((n, 2), device=dev, dtype=torch.bool)
    a_prev_cmd = torch.zeros((n, ACT_DIM), device=dev, dtype=torch.float32)
    since_pulse_ticks = torch.full((n,), 999.0, device=dev, dtype=torch.float32)

    def _get_foot_clr4():
        return torch.stack((
            xpos_live[:, toes_r_id, 2] - floor_z,
            xpos_live[:, calcn_r_id, 2] - floor_z,
            xpos_live[:, toes_l_id, 2] - floor_z,
            xpos_live[:, calcn_l_id, 2] - floor_z,
        ), dim=-1)

    def _raw2314(raw):
        t_clamp = backend.ticks.clamp_max(backend.force.shape[1] - 1)
        frc = backend.force[backend.rows, t_clamp]
        imp = recent_imp_sched[backend.rows, t_clamp]
        boh = body_oh_sched[backend.rows, t_clamp]
        return torch.cat((raw, frc, imp, boh), dim=1)

    def _reset_local(idx):
        ctrl.reset_worlds(idx)
        prev_toes_r[idx] = xpos_live[idx, toes_r_id]
        prev_toes_l[idx] = xpos_live[idx, toes_l_id]
        prev_stance[idx] = True
        a_prev_cmd[idx] = 0.0
        since_pulse_ticks[idx] = 999.0
        rp_cap = backend.mechanics['com'][idx, :2] + backend.mechanics['com_velocity'][idx, :2] / 3.132
        rsup_r = 0.5 * (xpos_live[idx, toes_r_id, :2] + xpos_live[idx, calcn_r_id, :2])
        rsup_l = 0.5 * (xpos_live[idx, toes_l_id, :2] + xpos_live[idx, calcn_l_id, :2])
        prev_dist_cap[idx] = torch.minimum(
            torch.linalg.vector_norm(rp_cap - rsup_r, dim=1),
            torch.linalg.vector_norm(rp_cap - rsup_l, dim=1),
        )

    all_idx = torch.arange(n, device=dev, dtype=torch.int64)
    backend.needs_reset.fill_(True)
    raw_cur = backend.reset(all_idx)
    _reset_local(all_idx)

    roll_steps = a.steps
    nobs_buf = torch.empty((roll_steps, n, OBS_DIM), device=dev, dtype=torch.float32)
    act_buf = torch.empty((roll_steps, n, ACT_DIM), device=dev, dtype=torch.float32)
    lp_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
    val_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
    nval_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
    rew_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
    term_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.bool)
    trunc_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.bool)
    dec_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.bool)
    in_crisis_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.bool)

    win_stats = {c: [0, 0] for c in ('all', 'calm', 'wind', 'lateral', 'back', 'mixed', 'heavy', 'handoff')}
    mf_window: deque[int] = deque(maxlen=200)
    mf_cooldown = 0
    mf_iters_at_scale = 0
    amp_stats = dict(amp_loss=0.0, amp_d_real=0.0, amp_d_fake=0.0)
    best_scale_seen = float(a.mixed_scale_start)
    best_mf_rate = -1.0
    best_hb_cnt = 0
    best_calm_frac = -1.0
    last_save = time.monotonic()
    lr_mult, reverted = 1.0, 0
    it = total_steps = saved_last = 0

    def save_ckpt(tag: str, it_num: int):
        nonlocal saved_last
        saved_last = it_num
        payload = dict(
            algo='ppo_lattice',
            phase='gated_amp',
            obs_dim=OBS_DIM,
            act_dim=ACT_DIM,
            alpha_smooth=float(a.alpha_smooth),
            hold_ticks=1,
            mapper_iters=int(a.mapper_iters),
            yaw_compass=True,
            settle_clean=bool(a.settle_mode),
            clean_exit_ticks=int(ctrl.clean_exit_ticks),
            ramp_ticks=int(ctrl.ramp_ticks),
            iteration=int(it_num),
            steps=int(total_steps),
            mixed_scale=round(float(cur_mixed_scale[0]), 4),
            actor_state_dict={k: v.detach().cpu() for k, v in actor.state_dict().items()},
            critic_state_dict={k: v.detach().cpu() for k, v in critic.state_dict().items()},
            obs_norm_state_dict={k: v.detach().cpu() for k, v in obs_norm.state_dict().items()},
            amp_disc_state_dict={k: v.detach().cpu() for k, v in amp_disc.state_dict().items()},
            config={k: str(v) for k, v in vars(a).items()},
        )
        torch.save(payload, a.out / f'teacher-{tag}.pt', _use_new_zipfile_serialization=False)

    try:
        while time.monotonic() - started < a.seconds and it < a.iterations and not (a.out / 'STOP').exists():
            t0 = time.monotonic()
            amp_vals, rec_vals, knee_vals, lift_vals = [], [], [], []
            pc_hdf_vals, pc_ub_vals, pc_pz_vals, pc_vf_vals, pc_up_vals, pc_ch_vals, pc_calm_vals, walk_amp_vals = [], [], [], [], [], [], [], []
            max_cs = 0
            handback_cnt = 0
            by_ep = {}
            actor.eval()
            critic.eval()
            amp_disc.eval()
            if walk_amp_disc is not None:
                walk_amp_disc.eval()

            for t in range(roll_steps):
                raw2314 = _raw2314(raw_cur)
                jm = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                fc4_cur = _get_foot_clr4()
                ftrig_t = force_trig_sched[backend.rows, backend.ticks.clamp_max(force_trig_sched.shape[1] - 1)]
                step_res = ctrl.step_batch(
                    raw2314, qpos_live, qvel_live, actlen_live, actvel_live, jm, fc4_cur,
                    sample_dist=True, force_trigger=ftrig_t,
                )
                obs163 = step_res['obs163']
                nobs = step_res['nobs']
                a_cmd = step_res['a_cmd']
                lp = step_res['log_prob']
                in_rec = step_res['in_rec']
                hb = step_res['just_handed_back']
                handback_cnt += int(hb.sum().item())

                if bool(in_rec.any()):
                    obs_norm.update(obs163[in_rec])

                with torch.no_grad():
                    v = critic(nobs)

                obs_next, _, term, trunc = backend.step(step_res['actions'])
                ctrl_700 = backend.controls
                up_r = backend.mechanics['upright']
                pz = backend.mechanics['pelvis_height']
                v_com = backend.mechanics['com_velocity']
                p_cap = backend.mechanics['com'][:, :2] + v_com[:, :2] / 3.132

                # Build next obs_163[:109] for AMP discriminator & critic next-value
                nxt2314 = _raw2314(obs_next)
                fc4_nxt = _get_foot_clr4()
                a_nxt_prev = torch.where(in_rec.unsqueeze(-1), a_cmd, torch.zeros_like(a_cmd))
                nxt_obs163_pre, _, _ = compute_hier_obs(
                    nxt2314, qpos_live, qvel_live, ctrl.indep_q_t, ctrl.indep_d_t,
                    ctrl.q_def_t, ctrl.half_rng_t, fc4_nxt, a_nxt_prev,
                    ctrl.vel_cmd_fix.unsqueeze(0).expand(n, -1), torch.ones((n,), device=dev, dtype=torch.float32),
                )
                phi_c = obs163[:, :AMP_FEAT_DIM]
                phi_n = nxt_obs163_pre[:, :AMP_FEAT_DIM]
                t_c = (backend.ticks - 1).clamp(0, arrest_mask_sched.shape[1] - 1)
                in_arrest = arrest_mask_sched[backend.rows, t_c] > 0.5
                frc_now = backend.force[backend.rows, t_c].norm(dim=-1) > 25.0
                since_pulse_ticks = torch.where(frc_now, torch.zeros_like(since_pulse_ticks), (since_pulse_ticks + 1.0).clamp_max(999.0))

                hn = torch.hypot(obs_next[:, 1], obs_next[:, 3]).clamp_min(1e-6)
                c_h, s_h = obs_next[:, 1] / hn, obs_next[:, 3] / hn
                v_fwd = c_h * v_com[:, 0] + s_h * v_com[:, 1]
                v_lat = -s_h * v_com[:, 0] + c_h * v_com[:, 1]
                yaw_ang2 = torch.atan2(s_h, c_h).square()

                in_crisis = in_arrest | (since_pulse_ticks < 60.0)
                in_settle = in_rec & (~in_crisis)
                if a.settle_mode:
                    cr_rec = in_rec & in_crisis & (~term) & (~trunc)
                    st_rec = in_settle & (~term) & (~trunc)
                    if bool(cr_rec.any()):
                        fake_ring.add_batch(phi_c[cr_rec], phi_n[cr_rec])
                    if bool(st_rec.any()):
                        walk_fake_ring.add_batch(phi_c[st_rec], phi_n[st_rec])
                    r_walk_amp = walk_amp_disc.style_reward(phi_c, phi_n)
                else:
                    alive_rec = in_rec & (~term) & (~trunc)
                    if bool(alive_rec.any()):
                        fake_ring.add_batch(phi_c[alive_rec], phi_n[alive_rec])
                r_amp = amp_disc.style_reward(phi_c, phi_n)
                amp_vals.append(float(r_amp[in_rec].mean()) if bool(in_rec.any()) else 0.8)
                rec_vals.append(float(in_rec.float().mean()))

                # Anti-foot-drag & capture-point crisp stepping mechanics

                cur_tr, cur_tl = xpos_live[:, toes_r_id], xpos_live[:, toes_l_id]
                cur_cr, cur_cl = xpos_live[:, calcn_r_id], xpos_live[:, calcn_l_id]
                sup_r = 0.5 * (cur_tr[:, :2] + cur_cr[:, :2])
                sup_l = 0.5 * (cur_tl[:, :2] + cur_cl[:, :2])
                d_cap_r = torch.linalg.vector_norm(p_cap - sup_r, dim=1)
                d_cap_l = torch.linalg.vector_norm(p_cap - sup_l, dim=1)
                cur_dist_cap = torch.where(
                    prev_stance[:, 0] & (~prev_stance[:, 1]), d_cap_r,
                    torch.where(prev_stance[:, 1] & (~prev_stance[:, 0]), d_cap_l, torch.minimum(d_cap_r, d_cap_l)),
                )

                hr_toe, hl_toe = cur_tr[:, 2] - floor_z, cur_tl[:, 2] - floor_z
                r_st = torch.minimum(hr_toe, cur_cr[:, 2] - floor_z) < 0.038
                l_st = torch.minimum(hl_toe, cur_cl[:, 2] - floor_z) < 0.038
                vr_xy = (cur_tr[:, :2] - prev_toes_r[:, :2]) * 50.0
                vl_xy = (cur_tl[:, :2] - prev_toes_l[:, :2]) * 50.0
                vr_spd = torch.linalg.vector_norm(vr_xy, dim=1)
                vl_spd = torch.linalg.vector_norm(vl_xy, dim=1)

                # Explicit stance foot drag penalty
                drag_pen = -0.35 * (
                    r_st.float() * vr_spd + l_st.float() * vl_spd
                ).clamp(0.0, 2.5)

                # Swing foot clearance + directional swing toward capture point / backward step
                u_to_cap_l = (p_cap - cur_tl[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tl[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
                u_to_cap_r = (p_cap - cur_tr[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tr[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
                vl_fwd = c_h * (vl_xy[:, 0] - v_com[:, 0]) + s_h * (vl_xy[:, 1] - v_com[:, 1])
                vr_fwd = c_h * (vr_xy[:, 0] - v_com[:, 0]) + s_h * (vr_xy[:, 1] - v_com[:, 1])
                clr_l = ((hl_toe - 0.035) / 0.065).clamp(0.0, 1.0) * ((0.34 - hl_toe) / 0.14).clamp(0.0, 1.0)
                clr_r = ((hr_toe - 0.035) / 0.065).clamp(0.0, 1.0) * ((0.34 - hr_toe) / 0.14).clamp(0.0, 1.0)
                high_kick_pen = -0.50 * ((hl_toe - 0.30).clamp_min(0.0) + (hr_toe - 0.30).clamp_min(0.0))

                sw_cap = torch.maximum(
                    (r_st & (~l_st) & (d_cap_r > 0.16)).float() * clr_l * (vl_xy * u_to_cap_l).sum(dim=1).clamp(0.0, 2.8),
                    (l_st & (~r_st) & (d_cap_l > 0.16)).float() * clr_r * (vr_xy * u_to_cap_r).sum(dim=1).clamp(0.0, 2.8),
                )
                bk_sw = torch.maximum(
                    (r_st & (~l_st) & (v_fwd < -0.05)).float() * clr_l * (-vl_fwd).clamp(0.0, 2.6),
                    (l_st & (~r_st) & (v_fwd < -0.05)).float() * clr_r * (-vr_fwd).clamp(0.0, 2.6),
                )
                cap_prog = (prev_stance.any(dim=1) & (prev_dist_cap > 0.18)).float() * (prev_dist_cap - cur_dist_cap).clamp(-0.10, 0.25) * 3.5

                w_yaw = obs_next[:, 91]
                yaw_turn = ((~in_arrest) & (c_h < 0.92)).float() * 0.45 * (-torch.sign(s_h + 1e-6) * w_yaw).clamp(0.0, 2.2)
                return_walk = (~in_arrest).float() * (
                    1.0 * torch.exp(-((v_com[:, 0] - 1.0).square() + v_com[:, 1].square()) / 0.80)
                    + 0.9 * (0.5 * (1.0 + c_h))
                    + 0.5 * torch.exp(-yaw_ang2 / 0.25)
                ) + yaw_turn
                bk_arrest = (v_fwd < -0.10).float() * (-0.30 * (-v_fwd).clamp(0.0, 2.5))

                rec_f = in_rec.float()
                r_alive = 1.0 + 0.6 * up_r.clamp(0.0, 1.0).square() + 0.4 * torch.exp(-((pz - 0.90) / 0.14).square())
                smooth_eff = rec_f * (-0.03 * (a_cmd - a_prev_cmd).square().mean(dim=1) - 0.04 * ctrl_700.square().mean(dim=1))

                if a.settle_mode:
                    with torch.no_grad():
                        ub_vel = torch.linalg.vector_norm(base_student.normalize(obs_next)[:, 122:171], dim=-1)
                    hd_f = c_h * obs_next[:, 2274] + s_h * obs_next[:, 2275]
                    hd_l = -s_h * obs_next[:, 2274] + c_h * obs_next[:, 2275]
                    r_style = torch.where(
                        ~in_rec,
                        torch.full_like(r_amp, 3.5),
                        torch.where(in_crisis, 2.0 * r_amp, 2.5 * r_walk_amp),
                    )
                    crisis_f = (in_rec & in_crisis).float()
                    settle_f = in_settle.float()
                    r_up_s = 0.50 * ((up_r - 0.88) / 0.10).clamp(0.0, 1.0) + 0.70 * torch.exp(-((1.0 - up_r).clamp_min(0.0) / 0.035).square())
                    r_hdf_s = 0.50 * (1.0 - (hd_f + 0.03).abs() / 0.22).clamp(0.0, 1.0) + 0.60 * torch.exp(-((hd_f + 0.03) / 0.055).square())
                    r_hdl_s = 0.35 * (1.0 - hd_l.abs() / 0.14).clamp(0.0, 1.0) + 0.35 * torch.exp(-(hd_l / 0.035).square())
                    r_pz_s = 0.35 * ((pz - 0.80) / 0.12).clamp(0.0, 1.0) + 0.45 * torch.exp(-((pz - 0.92) / 0.045).square())
                    r_ub_s = 0.45 * (1.0 - (ub_vel - 9.0).clamp_min(0.0) / 22.0).clamp(0.0, 1.0) + 0.45 * torch.exp(-((ub_vel - 9.0).clamp_min(0.0) / 5.5).square())
                    r_vf_s = 0.40 * torch.exp(-((v_fwd - 1.05) / 0.25).square()) * torch.exp(-(v_lat / 0.25).square())
                    r_lift_s = 0.30 * (1.0 - (torch.maximum(hr_toe, hl_toe) - 0.14).clamp_min(0.0) / 0.16).clamp(0.0, 1.0)
                    r_settle = settle_f * (r_up_s + r_hdf_s + r_hdl_s + r_pz_s + r_ub_s + r_vf_s + r_lift_s)
                    calm_posture = (up_r > 0.96) & (hd_f > -0.13) & (hd_f < 0.04) & (hd_l.abs() < 0.055) & (ub_vel < 13.5) & (pz > 0.86)
                    hb_prog = torch.zeros_like(r_settle) if a.no_handback else settle_f * 1.5 * (step_res['calm_streak'].float() / float(ctrl.clean_exit_ticks)).clamp(0.0, 1.0)
                    if bool(in_settle.any()):
                        pc_hdf_vals.append(float(hd_f[in_settle].mean()))
                        pc_ub_vals.append(float(ub_vel[in_settle].mean()))
                        pc_pz_vals.append(float(pz[in_settle].mean()))
                        pc_vf_vals.append(float(v_fwd[in_settle].mean()))
                        pc_up_vals.append(float(up_r[in_settle].mean()))
                        pc_ch_vals.append(float(c_h[in_settle].mean()))
                        pc_calm_vals.append(float(calm_posture[in_settle].float().mean()))
                        walk_amp_vals.append(float(r_walk_amp[in_settle].mean()))
                        max_cs = max(max_cs, int(step_res['calm_streak'][in_settle].max()))
                    rew = (
                        r_alive
                        + r_style
                        + crisis_f * (0.9 * sw_cap + 1.2 * bk_sw + cap_prog)
                        + rec_f * (drag_pen + high_kick_pen + bk_arrest)
                        + r_settle
                        + hb_prog
                        + return_walk
                        + (0.0 if a.no_handback else 25.0 * hb.float())
                        + smooth_eff
                    )
                else:
                    hb_prog = (~in_arrest).float() * 0.45 * (step_res['calm_streak'].float() / float(ctrl.clean_exit_ticks)).clamp(0.0, 1.0)
                    r_style = torch.where(in_rec, 2.0 * r_amp, torch.full_like(r_amp, 1.6))
                    rew = (
                        r_alive
                        + r_style
                        + rec_f * (drag_pen + high_kick_pen + bk_arrest + 0.9 * sw_cap + 1.2 * bk_sw + cap_prog + hb_prog)
                        + return_walk
                        + 12.0 * hb.float()
                        + smooth_eff
                    )
                rew = torch.where(term, torch.full_like(rew, -30.0), rew)

                prev_toes_r.copy_(cur_tr)
                prev_toes_l.copy_(cur_tl)
                prev_dist_cap.copy_(cur_dist_cap)
                prev_stance.copy_(torch.stack((r_st, l_st), dim=-1))
                a_prev_cmd.copy_(a_cmd)

                if bool(in_rec.any()):
                    kr = qpos_live[in_rec, ctrl.indep_q_t[knee_r_idx]]
                    kl = qpos_live[in_rec, ctrl.indep_q_t[knee_l_idx]]
                    knee_vals.append(float(torch.maximum(kr, kl).mean()))
                    lift_vals.append(float(torch.maximum(hr_toe[in_rec], hl_toe[in_rec]).mean()))
                else:
                    knee_vals.append(0.0)
                    lift_vals.append(0.0)

                nobs_buf[t].copy_(nobs)
                act_buf[t].copy_(a_cmd)
                lp_buf[t].copy_(lp)
                val_buf[t].copy_(v)
                rew_buf[t].copy_(rew)
                term_buf[t].copy_(term)
                trunc_buf[t].copy_(trunc)
                dec_buf[t].copy_(in_rec)
                in_crisis_buf[t].copy_(in_crisis)

                with torch.no_grad():
                    nval_buf[t].copy_(critic(obs_norm(nxt_obs163_pre)))

                total_steps += n
                done_idx = torch.nonzero(term | trunc, as_tuple=False).flatten()
                if len(done_idx):
                    for i_d in done_idx.tolist():
                        kd = world_kind[i_d]
                        fell = bool(term[i_d])
                        rec_e = by_ep.setdefault(kd, [0, 0])
                        rec_e[0] += 1; rec_e[1] += int(not fell)
                        win_stats['all'][0] += 1; win_stats['all'][1] += int(not fell)
                        if kd in win_stats:
                            win_stats[kd][0] += 1; win_stats[kd][1] += int(not fell)
                        if world_cell[i_d] is not None:
                            c0, c1, c2 = world_cell[i_d]
                            cell_fail_ema[c0, c1, c2] = 0.92 * cell_fail_ema[c0, c1, c2] + 0.08 * float(fell)
                        if kd == 'mixed' and abs(world_scale[i_d] - cur_mixed_scale[0]) < 1e-4:
                            mf_window.append(int(not fell))
                    raw_cur = backend.reset(done_idx)
                    if len(done_idx) != n:
                        raw_cur = backend.observation
                    _reset_local(done_idx)
                else:
                    raw_cur = obs_next

            collect_s = max(1e-3, time.monotonic() - t0)

            # Update AMP discriminator, Critic, and active-only Lattice PPO
            if it >= a.critic_warmup and it % 2 == 0:
                amp_stats = update_amp_discriminator(amp_disc, amp_opt, real_c, real_n, fake_ring, steps=1, batch_size=512, r1_coef=25.0)
                if walk_amp_disc is not None:
                    update_amp_discriminator(walk_amp_disc, walk_amp_opt, mocap_bank['walk_phi_curr'], mocap_bank['walk_phi_next'], walk_fake_ring, steps=1, batch_size=512, r1_coef=25.0)
            elif it < a.critic_warmup:
                amp_stats = dict(amp_loss=0.0, amp_d_real=0.0, amp_d_fake=0.0)
            adv, ret = advantages(rew_buf, val_buf, nval_buf, term_buf, trunc_buf, gamma=0.99, lam=0.95)
            nobs_f = nobs_buf.reshape(-1, OBS_DIM)
            act_f = act_buf.reshape(-1, ACT_DIM)
            lp_f = lp_buf.reshape(-1)
            adv_f = adv.reshape(-1)
            ret_f = ret.reshape(-1)
            dec_f = dec_buf.reshape(-1)

            critic.train()
            actor.train()
            vl_sum, c_cnt = 0.0, 0
            c_mb = max(a.minibatch, 2048)
            for _ in range(a.epochs):
                order = torch.randperm(len(nobs_f), device=dev)
                for s0 in range(0, len(nobs_f), c_mb):
                    idx = order[s0:s0 + c_mb]
                    vl = 0.5 * ((critic(nobs_f[idx]) - ret_f[idx]) / 100.0).square().mean()
                    c_opt.zero_grad(set_to_none=True)
                    vl.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    c_opt.step()
                    vl_sum += float(vl.detach()); c_cnt += 1

            act_stats = dict(actor_steps=0, kl=0.0, pl=0.0, clipfrac=0.0, reverted=0, lr_mult=lr_mult)
            if it >= a.critic_warmup:
                act_stats = ppo_lattice_update(
                    actor, a_opt, nobs_f, act_f, lp_f, adv_f, dec_f,
                    epochs=a.epochs, minibatch=a.minibatch, clip=0.20, target_kl=0.08,
                    lr_mult=lr_mult, base_lr=a.lr, ent_coef=0.0002,
                )
                lr_mult = act_stats['lr_mult']
                reverted += act_stats['reverted']
            if a.settle_mode and it >= a.critic_warmup:
                cr_idx = torch.nonzero(in_crisis_buf.reshape(-1) & dec_f, as_tuple=False).flatten()
                if len(cr_idx) >= 256:
                    with torch.no_grad():
                        cr_sel = cr_idx[torch.randperm(len(cr_idx), device=dev)[:2048]]
                        cr_nobs = nobs_f[cr_sel]
                        cr_targ = (r5_anchor if r5_anchor is not None else actor).mean_only(cr_nobs)
                        w_nobs_all = obs_norm(mocap_bank['walk_obs'])
                        w_act_all = mocap_bank['walk_act']
                    for _ in range(4):
                        wi = torch.randint(0, len(w_nobs_all), (256,), device=dev)
                        ci = torch.randint(0, len(cr_nobs), (256,), device=dev)
                        bc_loss = (
                            0.25 * (actor.mean_only(w_nobs_all[wi]) - w_act_all[wi]).square().mean()
                            + 0.35 * (actor.mean_only(cr_nobs[ci]) - cr_targ[ci]).square().mean()
                        )
                        a_opt.zero_grad(set_to_none=True)
                        bc_loss.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                        a_opt.step()
            if heartbeat is not None:
                heartbeat.beat()

            it += 1
            cur_mixed_scale[0], mf_cooldown, mf_iters_at_scale = step_mixed_scale_curriculum(
                mf_window, cur_mixed_scale[0], mf_cooldown, mf_iters_at_scale,
                scale_start=float(a.mixed_scale_start), scale_end=float(a.mixed_scale_end),
            )

            def _wr(key):
                tot, su = win_stats.get(key, (0, 0))
                return round(su / tot, 4) if tot > 0 else None

            row = dict(
                algo='gated_amp',
                iteration=it,
                steps=total_steps,
                decisions_per_s=round((roll_steps * n) / collect_s, 1),
                rew_mean=round(float(rew_buf.mean()), 3),
                rec_frac=round(float(np.mean(rec_vals)), 3),
                handback_n=handback_cnt,
                pc_hdf=(round(float(np.mean(pc_hdf_vals)), 3) if pc_hdf_vals else None),
                pc_ub=(round(float(np.mean(pc_ub_vals)), 1) if pc_ub_vals else None),
                pc_pz=(round(float(np.mean(pc_pz_vals)), 3) if pc_pz_vals else None),
                pc_vf=(round(float(np.mean(pc_vf_vals)), 2) if pc_vf_vals else None),
                pc_up=(round(float(np.mean(pc_up_vals)), 3) if pc_up_vals else None),
                pc_ch=(round(float(np.mean(pc_ch_vals)), 3) if pc_ch_vals else None),
                pc_calm_frac=(round(float(np.mean(pc_calm_vals)), 3) if pc_calm_vals else None),
                walk_amp_rew=(round(float(np.mean(walk_amp_vals)), 3) if walk_amp_vals else None),
                max_cs=max_cs,
                knee_rom=round(float(np.mean(knee_vals)), 3),
                foot_lift=round(float(np.mean(lift_vals)), 3),
                amp_rew=round(float(np.mean(amp_vals)), 3),
                amp_d_real=round(amp_stats['amp_d_real'], 3),
                amp_d_fake=round(amp_stats['amp_d_fake'], 3),
                vl=round(vl_sum / max(1, c_cnt), 5),
                kl=round(act_stats['kl'], 5),
                reverted=reverted,
                lr_mult=round(lr_mult, 4),
                mixed_scale=round(float(cur_mixed_scale[0]), 3),
                iters_at_scale=mf_iters_at_scale,
                cur_scale_mixed_n=len(mf_window),
                cur_scale_mixed_rate=(round(sum(mf_window) / len(mf_window), 4) if len(mf_window) > 0 else None),
                all_rate=_wr('all'),
                mixed_rate=_wr('mixed'),
                heavy_rate=_wr('heavy'),
                back_rate=_wr('back'),
                lateral_rate=_wr('lateral'),
                handoff_rate=_wr('handoff'),
                episodes={k: dict(n=v[0], survived=v[1]) for k, v in by_ep.items()},
                wall=round(time.monotonic() - started, 1),
            )
            if cuda:
                free_b, tot_b = torch.cuda.mem_get_info()
                row['vram_gb'] = round((tot_b - free_b) / 1e9, 2)
            log.write(json.dumps(row) + '\n'); log.flush()
            print(json.dumps(row), flush=True)

            for wk in win_stats:
                if win_stats[wk][0] >= 120:
                    win_stats[wk][0] //= 2
                    win_stats[wk][1] //= 2

            if cur_mixed_scale[0] > best_scale_seen + 1e-4:
                best_scale_seen = cur_mixed_scale[0]
                best_mf_rate = -1.0
                win_stats['mixed'] = [0, 0]
                save_ckpt('best_scale', it)
            cur_mx_r = (sum(mf_window) / len(mf_window)) if len(mf_window) >= 60 else None
            if it >= max(a.critic_warmup + 2, 4) and cur_mx_r is not None and cur_mx_r > best_mf_rate:
                best_mf_rate = cur_mx_r
                save_ckpt('best_rate', it)
            if a.settle_mode and it >= 10:
                pc_cf = row.get('pc_calm_frac')
                all_rt = row.get('all_rate') or 0.0
                if a.no_handback:
                    if all_rt >= 0.72 and pc_cf is not None and pc_cf > best_calm_frac:
                        best_calm_frac = pc_cf
                        save_ckpt('best_settle', it)
                else:
                    if handback_cnt > best_hb_cnt or (
                        handback_cnt == best_hb_cnt and all_rt >= 0.72 and pc_cf is not None and pc_cf > best_calm_frac
                    ):
                        best_hb_cnt = max(best_hb_cnt, handback_cnt)
                        if pc_cf is not None:
                            best_calm_frac = max(best_calm_frac, pc_cf)
                        save_ckpt('best_settle', it)
            if it % max(1, a.save_every) == 0 or time.monotonic() - last_save > 60 * a.save_minutes:
                save_ckpt(f'{it:05d}', it)
                last_save = time.monotonic()

        save_ckpt('final', it)
    finally:
        if saved_last != it:
            save_ckpt('final', it)
        if heartbeat is not None:
            heartbeat.close()


def _run_batched_gated_eval(
    ck: dict,
    base_ckpt: Path,
    model,
    struct: SkeletonStructure,
    mapper: MuscleMapper,
    key_ids: list[int],
    states: dict,
    command: np.ndarray,
    body_id: dict[str, int],
    cases_list: list[dict],
    pool: ThreadPoolExecutor,
    dev: torch.device,
    *,
    no_handback: bool = False,
    force_handback: bool = False,
) -> list[dict]:
    from human_fly.common_evaluation import DT, HORIZON, failure_outcome, should_continue
    from scripts.gpu_dapg import load_graph_student

    base_student = load_graph_student(base_ckpt, arithmetic=('dense' if dev.type == 'cuda' else 'sparse')).to(dev).eval()
    obs_norm = RunningObsNorm(OBS_DIM).to(dev).eval()
    obs_norm.load_state_dict(ck['obs_norm_state_dict'])
    actor = LatticeActor().to(dev).eval()
    actor.load_state_dict(ck['actor_state_dict'])

    n = len(cases_list)
    clean_ticks = 999999 if no_handback else (12 if force_handback else int(ck.get('clean_exit_ticks', 18)))
    ramp_ticks = 12 if force_handback else int(ck.get('ramp_ticks', 15))
    settle_clean = True if force_handback else bool(ck.get('settle_clean', False))
    ctrl = GatedHierRecoveryController(
        n, base_student, actor, obs_norm, mapper, struct,
        alpha_smooth=float(ck.get('alpha_smooth', 0.65)),
        clean_exit_ticks=clean_ticks,
        ramp_ticks=ramp_ticks,
        yaw_compass=bool(ck.get('yaw_compass', False)),
        settle_clean=settle_clean,
        device=dev,
    )
    sims = [StandaloneCaseSim(model, key_ids, states, command, body_id, c) for c in cases_list]
    floor_z = float(model.geom_pos[model.geom('floor').id, 2])
    tr_id, cr_id = body_id['toes_r'], body_id['calcn_r']
    tl_id, cl_id = body_id['toes_l'], body_id['calcn_l']
    knee_r_q = int(struct.indep_qpos_idx[struct.indep_names.index('knee_angle_r')])
    knee_l_q = int(struct.indep_qpos_idx[struct.indep_names.index('knee_angle_l')])

    init_x = [float(s.view.qpos[0]) for s in sims]
    knee_min = [min(float(s.view.qpos[knee_r_q]), float(s.view.qpos[knee_l_q])) for s in sims]
    knee_max = [max(float(s.view.qpos[knee_r_q]), float(s.view.qpos[knee_l_q])) for s in sims]
    foot_lift_max = [0.0] * n
    rec_ticks = [0] * n
    rec_hist = [[] for _ in range(n)]
    post_hist = [[] for _ in range(n)]
    active = list(range(n))

    def _sample(s: StandaloneCaseSim):
        raw = s.priv_obs_2314()
        q = s.view.qpos.astype(np.float32)
        v = s.view.qvel.astype(np.float32)
        al = s.view.actuator_length.astype(np.float32)
        av = s.view.actuator_velocity.astype(np.float32)
        jm = extract_cpu_moment(model, s.view)
        xp = s.view.xpos
        fc4 = np.array([xp[tr_id, 2] - floor_z, xp[cr_id, 2] - floor_z, xp[tl_id, 2] - floor_z, xp[cl_id, 2] - floor_z], dtype=np.float32)
        return raw, q, v, al, av, jm, fc4

    with torch.inference_mode():
        while active:
            batch = list(pool.map(_sample, [sims[i] for i in active]))
            raw_t = torch.from_numpy(np.stack([b[0] for b in batch])).to(dev)
            q_t = torch.from_numpy(np.stack([b[1] for b in batch])).to(dev)
            v_t = torch.from_numpy(np.stack([b[2] for b in batch])).to(dev)
            al_t = torch.from_numpy(np.stack([b[3] for b in batch])).to(dev)
            av_t = torch.from_numpy(np.stack([b[4] for b in batch])).to(dev)
            jm_t = torch.from_numpy(np.stack([b[5] for b in batch])).to(dev)
            fc4_t = torch.from_numpy(np.stack([b[6] for b in batch])).to(dev)
            act_t = torch.as_tensor(active, device=dev, dtype=torch.long)

            res = ctrl.step_batch(raw_t, q_t, v_t, al_t, av_t, jm_t, fc4_t, active_idx=act_t, sample_dist=False)
            act_700 = res['actions'].cpu().numpy()
            rec_np = res['in_rec'].cpu().numpy()
            hn_b = torch.hypot(raw_t[:, 1], raw_t[:, 3]).clamp_min(1e-6)
            ch_b, sh_b = raw_t[:, 1] / hn_b, raw_t[:, 3] / hn_b
            hdf_b = (ch_b * raw_t[:, 2274] + sh_b * raw_t[:, 2275]).cpu().numpy()
            hdl_b = (-sh_b * raw_t[:, 2274] + ch_b * raw_t[:, 2275]).cpu().numpy()
            pz_b = raw_t[:, 0].cpu().numpy()
            up_b = raw_t[:, 6].cpu().numpy()
            ub_b = torch.linalg.vector_norm(base_student.normalize(raw_t[:, :2304])[:, 122:171], dim=-1).cpu().numpy()
            for idx_w, r_flag, up_v, hdf_v, ub_v, pz_v, hdl_v in zip(active, rec_np, up_b, hdf_b, ub_b, pz_b, hdl_b):
                s = sims[idx_w]
                if s.first_fall_tick is None:
                    rec_hist[idx_w].append(bool(r_flag))
                    post_hist[idx_w].append((float(up_v), float(hdf_v), float(ub_v), float(pz_v), float(hdl_v)))
                    if bool(r_flag):
                        rec_ticks[idx_w] += 1
                    kr, kl = float(s.view.qpos[knee_r_q]), float(s.view.qpos[knee_l_q])
                    knee_min[idx_w] = min(knee_min[idx_w], kr, kl)
                    knee_max[idx_w] = max(knee_max[idx_w], kr, kl)
                    fl_m = max(float(s.view.xpos[tr_id, 2] - floor_z), float(s.view.xpos[tl_id, 2] - floor_z))
                    foot_lift_max[idx_w] = max(foot_lift_max[idx_w], fl_m)

            list(pool.map(lambda item: item[0].step_one(item[1]), zip([sims[i] for i in active], act_700)))
            active = [i for i in active if should_continue(sims[i].tick, sims[i].first_fall_tick, HORIZON)]

    rows = []
    for i_w, s in enumerate(sims):
        out = failure_outcome(s.first_failure, None, s.tick * DT, HORIZON * DT)
        t_surv = HORIZON * DT if s.first_failure is None else float(s.first_failure)
        rh = rec_hist[i_w]
        first_rec = next((k for k, rv in enumerate(rh) if rv), None)
        hb_tick = None
        if first_rec is not None and not out['event']:
            for k in range(first_rec + 1, len(rh)):
                if not rh[k]:
                    tail = rh[k:min(len(rh), k + 100)]
                    if not any(tail) and (k + 100 <= len(rh) or len(rh) - k >= 25):
                        hb_tick = k
                        break
        hb_s = round((hb_tick - first_rec) * DT, 2) if (hb_tick is not None and first_rec is not None) else None
        settled_to_walk = bool((not out['event']) and (first_rec is None or hb_tick is not None))
        ph = post_hist[i_w]
        post_slice = ph[first_rec + 150:] if (first_rec is not None and not out['event'] and len(ph) > first_rec + 150) else []
        post_up = round(float(np.mean([p[0] for p in post_slice])), 3) if post_slice else None
        post_hdf = round(float(np.mean([p[1] for p in post_slice])), 3) if post_slice else None
        post_ub = round(float(np.mean([p[2] for p in post_slice])), 1) if post_slice else None
        post_pz = round(float(np.mean([p[3] for p in post_slice])), 3) if post_slice else None
        post_upright_frac = (
            round(float(np.mean([
                (p[0] > 0.96) and (-0.13 < p[1] < 0.04) and (abs(p[4]) < 0.055) and (p[2] < 13.5) and (p[3] > 0.86)
                for p in post_slice
            ])), 3)
            if post_slice else None
        )
        rows.append(dict(
            id=s.case['id'],
            condition=s.case['condition'],
            survived=(not out['event']),
            settled_to_walk=settled_to_walk,
            time_to_handback_s=hb_s,
            post_up=post_up,
            post_hdf=post_hdf,
            post_ub=post_ub,
            post_pz=post_pz,
            post_upright_frac=post_upright_frac,
            reason=out['reason'],
            t_end=round(t_surv, 2),
            disp_x=round(float(s.view.qpos[0] - init_x[i_w]), 2),
            knee_rom=round(knee_max[i_w] - knee_min[i_w], 3),
            foot_lift=round(foot_lift_max[i_w], 3),
            min_foot_rel_x=round(s.min_foot_rel_x, 3),
            max_hand_span=round(s.max_hand_span, 3),
            max_crossover=round(s.max_crossover, 3),
            max_yaw_deg=round(s.max_yaw_deg, 1),
            rec_frac=round(rec_ticks[i_w] / max(1, s.tick), 4),
        ))
    return rows


def _eval_v2_main(a):
    import mujoco
    from human_fly.free_mocap import BODY
    from human_fly.mocap_learning import rate_command

    torch.set_num_threads(a.threads)
    dev = torch.device('cuda' if a.device.startswith('cuda') else 'cpu')
    sel_ids = {r['id'] for r in json.loads(Path(a.selection_report).read_text())['rows']}
    conds = [c.strip() for c in a.conditions.split(',') if c.strip()]
    cond_set = set(conds)
    all_cases = json.loads(Path(a.cases_json).read_text())['cases']
    cases = [c for c in all_cases if c['id'] in sel_ids and c['condition'] in cond_set]
    calm_cases = [c for c in all_cases if c['id'] in sel_ids and c['condition'] == 'calm']

    model = mujoco.MjModel.from_binary_path(str(BODY))
    struct = extract_skeleton_structure(model)
    mapper = MuscleMapper(struct, reg=1e-3, n_iters=a.mapper_iters, compensate_passive=True).to(dev)
    with np.load(a.init_states_npz) as z:
        key_ids = z['key_body_ids'].tolist()
        states = {k: z[k].copy() for k in z.files if k != 'key_body_ids'}
    command = rate_command('walk_forward', (1.0, 0.0), 1.0)
    body_id = {model.body(i).name: i for i in range(model.nbody)}

    seen, ckpts = set(), []
    for p in a.teacher_ckpt:
        rp = str(Path(p).resolve())
        if rp not in seen and Path(p).exists():
            seen.add(rp)
            ckpts.append(Path(p))

    results = {}
    best_ckpt, best_score = None, (-1, -1.0, -1)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for ck_path in ckpts:
            ck = torch.load(ck_path, map_location='cpu', weights_only=False)
            t0 = time.monotonic()
            rows = _run_batched_gated_eval(
                ck, a.base_ckpt, model, struct, mapper, key_ids, states, command, body_id, cases, pool, dev,
                no_handback=a.no_handback, force_handback=a.force_handback,
            )
            dt_s = time.monotonic() - t0
            summary = {}
            for c_nm in conds:
                sub = [r for r in rows if r['condition'] == c_nm]
                if not sub:
                    continue
                hbs = [r['time_to_handback_s'] for r in sub if r['time_to_handback_s'] is not None]
                pups = [r['post_up'] for r in sub if r.get('post_up') is not None]
                phdfs = [r['post_hdf'] for r in sub if r.get('post_hdf') is not None]
                pubs = [r['post_ub'] for r in sub if r.get('post_ub') is not None]
                ppzs = [r['post_pz'] for r in sub if r.get('post_pz') is not None]
                pufrs = [r['post_upright_frac'] for r in sub if r.get('post_upright_frac') is not None]
                summary[c_nm] = dict(
                    survived=int(sum(r['survived'] for r in sub)),
                    settled=int(sum(r['settled_to_walk'] for r in sub)),
                    total=len(sub),
                    med_hb_s=round(float(np.median(hbs)), 2) if hbs else None,
                    post_up=round(float(np.mean(pups)), 3) if pups else None,
                    post_hdf=round(float(np.mean(phdfs)), 3) if phdfs else None,
                    post_ub=round(float(np.mean(pubs)), 1) if pubs else None,
                    post_pz=round(float(np.mean(ppzs)), 3) if ppzs else None,
                    post_upright_frac=round(float(np.mean(pufrs)), 3) if pufrs else None,
                    mean_t=round(float(np.mean([r['t_end'] for r in sub])), 2),
                    rec_frac=round(float(np.mean([r['rec_frac'] for r in sub])), 3),
                    disp_x=round(float(np.mean([r['disp_x'] for r in sub])), 2),
                    knee_rom=round(float(np.mean([r['knee_rom'] for r in sub])), 3),
                    foot_lift=round(float(np.mean([r['foot_lift'] for r in sub])), 3),
                    foot_x=round(float(np.mean([r['min_foot_rel_x'] for r in sub])), 3),
                    hand_span=round(float(np.mean([r['max_hand_span'] for r in sub])), 3),
                    xover=round(float(np.mean([r['max_crossover'] for r in sub])), 3),
                    yaw=round(float(np.mean([r['max_yaw_deg'] for r in sub])), 1),
                )
            tot_surv = int(sum(r['survived'] for r in rows))
            tot_set_trig = int(sum(1 for r in rows if r['settled_to_walk'] and r['time_to_handback_s'] is not None))
            mx_surv = summary.get('mixed', {}).get('survived', 0)
            upr_vals = [r['post_upright_frac'] for r in rows if r.get('post_upright_frac') is not None]
            mean_upr = round(float(np.mean(upr_vals)), 3) if upr_vals else 0.0
            if (tot_surv, mean_upr, mx_surv) > best_score:
                best_score = (tot_surv, mean_upr, mx_surv)
                best_ckpt = ck_path
            name = f'{ck_path.parent.name}/{ck_path.name}' if len(ckpts) > 1 else ck_path.name
            results[name] = dict(
                ckpt=str(ck_path), iteration=ck.get('iteration'), steps=ck.get('steps'),
                mixed_scale=ck.get('mixed_scale'), eval_s=round(dt_s, 1),
                total_survived=tot_surv, total_settled_trig=tot_set_trig, mean_post_upright_frac=mean_upr, total_cases=len(rows), summary=summary, rows=rows,
            )
            print(f"\n=== {name} (it={ck.get('iteration')} | {dt_s:.1f}s) | TOTAL {tot_surv}/{len(rows)} | settled_trig={tot_set_trig} | upr={mean_upr:.3f} ===", flush=True)
            for c_nm, st_c in summary.items():
                hb_str = f"hb={st_c['med_hb_s']:4.2f}s" if st_c.get('med_hb_s') is not None else 'hb= none'
                pu_str = (
                    f"up={st_c['post_up']:.3f} hdf={st_c['post_hdf']:+.3f} ub={st_c['post_ub']:4.1f} pz={st_c['post_pz']:.3f} upr={st_c['post_upright_frac']:.2f}"
                    if st_c.get('post_up') is not None else 'up=  -   hdf=  -    ub= -   pz=  -   upr= -  '
                )
                print(
                    f"  {c_nm:8s}: {st_c['survived']:2d}/{st_c['total']:2d} (set={st_c['settled']:2d} {hb_str} {pu_str}) | mean_t={st_c['mean_t']:5.2f}s | rec={st_c['rec_frac']:.3f} "
                    f"| disp_x={st_c['disp_x']:+5.2f}m | knee={st_c['knee_rom']:.2f} | lift={st_c['foot_lift']:.3f}m "
                    f"| foot_x={st_c['foot_x']:+.3f}m | span={st_c['hand_span']:.3f}m | xover={st_c['xover']:+.3f}m | yaw={st_c['yaw']:5.1f}deg",
                    flush=True,
                )

        if a.showcase_json is not None and best_ckpt is not None:
            ck = torch.load(best_ckpt, map_location='cpu', weights_only=False)
            sh_cases = _build_heavy_showcase_cases(calm_cases)
            sh_rows = _run_batched_gated_eval(
                ck, a.base_ckpt, model, struct, mapper, key_ids, states, command, body_id, sh_cases, pool, dev,
                no_handback=a.no_handback, force_handback=a.force_handback,
            )
            sh_surv = int(sum(r['survived'] for r in sh_rows))
            sh_set = int(sum(r['settled_to_walk'] for r in sh_rows))
            a.showcase_json.parent.mkdir(parents=True, exist_ok=True)
            a.showcase_json.write_text(json.dumps(dict(ckpt=str(best_ckpt), survived=sh_surv, settled=sh_set, total=len(sh_rows), rows=sh_rows), indent=2))
            print(f"\n=== Heavy Showcase ({best_ckpt.name}) | {sh_surv}/{len(sh_rows)} survived | {sh_set}/{len(sh_rows)} settled ===", flush=True)
            for r in sh_rows:
                hb_s = f"{r['time_to_handback_s']:4.2f}s" if r['time_to_handback_s'] is not None else ' none'
                pu_s = (
                    f"up={r['post_up']:.3f} hdf={r['post_hdf']:+.3f} ub={r['post_ub']:4.1f} pz={r['post_pz']:.3f} upr={r['post_upright_frac']:.2f}"
                    if r.get('post_up') is not None else ''
                )
                print(
                    f"  {r['id']:28s}: {r['reason']:14s} t={r['t_end']:5.2f}s set={int(r['settled_to_walk'])} hb={hb_s} disp={r['disp_x']:+5.2f}m "
                    f"knee={r['knee_rom']:.2f} lift={r['foot_lift']:.3f}m yaw={r['max_yaw_deg']:5.1f}deg {pu_s}",
                    flush=True,
                )

    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(results, indent=2))
    print(f'\nWrote eval summary -> {a.out_json}', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('bc-recovery', 'train', 'eval-v2'), default='train')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cloud-unthrottled', action='store_true')
    p.add_argument('--settle-mode', action='store_true')
    p.add_argument('--no-handback', action='store_true')
    p.add_argument('--force-handback', action='store_true')
    p.add_argument('--base-ckpt', type=Path, default=None)
    p.add_argument('--resume-ckpt', type=Path, default=None)
    p.add_argument('--reset-amp-disc', action='store_true')
    p.add_argument('--omni-clips-npz', type=Path, default=None)
    p.add_argument('--walk-clip-npz', type=Path, default=None)
    p.add_argument('--templates-npz', type=Path, default=None)
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--worlds', type=int, default=1024)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--horizon', type=int, default=1500)
    p.add_argument('--alpha-smooth', type=float, default=0.65)
    p.add_argument('--mapper-iters', type=int, default=15)
    p.add_argument('--mix-gated', default='mixed:0.50,heavy:0.25,back:0.15,lateral:0.05,handoff:0.05')
    p.add_argument('--iterations', type=int, default=1000)
    p.add_argument('--seconds', type=float, default=3600.0)
    p.add_argument('--bc-epochs', type=int, default=45)
    p.add_argument('--lr', type=float, default=2.0e-4)
    p.add_argument('--critic-lr', type=float, default=5.0e-4)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=2048)
    p.add_argument('--critic-warmup', type=int, default=2)
    p.add_argument('--mixed-scale-start', type=float, default=0.45)
    p.add_argument('--mixed-scale-end', type=float, default=1.00)
    p.add_argument('--save-every', type=int, default=20)
    p.add_argument('--save-minutes', type=float, default=6.0)
    p.add_argument('--pause-ms', type=float, default=9.0)
    p.add_argument('--substep-pause-ms', type=float, default=3.5)
    p.add_argument('--warp-limit', type=float, default=4.2e9)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261207)

    p.add_argument('--teacher-ckpt', nargs='+', type=Path)
    p.add_argument('--cases-json', type=Path)
    p.add_argument('--selection-report', type=Path)
    p.add_argument('--init-states-npz', type=Path)
    p.add_argument('--conditions', default='mixed,back,lateral,calm,wind')
    p.add_argument('--out-json', type=Path)
    p.add_argument('--showcase-json', type=Path, default=None)
    return p.parse_args()


def main():
    a = parse_args()
    if a.mode == 'bc-recovery':
        if any(x is None for x in (a.omni_clips_npz, a.walk_clip_npz, a.out)):
            raise ValueError('bc-recovery requires --omni-clips-npz, --walk-clip-npz, --out')
        _bc_recovery_main(a)
    elif a.mode == 'train':
        if any(x is None for x in (a.base_ckpt, a.omni_clips_npz, a.walk_clip_npz, a.templates_npz, a.out)):
            raise ValueError('train requires --base-ckpt, --omni-clips-npz, --walk-clip-npz, --templates-npz, --out')
        _train_main(a)
    else:
        if any(x is None for x in (a.base_ckpt, a.teacher_ckpt, a.cases_json, a.selection_report, a.init_states_npz, a.out_json)):
            raise ValueError('eval-v2 requires --base-ckpt, --teacher-ckpt, --cases-json, --selection-report, --init-states-npz, --out-json')
        _eval_v2_main(a)


if __name__ == '__main__':
    main()
