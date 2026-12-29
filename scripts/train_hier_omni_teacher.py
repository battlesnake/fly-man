"""Hierarchical 37-DOF Omnidirectional RL Teacher (`FastTD3+SimbaV2` & `PPO+Lattice`).

Drives the full 700-muscle `MS-Human-700` model through `human_fly.muscle_mapper.MuscleMapper`
using MuJoCo-Warp's live Jacobian (`d.actuator_moment`) and exact Hill active/passive curves:
- Phase 2A (`--phase 2a`): Pelvis-heading-canonical omnidirectional walking, quiet standing,
  backward stepping, sidestepping, turning, and moderate pushes.
- Phase 2B (`--phase 2b`): Full-strength 1..5-pulse `mixed` disturbances + Heavy `head_neck`
  punches & shoves + KINESIS-style negative mining with survival-first rewards.
- Supports both `--algo fasttd3` (`FastTD3 + SimbaV2` twin C51 critics + AR(1) noise) and
  `--algo ppo_lattice` (`PPO + Lattice` correlated multivariate Gaussian policy).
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.train_hier_omni_teacher', *sys.argv[1:]], _env)

import argparse
from concurrent.futures import ThreadPoolExecutor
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
from scripts.train_hybrid_teacher import is_recovery_state_v3
from scripts.train_standalone_teacher import (
    V3_CONDITIONS,
    StandaloneCaseSim,
    _build_heavy_showcase_cases,
    _schedule_aux_v3,
    parse_mix_v3,
)

OBS_DIM = 163
ACT_DIM = 37
V_MIN = -80.0
V_MAX = 500.0
NUM_ATOMS = 101

_DEFAULT_POSE = {
    'hip_flexion_r': 0.12,
    'knee_angle_r': 0.12,
    'ankle_angle_r': 0.02,
    'hip_flexion_l': 0.12,
    'knee_angle_l': 0.12,
    'ankle_angle_l': 0.02,
    'shoulder_elv_r': 0.15,
    'elbow_flexion_r': 0.35,
    'shoulder_elv_l': 0.15,
    'elbow_flexion_l': 0.35,
}


def build_default_pose_and_spans(struct: SkeletonStructure) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(q_default, pos_span, neg_span, q_half_range)` for the 37 independent DOFs."""
    q_def = struct.qpos0[struct.indep_qpos_idx].astype(np.float32).copy()
    for i, nm in enumerate(struct.indep_names):
        if nm in _DEFAULT_POSE:
            q_def[i] = float(np.clip(_DEFAULT_POSE[nm], struct.jnt_lo[i], struct.jnt_hi[i]))
    pos_span = np.maximum(struct.jnt_hi - q_def, 0.05) * 0.90
    neg_span = np.maximum(q_def - struct.jnt_lo, 0.05) * 0.90
    half_rng = np.maximum(0.5 * (struct.jnt_hi - struct.jnt_lo), 0.15).astype(np.float32)
    return q_def, pos_span.astype(np.float32), neg_span.astype(np.float32), half_rng


def actions_to_qdes(
    a_filt: torch.Tensor,
    q_def: torch.Tensor,
    pos_span: torch.Tensor,
    neg_span: torch.Tensor,
    jnt_lo: torch.Tensor,
    jnt_hi: torch.Tensor,
) -> torch.Tensor:
    """Asymmetric zero-dead-zone mapping from `[-1, 1]^37` to `[jnt_lo, jnt_hi]`."""
    a = a_filt.clamp(-1.0, 1.0)
    delta = torch.where(a >= 0.0, a * pos_span, a * neg_span)
    return (q_def + delta).clamp(jnt_lo, jnt_hi)


def qdes_to_actions(
    q_des: torch.Tensor,
    q_def: torch.Tensor,
    pos_span: torch.Tensor,
    neg_span: torch.Tensor,
) -> torch.Tensor:
    """Exact inverse of `actions_to_qdes` clamped to `[-1, 1]^37`."""
    delta = q_des - q_def
    raw = torch.where(delta >= 0.0, delta / pos_span.clamp_min(1e-4), delta / neg_span.clamp_min(1e-4))
    return raw.clamp(-1.0, 1.0)


def pelvis_heading_cs(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Singularity-free horizontal heading `(c, s)` immune to 360-degree pitch/side-lying inversions."""
    r00, r10 = raw[..., 1], raw[..., 3]
    r01, r11, r20, r21 = raw[..., 2], raw[..., 4], raw[..., 5], raw[..., 6]
    # col2 = col0 x col1 gives pelvis local right axis; (-col2_y, +col2_x) stays constant through pitch rolls.
    c2x = r10 * r21 - r20 * r11
    c2y = r20 * r01 - r00 * r21
    hx_alt = -c2y
    hy_alt = c2x
    # When lying sideways (r21 near 0 and (-c2y, c2x) near 0), fall back to pelvis up-axis XY projection.
    alt_n = torch.hypot(hx_alt, hy_alt)
    side_m = alt_n < 0.20
    hx_alt = torch.where(side_m, r01, hx_alt)
    hy_alt = torch.where(side_m, r11, hy_alt)
    w_up = ((r21 - 0.25) / 0.35).clamp(0.0, 1.0)
    hx = w_up * r00 + (1.0 - w_up) * hx_alt
    hy = w_up * r10 + (1.0 - w_up) * hy_alt
    hn = torch.hypot(hx, hy).clamp_min(1e-6)
    return hx / hn, hy / hn


def compute_hier_obs(
    raw_2314: torch.Tensor,
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    indep_qpos_idx: torch.Tensor,
    indep_dof_idx: torch.Tensor,
    q_def: torch.Tensor,
    q_half_rng: torch.Tensor,
    foot_clr_4: torch.Tensor,
    a_prev: torch.Tensor,
    vel_cmd_3: torch.Tensor,
    cue_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact 163-D pelvis-heading-canonical hierarchical observation + `(c_yaw, s_yaw)`."""
    raw = raw_2314[..., :2304]
    c, s = pelvis_heading_cs(raw)

    pelv_z = raw[..., 0:1]
    r01, r11, r20, r21 = raw[..., 2], raw[..., 4], raw[..., 5], raw[..., 6]
    c_r01 = c * r01 + s * r11
    c_r11 = -s * r01 + c * r11
    orient_4 = torch.stack((c_r01, c_r11, r21, r20), dim=-1)

    vel6 = raw[..., 86:92]
    v_fwd = c * vel6[..., 0] + s * vel6[..., 1]
    v_lat = -s * vel6[..., 0] + c * vel6[..., 1]
    w_roll = c * vel6[..., 3] + s * vel6[..., 4]
    w_pitch = -s * vel6[..., 3] + c * vel6[..., 4]
    v_body_3 = torch.stack((v_fwd, v_lat, vel6[..., 2]), dim=-1)
    w_body_3 = torch.stack((w_roll, w_pitch, vel6[..., 5]), dim=-1)

    q_indep = ((qpos[..., indep_qpos_idx].float() - q_def) / q_half_rng).clamp(-4.0, 4.0)
    qd_indep = (qvel[..., indep_dof_idx].float() / 10.0).clamp(-5.0, 5.0)

    lm = raw[..., 2271:2289].reshape(*raw.shape[:-1], 6, 3)
    lx, ly, lz = lm[..., 0], lm[..., 1], lm[..., 2]
    lm_body = torch.stack((c.unsqueeze(-1) * lx + s.unsqueeze(-1) * ly, -s.unsqueeze(-1) * lx + c.unsqueeze(-1) * ly, lz), dim=-1)
    lm_18 = lm_body.reshape(*raw.shape[:-1], 18)

    r_st = (torch.minimum(foot_clr_4[..., 0], foot_clr_4[..., 1]) < 0.038).float()
    l_st = (torch.minimum(foot_clr_4[..., 2], foot_clr_4[..., 3]) < 0.038).float()
    clr_4 = (foot_clr_4 / 0.20).clamp(-0.5, 2.0)
    foot_6 = torch.cat((r_st.unsqueeze(-1), l_st.unsqueeze(-1), clr_4), dim=-1)

    r_rel, l_rel = lm[..., 2, :], lm[..., 3, :]
    w_r = torch.sigmoid((l_rel[..., 2] - r_rel[..., 2]) / 0.018)
    sup_xy = w_r.unsqueeze(-1) * r_rel[..., :2] + (1.0 - w_r).unsqueeze(-1) * l_rel[..., :2]
    xcom_w = -sup_xy + vel6[..., :2] / 3.132
    xcom_fwd = c * xcom_w[..., 0] + s * xcom_w[..., 1]
    xcom_lat = -s * xcom_w[..., 0] + c * xcom_w[..., 1]
    xcom_2 = torch.stack((xcom_fwd, xcom_lat), dim=-1)

    yaw_cue_2 = torch.stack((1.0 - c, s), dim=-1) * cue_mask.unsqueeze(-1)

    frc = raw_2314[..., 2304:2307]
    imp = raw_2314[..., 2307:2310]
    boh = raw_2314[..., 2310:2314]
    f_body = torch.stack((c * frc[..., 0] + s * frc[..., 1], -s * frc[..., 0] + c * frc[..., 1], frc[..., 2]), dim=-1) / 100.0
    i_body = torch.stack((c * imp[..., 0] + s * imp[..., 1], -s * imp[..., 0] + c * imp[..., 1], imp[..., 2]), dim=-1) / 50.0

    obs_163 = torch.cat((
        pelv_z, orient_4, v_body_3, w_body_3, q_indep, qd_indep, lm_18, foot_6,
        xcom_2, a_prev, vel_cmd_3, yaw_cue_2, f_body, i_body, boh,
    ), dim=-1)
    return obs_163, c, s


class RunningObsNorm(nn.Module):
    """Online Welford observation normalizer saved cleanly in checkpoints."""

    def __init__(self, dim: int = OBS_DIM):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim, dtype=torch.float32))
        self.register_buffer('var', torch.ones(dim, dtype=torch.float32))
        self.register_buffer('count', torch.tensor(1e-4, dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        xf = x.float()
        if xf.numel() == 0:
            return
        b_cnt = xf.shape[0]
        b_mean = xf.mean(dim=0)
        b_var = xf.var(dim=0, unbiased=False) if b_cnt > 1 else torch.zeros_like(b_mean)
        tot = float(self.count.item()) + b_cnt
        delta = b_mean - self.mean
        new_mean = self.mean + delta * (b_cnt / tot)
        m_a = self.var * float(self.count.item())
        m_b = b_var * b_cnt
        m2 = m_a + m_b + delta.square() * (float(self.count.item()) * b_cnt / tot)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot).clamp_min(1e-4))
        self.count.fill_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x.float() - self.mean) / self.var.clamp_min(1e-4).sqrt()).clamp(-10.0, 10.0)


class SimbaBlock(nn.Module):
    """Residual inverted-bottleneck block from SimbaV2."""

    def __init__(self, width: int = 512):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, 2 * width)
        self.fc2 = nn.Linear(2 * width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(F.silu(self.fc1(self.norm(x))))
        return x + h


class FastTD3Actor(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, width: int = 512):
        super().__init__()
        self.in_proj = nn.Linear(obs_dim, width)
        self.blocks = nn.Sequential(SimbaBlock(width), SimbaBlock(width))
        self.out_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, act_dim)
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, norm_obs: torch.Tensor) -> torch.Tensor:
        h = self.out_norm(self.blocks(self.in_proj(norm_obs)))
        return torch.tanh(self.head(h))


class C51QNet(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, width: int = 512, num_atoms: int = NUM_ATOMS):
        super().__init__()
        self.in_proj = nn.Linear(obs_dim + act_dim, width)
        self.blocks = nn.Sequential(SimbaBlock(width), SimbaBlock(width))
        self.out_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, num_atoms)

    def forward(self, norm_obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        h = self.out_norm(self.blocks(self.in_proj(torch.cat((norm_obs, act), dim=-1))))
        return self.head(h)


class TwinC51Critic(nn.Module):
    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        width: int = 512,
        num_atoms: int = NUM_ATOMS,
        v_min: float = V_MIN,
        v_max: float = V_MAX,
    ):
        super().__init__()
        self.q1 = C51QNet(obs_dim, act_dim, width, num_atoms)
        self.q2 = C51QNet(obs_dim, act_dim, width, num_atoms)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.num_atoms = int(num_atoms)
        self.register_buffer('support', torch.linspace(v_min, v_max, num_atoms, dtype=torch.float32))

    def logits(self, norm_obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(norm_obs, act), self.q2(norm_obs, act)


class LatticeActor(nn.Module):
    """Correlated multivariate Gaussian policy over 64-D latent + 37-D diagonal noise."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, latent_dim: int = 64):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.latent_dim = latent_dim
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(latent_dim, act_dim)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.05)
        nn.init.zeros_(self.mean_head.bias)
        self.log_std_h = nn.Parameter(torch.full((latent_dim,), math.log(0.30)))
        self.log_std_a = nn.Parameter(torch.full((act_dim,), math.log(0.22)))
        self._mirror_enabled = False
        self._asym_low_enabled = False

    def set_mirror_maps(
        self,
        obs_perm: torch.Tensor,
        obs_sign: torch.Tensor,
        act_perm: torch.Tensor,
        act_sign: torch.Tensor,
        asym_low_gate: tuple[float, float, float, float] | list[float] | None = None,
    ) -> None:
        """Enable exact L/R mirror-equivariant policy evaluation `0.5*(pi(o) + M(pi(M(o))))`."""
        dev = self.mean_head.weight.device
        self.register_buffer('m_obs_perm', obs_perm.to(dev, dtype=torch.long), persistent=False)
        self.register_buffer('m_obs_sign', obs_sign.to(dev, dtype=torch.float32), persistent=False)
        self.register_buffer('m_act_perm', act_perm.to(dev, dtype=torch.long), persistent=False)
        self.register_buffer('m_act_sign', act_sign.to(dev, dtype=torch.float32), persistent=False)
        self._mirror_enabled = True
        if asym_low_gate is not None:
            m0, s0, m3, s3 = [float(v) for v in asym_low_gate]
            self._asym_m0 = m0
            self._asym_s0 = s0
            self._asym_m3 = m3
            self._asym_s3 = s3
            self._asym_low_enabled = True
        else:
            self._asym_low_enabled = False

    def _raw_mean(self, norm_obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mean_head(self.trunk(norm_obs)))

    def mean_only(self, norm_obs: torch.Tensor) -> torch.Tensor:
        if not self._mirror_enabled:
            return self._raw_mean(norm_obs)
        m1 = self._raw_mean(norm_obs)
        obs_m = norm_obs[..., self.m_obs_perm] * self.m_obs_sign
        m2 = self._raw_mean(obs_m)[..., self.m_act_perm] * self.m_act_sign
        if not self._asym_low_enabled:
            return 0.5 * (m1 + m2)
        pz = norm_obs[..., 0] * self._asym_s0 + self._asym_m0
        up = norm_obs[..., 3] * self._asym_s3 + self._asym_m3
        w_sym = ((pz - 0.58) / 0.14).clamp(0.0, 1.0) * ((up - 0.62) / 0.16).clamp(0.0, 1.0)
        return m1 + 0.5 * w_sym.unsqueeze(-1) * (m2 - m1)

    def dist(self, norm_obs: torch.Tensor) -> torch.distributions.MultivariateNormal:
        loc = self.mean_only(norm_obs)
        w = self.mean_head.weight.detach()  # (37, 64)
        var_h = torch.exp(2.0 * self.log_std_h.clamp(-3.5, 0.5))
        var_a = torch.exp(2.0 * self.log_std_a.clamp(-3.5, 0.0)) + 1e-4
        sigma = (w * var_h.unsqueeze(0)) @ w.T + torch.diag(var_a)
        tril = torch.linalg.cholesky(sigma)
        return torch.distributions.MultivariateNormal(loc=loc, scale_tril=tril)


class LatticeValueNet(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(self, norm_obs: torch.Tensor) -> torch.Tensor:
        return 100.0 * self.net(norm_obs)[..., 0]


class GPUReplayBuffer:
    """Compact fp16/fp32 circular GPU replay buffer tracking true terminals separately from truncations."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.empty((capacity, obs_dim), dtype=torch.float16, device=device)
        self.next_obs = torch.empty((capacity, obs_dim), dtype=torch.float16, device=device)
        self.act = torch.empty((capacity, act_dim), dtype=torch.float16, device=device)
        self.rew = torch.empty((capacity,), dtype=torch.float32, device=device)
        self.term = torch.empty((capacity,), dtype=torch.bool, device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add_batch(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        term: torch.Tensor,
    ) -> None:
        n = len(obs)
        if n == 0:
            return
        if self.ptr + n <= self.capacity:
            sl = slice(self.ptr, self.ptr + n)
            self.obs[sl].copy_(obs.half())
            self.act[sl].copy_(act.half())
            self.rew[sl].copy_(rew.float())
            self.next_obs[sl].copy_(next_obs.half())
            self.term[sl].copy_(term.bool())
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.obs[self.ptr:].copy_(obs[:first].half())
            self.act[self.ptr:].copy_(act[:first].half())
            self.rew[self.ptr:].copy_(rew[:first].float())
            self.next_obs[self.ptr:].copy_(next_obs[:first].half())
            self.term[self.ptr:].copy_(term[:first].bool())
            self.obs[:rem].copy_(obs[first:].half())
            self.act[:rem].copy_(act[first:].half())
            self.rew[:rem].copy_(rew[first:].float())
            self.next_obs[:rem].copy_(next_obs[first:].half())
            self.term[:rem].copy_(term[first:].bool())
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (
            self.obs[idx].float(),
            self.act[idx].float(),
            self.rew[idx],
            self.next_obs[idx].float(),
            self.term[idx],
        )


def c51_project_target(
    probs: torch.Tensor,
    rewards: torch.Tensor,
    term: torch.Tensor,
    support: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Exact categorical Bellman projection of `probs` (`(B, K)`)."""
    v_min = float(support[0].item())
    v_max = float(support[-1].item())
    num_atoms = len(support)
    dz = (v_max - v_min) / (num_atoms - 1)
    tz = (rewards.unsqueeze(1) + gamma * (~term).float().unsqueeze(1) * support.unsqueeze(0)).clamp(v_min, v_max)
    b = ((tz - v_min) / dz).clamp(0.0, float(num_atoms - 1))
    l = b.floor().long().clamp(0, num_atoms - 1)
    u = b.ceil().long().clamp(0, num_atoms - 1)
    frac_u = b - l.float()
    frac_l = 1.0 - frac_u
    proj = torch.zeros_like(probs)
    proj.scatter_add_(1, l, probs * frac_l)
    proj.scatter_add_(1, u, probs * frac_u)
    return proj


def fasttd3_update(
    actor: FastTD3Actor,
    actor_targ: FastTD3Actor,
    critic: TwinC51Critic,
    critic_targ: TwinC51Critic,
    obs_norm: RunningObsNorm,
    a_opt: torch.optim.Optimizer,
    c_opt: torch.optim.Optimizer,
    buf: GPUReplayBuffer,
    *,
    batch_size: int = 4096,
    utd: int = 4,
    gamma: float = 0.99,
    tau: float = 0.005,
    policy_noise: float = 0.12,
    noise_clip: float = 0.25,
    actor_delay: int = 2,
    update_step_ref: list[int],
) -> dict:
    """Run `utd` FastTD3 + SimbaV2 Twin-C51 updates."""
    q_loss_sum, a_loss_sum, q_mean_sum, n_actor = 0.0, 0.0, 0.0, 0
    support = critic.support

    for _ in range(utd):
        obs, act, rew, next_obs, term = buf.sample(batch_size)
        nobs = obs_norm(obs)
        nnobs = obs_norm(next_obs)

        with torch.no_grad():
            eps = (torch.randn_like(act) * policy_noise).clamp(-noise_clip, noise_clip)
            next_act = (actor_targ(nnobs) + eps).clamp(-1.0, 1.0)
            tq1_logits, tq2_logits = critic_targ.logits(nnobs, next_act)
            tp1 = F.softmax(tq1_logits, dim=-1)
            tp2 = F.softmax(tq2_logits, dim=-1)
            tv1 = (tp1 * support.unsqueeze(0)).sum(dim=-1)
            tv2 = (tp2 * support.unsqueeze(0)).sum(dim=-1)
            tp_min = torch.where((tv1 <= tv2).unsqueeze(-1), tp1, tp2)
            proj = c51_project_target(tp_min, rew, term, support, gamma)

        q1_logits, q2_logits = critic.logits(nobs, act)
        q_loss = -(
            (proj * F.log_softmax(q1_logits, dim=-1)).sum(dim=-1)
            + (proj * F.log_softmax(q2_logits, dim=-1)).sum(dim=-1)
        ).mean()
        c_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        c_opt.step()

        q_loss_sum += float(q_loss.detach())
        with torch.no_grad():
            q_mean_sum += float((F.softmax(q1_logits, dim=-1) * support.unsqueeze(0)).sum(dim=-1).mean())

        update_step_ref[0] += 1
        if update_step_ref[0] % actor_delay == 0:
            for p in critic.parameters():
                p.requires_grad_(False)
            pi_act = actor(nobs)
            pi_q1_logits, pi_q2_logits = critic.logits(nobs, pi_act)
            pi_v1 = (F.softmax(pi_q1_logits, dim=-1) * support.unsqueeze(0)).sum(dim=-1)
            pi_v2 = (F.softmax(pi_q2_logits, dim=-1) * support.unsqueeze(0)).sum(dim=-1)
            a_loss = -0.5 * (pi_v1 + pi_v2).mean()
            a_opt.zero_grad(set_to_none=True)
            a_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            a_opt.step()
            for p in critic.parameters():
                p.requires_grad_(True)
            a_loss_sum += float(a_loss.detach())
            n_actor += 1

            with torch.no_grad():
                for p, pt in zip(actor.parameters(), actor_targ.parameters()):
                    pt.data.lerp_(p.data, tau)
                for p, pt in zip(critic.parameters(), critic_targ.parameters()):
                    pt.data.lerp_(p.data, tau)

    return dict(
        q_loss=q_loss_sum / max(1, utd),
        a_loss=(a_loss_sum / n_actor) if n_actor else 0.0,
        q_mean=q_mean_sum / max(1, utd),
    )


def ppo_lattice_update(
    actor: LatticeActor,
    a_opt: torch.optim.Optimizer,
    nobs_flat: torch.Tensor,
    act_flat: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    dec_flat: torch.Tensor,
    *,
    epochs: int = 4,
    minibatch: int = 2048,
    clip: float = 0.20,
    target_kl: float = 0.03,
    lr_mult: float = 1.0,
    base_lr: float = 3.0e-4,
    ent_coef: float = 0.0002,
    bc_obs: torch.Tensor | None = None,
    bc_act: torch.Tensor | None = None,
    bc_coef: float = 0.0,
    bc_batch: int = 256,
) -> dict:
    """Decision-tick PPO update using exact Lattice multivariate Gaussian."""
    dev = nobs_flat.device
    dec_idx = torch.nonzero(dec_flat, as_tuple=False).flatten()
    n_dec = int(len(dec_idx))
    if n_dec < 64:
        return dict(actor_steps=0, kl=0.0, pl=0.0, clipfrac=0.0, reverted=0, lr_mult=lr_mult)

    nobs_d = nobs_flat[dec_idx]
    act_d = act_flat[dec_idx]
    old_lp_d = old_lp[dec_idx]
    adv_d = adv[dec_idx]
    nadv = (adv_d - adv_d.mean()) / (adv_d.std() + 1e-8)

    kl_idx = torch.randperm(n_dec, device=dev)[:min(n_dec, 4096)]
    with torch.no_grad():
        old_dist_k = actor.dist(nobs_d[kl_idx])
        old_loc_k = old_dist_k.loc.detach()
        old_tril_k = old_dist_k.scale_tril.detach()

    params = list(actor.parameters())
    iter_backup = [p.detach().clone() for p in params]
    for g_ in a_opt.param_groups:
        g_['lr'] = base_lr * lr_mult

    pl_sum, clip_sum, kl_sum = 0.0, 0.0, 0.0
    actor_steps, reverted, opt_mb = 0, 0, 0
    stop = False

    for _ in range(epochs):
        if stop:
            break
        order = torch.randperm(n_dec, device=dev)
        ep_mb = 0
        for s0 in range(0, n_dec, minibatch):
            idx = order[s0:s0 + minibatch]
            if len(idx) < 32 and n_dec >= minibatch:
                continue
            dist = actor.dist(nobs_d[idx])
            lp = dist.log_prob(act_d[idx])
            ratio = (lp - old_lp_d[idx]).clamp(-10.0, 10.0).exp()
            surr = torch.min(ratio * nadv[idx], ratio.clamp(1.0 - clip, 1.0 + clip) * nadv[idx]).mean()
            loss = -surr - ent_coef * dist.entropy().mean()
            if bc_obs is not None and bc_act is not None and bc_coef > 0.0 and len(bc_obs) > 0:
                ib = torch.randint(0, len(bc_obs), (min(int(bc_batch), len(bc_obs)),), device=dev)
                loss = loss + float(bc_coef) * F.mse_loss(actor.mean_only(bc_obs[ib]), bc_act[ib])
            a_opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            a_opt.step()
            with torch.no_grad():
                pl_sum += float(-surr.detach())
                clip_sum += float(((ratio - 1.0).abs() > clip).float().mean())
            ep_mb += 1
        if ep_mb == 0:
            break
        opt_mb += ep_mb
        actor_steps += 1

        with torch.no_grad():
            new_dist_k = actor.dist(nobs_d[kl_idx])
            ref_dist_k = torch.distributions.MultivariateNormal(loc=old_loc_k, scale_tril=old_tril_k)
            kl = float(torch.distributions.kl_divergence(ref_dist_k, new_dist_k).mean())
        kl_sum += kl
        if kl > 1.8 * target_kl:
            for p, b in zip(params, iter_backup):
                p.data.copy_(b)
            lr_mult = max(lr_mult * 0.65, 0.1)
            reverted += 1
            stop = True
        else:
            if kl < 0.5 * target_kl:
                lr_mult = min(1.5, lr_mult * 1.10)
            if kl > target_kl:
                stop = True
        for g_ in a_opt.param_groups:
            g_['lr'] = base_lr * lr_mult

    denom = max(1, opt_mb)
    return dict(
        actor_steps=actor_steps,
        kl=kl_sum / max(1, actor_steps),
        pl=pl_sum / denom,
        clipfrac=clip_sum / denom,
        reverted=reverted,
        lr_mult=lr_mult,
    )


def _train_main(a):
    from scripts.review_sampler import CONDITIONS, training_case
    import mujoco
    from human_fly.common_evaluation import schedule as make_schedule
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.free_mocap import BODY, PREPARED
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.mocap_learning import rate_command
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_resident_reset import ResidentResetBank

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
    q_def_np, pos_span_np, neg_span_np, half_rng_np = build_default_pose_and_spans(struct)
    q_def_t = torch.from_numpy(q_def_np).to(dev)
    pos_span_t = torch.from_numpy(pos_span_np).to(dev)
    neg_span_t = torch.from_numpy(neg_span_np).to(dev)
    half_rng_t = torch.from_numpy(half_rng_np).to(dev)
    indep_q_t = torch.from_numpy(struct.indep_qpos_idx).to(dev)
    indep_d_t = torch.from_numpy(struct.indep_dof_idx).to(dev)
    jnt_lo_t = torch.from_numpy(struct.jnt_lo).to(dev)
    jnt_hi_t = torch.from_numpy(struct.jnt_hi).to(dev)

    key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
    cmd_vec = rate_command('walk_forward', (1.0, 0.0), 1.0)
    helper = BalanceFeatures(model)
    wm, _ = put_pinned_model(model, mjw, wp)

    zt = np.load(a.templates_npz)
    n_avail = len(zt['qpos'])
    n_tpl = min(a.templates, n_avail)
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

    body_id = {model.body(i).name: i for i in range(model.nbody)}
    mix_2b = parse_mix_v3(a.mix_v3)
    world_kind = ['calm'] * n
    world_cell = [None] * n  # (imp_bin, dir_quad, body_idx)
    world_npulses = [1] * n
    next_horizons = np.full(n, a.horizon, dtype=np.int64)
    recent_imp_sched = torch.zeros((n, a.horizon + 75, 3), dtype=torch.float32, device=dev)
    arrest_mask_sched = torch.zeros((n, a.horizon + 75), dtype=torch.float32, device=dev)
    body_oh_sched = torch.zeros((n, a.horizon + 75, 4), dtype=torch.float32, device=dev)
    vel_cmd_sched = torch.zeros((n, 3), dtype=torch.float32, device=dev)
    cue_mask_sched = torch.ones((n,), dtype=torch.float32, device=dev)

    # KINESIS negative mining state: (4 imp bins, 4 direction quadrants, 4 bodies)
    cell_fail_ema = np.full((4, 4, 4), 0.50, dtype=np.float64)
    cur_mixed_scale = [float(a.mixed_scale_start)]
    _BODY_MAP = ('thoracic1', 'humerus_l', 'humerus_r', 'head_neck')
    _IMP_RANGES = ((10.0, 32.0), (32.0, 62.0), (62.0, 98.0), (98.0, 145.0))

    def _classify_cell(fx: float, fy: float, imp: float, bname: str) -> tuple[int, int, int]:
        ib = 0 if imp < 32.0 else (1 if imp < 62.0 else (2 if imp < 98.0 else 3))
        ang = math.atan2(fy, fx)  # (-pi, pi]
        if abs(ang) >= 0.75 * math.pi:
            dq = 0  # front->back (~180 deg)
        elif ang < -0.25 * math.pi:
            dq = 1  # ~ -90 deg
        elif abs(ang) <= 0.25 * math.pi:
            dq = 2  # ~ 0 deg
        else:
            dq = 3  # ~ +90 deg
        bi = _BODY_MAP.index(bname) if bname in _BODY_MAP else 0
        return (ib, dq, bi)

    def make_world_schedule(i: int):
        force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
        bodies = ['thoracic1'] * len(force)
        world_cell[i] = None
        world_npulses[i] = 1
        off = 0

        if a.phase == '2a':
            r_cmd = rng.random()
            if r_cmd < 0.30:
                vx, vy, wz, cm, kind = 1.0, 0.0, 0.0, 1.0, 'calm_fwd'
            elif r_cmd < 0.45:
                vx, vy, wz, cm, kind = 0.0, 0.0, 0.0, 0.0, 'stand'
            elif r_cmd < 0.65:
                vx, vy, wz, cm, kind = float(rng.uniform(-0.8, -0.2)), float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.8, 0.8)), 0.0, 'backward'
            elif r_cmd < 0.85:
                vx, vy, wz, cm, kind = float(rng.uniform(-0.2, 0.6)), float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-0.8, 0.8)), 0.0, 'lateral'
            else:
                vx, vy, wz, cm, kind = float(rng.uniform(0.2, 1.5)), float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-2.0, 2.0)), 0.0, 'turn_fast'

            if rng.random() < 0.25:
                t_p = int(rng.integers(30, 180))
                dur = int(rng.integers(5, 21))
                ang = float(rng.uniform(-np.pi, np.pi))
                strength = float(rng.uniform(30.0, 90.0))
                if t_p + dur <= 550:
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                    bodies[t_p:t_p + dur] = [str(rng.choice(('thoracic1', 'humerus_r', 'humerus_l')))] * dur
            hz = min(a.horizon, 550)
            world_kind[i] = kind
            vel_cmd_sched[i] = torch.tensor([vx, vy, wz], device=dev, dtype=torch.float32)
            cue_mask_sched[i] = cm
        else:
            sc = float(cur_mixed_scale[0])
            cond = str(rng.choice(V3_CONDITIONS, p=mix_2b))
            world_kind[i] = cond
            if cond in ('calm', 'wind', 'lateral', 'back'):
                tc = training_case(rng, cond)
                force, bodies = make_schedule(tc)
                vel_cmd_sched[i] = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float32)
                cue_mask_sched[i] = 1.0
                if cond == 'calm':
                    hz = min(a.horizon, 250)
                elif cond == 'wind':
                    hz = min(a.horizon, 450)
                else:
                    p0 = int(tc['pulses'][0]['start_tick']) if tc['pulses'] else 100
                    off = max(0, p0 - int(rng.integers(12, 26)))
                    hz = min(a.horizon - off, 360)
            else:
                # mixed or heavy: survival-first body-frame + KINESIS negative mining (50%)
                vel_cmd_sched[i] = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float32)
                cue_mask_sched[i] = 0.0
                use_nm = rng.random() < 0.50
                if cond == 'heavy':
                    ep_sc = float(rng.uniform(0.55, 1.05))
                    n_p = 1 if sc < 0.72 else int(rng.choice((1, 2)))
                    hz = 320 if n_p == 1 else 450
                    t_p = int(rng.integers(12, 28))
                    first_cell = None
                    for p_i in range(n_p):
                        if use_nm and p_i == 0:
                            probs = (cell_fail_ema.ravel() + 0.15)
                            probs /= probs.sum()
                            flat_c = int(rng.choice(64, p=probs))
                            ib, dq, bi = np.unravel_index(flat_c, (4, 4, 4))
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
                            if rh < 0.40:
                                bname, dur, strength = 'head_neck', int(rng.integers(4, 9)), float(rng.uniform(180.0, 380.0)) * ep_sc
                                ang = float(rng.uniform(-math.pi, math.pi))
                            elif rh < 0.75:
                                bname, dur, strength = str(rng.choice(('humerus_l', 'humerus_r'))), int(rng.integers(15, 41)), float(rng.uniform(100.0, 180.0)) * ep_sc
                                ang = float(rng.uniform(-math.pi, math.pi))
                            else:
                                bname, dur, strength = 'thoracic1', int(rng.integers(25, 55)), float(rng.uniform(120.0, 340.0)) * ep_sc
                                ang = float(rng.uniform(math.pi - 0.55, math.pi + 0.55))
                        fx, fy = strength * math.cos(ang), strength * math.sin(ang)
                        if t_p + dur <= a.horizon:
                            force[t_p:t_p + dur, :2] = [fx, fy]
                            bodies[t_p:t_p + dur] = [bname] * dur
                        if first_cell is None:
                            first_cell = _classify_cell(fx, fy, strength * dur * 0.02, bname)
                        t_p += dur + int(rng.integers(90, 150))
                    world_cell[i] = first_cell
                else:
                    # mixed: 1 -> 2 -> 3 -> 5 pulses covering full benchmark range
                    lo_m = max(0.35, sc - a.scale_spread)
                    hi_m = min(1.15, sc + a.scale_spread)
                    ep_sc = float(rng.uniform(lo_m, max(lo_m, hi_m)))
                    rm_np = rng.random()
                    if sc < 0.65:
                        n_p = 1 if rm_np < 0.45 else (2 if rm_np < 0.80 else 3)
                    elif sc < 0.85:
                        n_p = 1 if rm_np < 0.25 else (2 if rm_np < 0.60 else (3 if rm_np < 0.85 else 5))
                    else:
                        n_p = 1 if rm_np < 0.15 else (2 if rm_np < 0.40 else (3 if rm_np < 0.70 else 5))
                    world_npulses[i] = n_p
                    hz = 380 if n_p == 1 else (700 if n_p <= 3 else 1150)
                    t_p = int(rng.integers(12, 28))
                    first_cell = None
                    for p_i in range(n_p):
                        if use_nm and p_i == 0:
                            probs = (cell_fail_ema[:, :, :3].ravel() + 0.15)
                            probs /= probs.sum()
                            flat_c = int(rng.choice(48, p=probs))
                            ib, dq, bi = np.unravel_index(flat_c, (4, 4, 3))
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
                        if first_cell is None:
                            first_cell = _classify_cell(fx, fy, strength * dur * 0.02, bname)
                        t_p += dur + int(rng.integers(95, 175))
                    world_cell[i] = first_cell

        if off > 0:
            force = np.concatenate((force[off:], np.zeros((off, 3))))
            bodies = list(bodies[off:]) + ['thoracic1'] * off
        next_horizons[i] = min(a.horizon, hz)
        rimp, conv, boh = _schedule_aux_v3(force, bodies, dt=0.02)
        recent_imp_sched[i] = torch.from_numpy(rimp).to(dev)
        arrest_mask_sched[i] = torch.from_numpy(conv).to(dev)
        body_oh_sched[i] = torch.from_numpy(boh).to(dev)
        return force, [body_id[b] for b in bodies]

    backend_holder = [None]

    def schedules(indices):
        forces, bodies = [], []
        idx_list = indices.tolist()
        for i in idx_list:
            f, b = make_world_schedule(i)
            forces.append(f)
            bodies.append(b)
        if backend_holder[0] is not None:
            backend_holder[0].horizons[indices] = torch.tensor(next_horizons[idx_list], device=dev, dtype=torch.int64)
        return (
            torch.tensor(np.asarray(forces), dtype=torch.float32, device=dev),
            torch.tensor(np.asarray(bodies), dtype=torch.int64, device=dev),
        )

    f0, b0 = schedules(torch.arange(n))
    commands = torch.tensor(np.repeat(np.asarray(cmd_vec, np.float32)[None], n, 0), device=dev)

    def choose(indices):
        if a.phase == '2a':
            # Sample walking templates (0..63) + stance/sidestep/jab (64..n_tpl-1)
            return torch.randint(0, n_tpl, indices.shape, device=dev)
        # In 2B, mostly mature walking starts (85%) + standing/athletic starts (15%)
        n_walk = min(64, n_tpl)
        if n_tpl > n_walk:
            use_walk = torch.rand(indices.shape, device=dev) < 0.85
            w_idx = torch.randint(0, n_walk, indices.shape, device=dev)
            m_idx = torch.randint(n_walk, n_tpl, indices.shape, device=dev)
            return torch.where(use_walk, w_idx, m_idx)
        return torch.randint(0, n_tpl, indices.shape, device=dev)

    use_cgraph = bool(cuda and a.cloud_unthrottled)
    pacer = GentleGpuPacer(torch, wp, enabled=(cuda and not a.cloud_unthrottled), pause_ms=a.pause_ms, substep_pause_ms=a.substep_pause_ms)
    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=key_ids, pelvis=helper.root, upper=helper.upper,
        floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=commands,
        horizons=torch.tensor(next_horizons.copy(), device=dev, dtype=torch.int64),
        choose_templates=choose, force=f0, force_body=b0, choose_schedules=schedules,
        use_cuda_graph=use_cgraph, pacer=pacer, substep_chunk=a.substep_chunk,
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
    hand_r_id, hand_l_id = body_id['proximal_row_r'], body_id['proximal_row_l']
    pelv_id = body_id['pelvis']

    # State trackers for filtered action, gait air-time, and prev step diagnostics
    a_filt_state = torch.zeros((n, ACT_DIM), device=dev, dtype=torch.float32)
    a_prev_cmd = torch.zeros((n, ACT_DIM), device=dev, dtype=torch.float32)
    air_time = torch.zeros((n, 2), device=dev, dtype=torch.float32)
    prev_stance = torch.ones((n, 2), device=dev, dtype=torch.bool)
    prev_toes_r = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_toes_l = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_dist_cap = torch.zeros((n,), device=dev, dtype=torch.float32)
    prev_tilt_err = torch.zeros((n,), device=dev, dtype=torch.float32)

    def _get_foot_clr4():
        return torch.stack((
            xpos_live[:, toes_r_id, 2] - floor_z,
            xpos_live[:, calcn_r_id, 2] - floor_z,
            xpos_live[:, toes_l_id, 2] - floor_z,
            xpos_live[:, calcn_l_id, 2] - floor_z,
        ), dim=-1)

    def _get_obs163(raw):
        t_clamp = backend.ticks.clamp_max(backend.force.shape[1] - 1)
        frc = backend.force[backend.rows, t_clamp]
        imp = recent_imp_sched[backend.rows, t_clamp]
        boh = body_oh_sched[backend.rows, t_clamp]
        raw2314 = torch.cat((raw, frc, imp, boh), dim=1)
        obs163, c_y, s_y = compute_hier_obs(
            raw2314, qpos_live, qvel_live, indep_q_t, indep_d_t,
            q_def_t, half_rng_t, _get_foot_clr4(), a_filt_state, vel_cmd_sched, cue_mask_sched,
        )
        return obs163, c_y, s_y

    def _reset_world_trackers(idx):
        a_filt_state[idx] = 0.0
        a_prev_cmd[idx] = 0.0
        air_time[idx] = 0.0
        prev_stance[idx] = True
        prev_toes_r[idx] = xpos_live[idx, toes_r_id]
        prev_toes_l[idx] = xpos_live[idx, toes_l_id]
        robs = backend.observation[idx]
        prev_tilt_err[idx] = (1.0 - backend.mechanics['upright'][idx]) + 0.16 * torch.hypot(robs[:, 89], robs[:, 90])
        rp_cap = backend.mechanics['com'][idx, :2] + backend.mechanics['com_velocity'][idx, :2] / 3.132
        rsup_r = 0.5 * (xpos_live[idx, toes_r_id, :2] + xpos_live[idx, calcn_r_id, :2])
        rsup_l = 0.5 * (xpos_live[idx, toes_l_id, :2] + xpos_live[idx, calcn_l_id, :2])
        prev_dist_cap[idx] = torch.minimum(
            torch.linalg.vector_norm(rp_cap - rsup_r, dim=1),
            torch.linalg.vector_norm(rp_cap - rsup_l, dim=1),
        )

    def _step_physics_and_reward(a_cmd: torch.Tensor):
        nonlocal prev_dist_cap, prev_tilt_err
        a_filt_next = (1.0 - a.alpha_smooth) * a_filt_state + a.alpha_smooth * a_cmd.clamp(-1.0, 1.0)
        q_des = actions_to_qdes(a_filt_next, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
        jm = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
        act_700 = mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm, q_des)

        obs, _, term, trunc = backend.step(act_700)
        a_filt_state.copy_(a_filt_next)

        ctrl_700 = backend.controls
        up_r = backend.mechanics['upright']
        pz = backend.mechanics['pelvis_height']
        v_com = backend.mechanics['com_velocity']
        com_xy = backend.mechanics['com'][:, :2]
        p_cap = com_xy + v_com[:, :2] / 3.132

        hn = torch.hypot(obs[:, 1], obs[:, 3]).clamp_min(1e-6)
        c_h, s_h = obs[:, 1] / hn, obs[:, 3] / hn
        v_fwd = c_h * v_com[:, 0] + s_h * v_com[:, 1]
        v_lat = -s_h * v_com[:, 0] + c_h * v_com[:, 1]
        w_yaw = obs[:, 91]

        cur_tr, cur_tl = xpos_live[:, toes_r_id], xpos_live[:, toes_l_id]
        cur_cr, cur_cl = xpos_live[:, calcn_r_id], xpos_live[:, calcn_l_id]
        cur_hr, cur_hl = xpos_live[:, hand_r_id], xpos_live[:, hand_l_id]
        cur_pelv = xpos_live[:, pelv_id]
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
        cur_st = torch.stack((r_st, l_st), dim=-1)
        just_land = cur_st & (~prev_stance)
        air_rew_raw = ((air_time - 0.22).clamp(-0.20, 0.25) * just_land.float()).sum(dim=1)
        air_time.copy_(torch.where(cur_st, torch.zeros_like(air_time), air_time + 0.02))
        prev_stance.copy_(cur_st)

        v_err2 = (v_fwd - vel_cmd_sched[:, 0]).square() + (v_lat - vel_cmd_sched[:, 1]).square()
        w_err2 = (w_yaw - vel_cmd_sched[:, 2]).square()
        yaw_ang2 = torch.atan2(s_h, c_h).square()
        moving = (torch.hypot(vel_cmd_sched[:, 0], vel_cmd_sched[:, 1]) > 0.15) | (vel_cmd_sched[:, 2].abs() > 0.30)

        smooth_pen = -0.04 * (a_cmd - a_prev_cmd).square().mean(dim=1)
        eff_pen = -0.05 * ctrl_700.square().mean(dim=1)
        a_prev_cmd.copy_(a_cmd)

        # Diagnostics
        dhr, dhl = cur_hr - cur_pelv, cur_hl - cur_pelv
        out_hr = -(-s_h * dhr[:, 0] + c_h * dhr[:, 1])
        out_hl = (-s_h * dhl[:, 0] + c_h * dhl[:, 1])
        hand_span = out_hr + out_hl
        fx_min = torch.minimum(
            torch.minimum(
                c_h * (cur_tr[:, 0] - cur_pelv[:, 0]) + s_h * (cur_tr[:, 1] - cur_pelv[:, 1]),
                c_h * (cur_tl[:, 0] - cur_pelv[:, 0]) + s_h * (cur_tl[:, 1] - cur_pelv[:, 1]),
            ),
            torch.minimum(
                c_h * (cur_cr[:, 0] - cur_pelv[:, 0]) + s_h * (cur_cr[:, 1] - cur_pelv[:, 1]),
                c_h * (cur_cl[:, 0] - cur_pelv[:, 0]) + s_h * (cur_cl[:, 1] - cur_pelv[:, 1]),
            ),
        )

        if a.phase == '2a':
            rew = (
                1.0
                + 0.8 * up_r.clamp(0.0, 1.0).square()
                + 0.5 * torch.exp(-((pz - 0.90) / 0.12).square())
                + 2.0 * torch.exp(-v_err2 / 0.80)
                + 1.0 * torch.exp(-w_err2 / 1.00)
                + 0.4 * torch.exp(-yaw_ang2 / 0.15) * cue_mask_sched
                + 1.2 * air_rew_raw * moving.float()
                + smooth_pen
                + eff_pen
            )
            rew = torch.where(term, torch.full_like(rew, -25.0), rew)
            in_rec_mask = torch.zeros((n,), device=dev, dtype=torch.bool)
        else:
            t_clamp = (backend.ticks - 1).clamp(0, arrest_mask_sched.shape[1] - 1)
            in_arrest = arrest_mask_sched[backend.rows, t_clamp] > 0.5
            back_retreat = (v_fwd < -0.05) | (cur_dist_cap > 0.24)
            balance_lost = (cur_dist_cap > 0.20) | (up_r < 0.92) | back_retreat
            is_surv_ep = cue_mask_sched < 0.5
            in_rec_mask = is_surv_ep | in_arrest | balance_lost

            # Normal tracking when calm/non-survival; pure athletic survival on hits
            track_rew = (
                2.0 * torch.exp(-v_err2 / 0.25)
                + 0.8 * torch.exp(-w_err2 / 0.50)
                + 0.4 * torch.exp(-yaw_ang2 / 0.15) * cue_mask_sched
            ) * (~in_rec_mask).float()

            vr_xy = (cur_tr[:, :2] - prev_toes_r[:, :2]) * 50.0
            vl_xy = (cur_tl[:, :2] - prev_toes_l[:, :2]) * 50.0
            u_to_cap_l = (p_cap - cur_tl[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tl[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
            u_to_cap_r = (p_cap - cur_tr[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tr[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
            cap_sw_l = (r_st & (~l_st) & (d_cap_r > 0.16)).float() * ((hl_toe - 0.038) / 0.045).clamp(0.0, 1.0) * (vl_xy * u_to_cap_l).sum(dim=1).clamp(0.0, 2.8)
            cap_sw_r = (l_st & (~r_st) & (d_cap_l > 0.16)).float() * ((hr_toe - 0.038) / 0.045).clamp(0.0, 1.0) * (vr_xy * u_to_cap_r).sum(dim=1).clamp(0.0, 2.8)
            cap_land = ((prev_dist_cap > 0.18) & (r_st | l_st)).float() * (prev_dist_cap - cur_dist_cap).clamp(-0.12, 0.35) * 2.2

            vl_fwd = c_h * (vl_xy[:, 0] - v_com[:, 0]) + s_h * (vl_xy[:, 1] - v_com[:, 1])
            vr_fwd = c_h * (vr_xy[:, 0] - v_com[:, 0]) + s_h * (vr_xy[:, 1] - v_com[:, 1])
            bk_sw = torch.maximum(
                (r_st & (~l_st)).float() * ((hl_toe - 0.030) / 0.045).clamp(0.0, 1.0) * (-vl_fwd).clamp(0.0, 2.6),
                (l_st & (~r_st)).float() * ((hr_toe - 0.030) / 0.045).clamp(0.0, 1.0) * (-vr_fwd).clamp(0.0, 2.6),
            )
            bk_plant = (r_st | l_st).float() * (-fx_min - 0.06).clamp(0.0, 0.45) * 1.6

            span_ft = cur_cr[:, :2] - cur_cl[:, :2]
            u_out_r = span_ft / torch.linalg.vector_norm(span_ft, dim=1, keepdim=True).clamp_min(1e-3)
            ipsi_r = r_st & (~l_st) & (((p_cap - cur_cr[:, :2]) * u_out_r).sum(dim=1) > 0.05)
            ipsi_l = l_st & (~r_st) & (((p_cap - cur_cl[:, :2]) * (-u_out_r)).sum(dim=1) > 0.05)
            xover_rew = (
                ((vl_xy - v_com[:, :2]) * u_out_r).sum(dim=1).clamp(0.0, 2.5) * (ipsi_r & (hl_toe > 0.040)).float()
                + ((vr_xy - v_com[:, :2]) * (-u_out_r)).sum(dim=1).clamp(0.0, 2.5) * (ipsi_l & (hr_toe > 0.040)).float()
            )
            cur_tilt_err = (1.0 - up_r) + 0.16 * torch.hypot(obs[:, 89], obs[:, 90])
            tilt_prog = (prev_tilt_err - cur_tilt_err).clamp(-0.20, 0.28) * 4.0 * (prev_tilt_err > 0.06).float()
            prev_tilt_err = cur_tilt_err.detach()
            arm_spread = (out_hr - 0.25).clamp(0.0, 0.55) + (out_hl - 0.25).clamp(0.0, 0.55)
            arm_lift = 0.50 * ((dhr[:, 2] + 0.03).clamp(0.0, 0.45) + (dhl[:, 2] + 0.03).clamp(0.0, 0.45))

            rec_rew = (
                0.85 * (0.55 * torch.maximum(cap_sw_l, cap_sw_r) + cap_land)
                + 1.35 * (v_fwd < -0.05).float() * (0.55 * bk_sw + bk_plant)
                + 1.20 * xover_rew
                + 0.80 * tilt_prog
                + 1.25 * (balance_lost | in_arrest).float() * (arm_spread + arm_lift)
            ) * in_rec_mask.float()

            rew = (
                1.5 * (up_r > 0.55).float()
                + 0.8 * up_r.clamp(0.0, 1.0).square()
                + 0.6 * torch.exp(-((pz - 0.88) / 0.14).square())
                + track_rew
                + rec_rew
                + 0.8 * air_rew_raw
                + smooth_pen
                + eff_pen
            )
            rew = torch.where(term, torch.full_like(rew, -40.0), rew)

        prev_toes_r.copy_(cur_tr)
        prev_toes_l.copy_(cur_tl)
        prev_dist_cap = cur_dist_cap.detach()

        return obs, rew, term, trunc, hand_span, fx_min, v_err2.sqrt(), in_rec_mask

    # Instantiate learner
    obs_norm = RunningObsNorm(OBS_DIM).to(dev)
    if a.algo == 'fasttd3':
        actor = FastTD3Actor().to(dev)
        actor_targ = FastTD3Actor().to(dev)
        critic = TwinC51Critic().to(dev)
        critic_targ = TwinC51Critic().to(dev)
        actor_targ.load_state_dict(actor.state_dict())
        critic_targ.load_state_dict(critic.state_dict())
        a_opt = torch.optim.AdamW(actor.parameters(), lr=a.lr, weight_decay=1e-4)
        c_opt = torch.optim.AdamW(critic.parameters(), lr=a.lr, weight_decay=1e-4)
        replay = GPUReplayBuffer(a.replay_cap, OBS_DIM, ACT_DIM, dev)
        extra_models = dict(critic=critic)
    else:
        actor = LatticeActor().to(dev)
        critic = LatticeValueNet().to(dev)
        a_opt = torch.optim.Adam(actor.parameters(), lr=a.lr)
        c_opt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
        extra_models = dict(critic=critic)

    if a.resume_ckpt is not None:
        ck = torch.load(a.resume_ckpt, map_location='cpu', weights_only=False)
        if ck.get('algo') != a.algo:
            raise ValueError(f"Resume algo mismatch: ckpt={ck.get('algo')} vs arg={a.algo}")
        actor.load_state_dict(ck['actor_state_dict'])
        obs_norm.load_state_dict(ck['obs_norm_state_dict'])
        if a.algo == 'fasttd3':
            actor_targ.load_state_dict(ck['actor_state_dict'])
            if 'critic_state_dict' in ck:
                critic.load_state_dict(ck['critic_state_dict'])
                critic_targ.load_state_dict(ck['critic_state_dict'])
        else:
            if ck.get('phase') == 'bc':
                actor.log_std_h.data.fill_(math.log(0.26))
                actor.log_std_a.data.fill_(math.log(0.18))
            else:
                actor.log_std_h.data.clamp_(-2.5, math.log(0.28))
                actor.log_std_a.data.clamp_(-2.5, math.log(0.20))
                if 'critic_state_dict' in ck and a.phase == '2a':
                    critic.load_state_dict(ck['critic_state_dict'])

    (a.out / 'config.json').write_text(json.dumps(dict({k: str(v) for k, v in vars(a).items()}, versions=versions), indent=2))
    log = (a.out / 'metrics.jsonl').open('a')

    all_idx = torch.arange(n, device=dev, dtype=torch.int64)
    backend.needs_reset.fill_(True)
    raw = backend.reset(all_idx)
    _reset_world_trackers(all_idx)
    cur_obs163, _, _ = _get_obs163(raw)

    total_steps = 0
    saved_last = [-1]

    def save_ckpt(tag: str, it_num: int):
        saved_last[0] = it_num
        payload = dict(
            algo=a.algo,
            phase=a.phase,
            obs_dim=OBS_DIM,
            act_dim=ACT_DIM,
            alpha_smooth=float(a.alpha_smooth),
            hold_ticks=int(a.hold_ticks),
            mapper_iters=int(a.mapper_iters),
            iteration=int(it_num),
            steps=int(total_steps),
            mixed_scale=round(float(cur_mixed_scale[0]), 4),
            actor_state_dict={k: v.detach().cpu() for k, v in actor.state_dict().items()},
            critic_state_dict={k: v.detach().cpu() for k, v in critic.state_dict().items()},
            obs_norm_state_dict={k: v.detach().cpu() for k, v in obs_norm.state_dict().items()},
            config={k: str(v) for k, v in vars(a).items()},
        )
        torch.save(payload, a.out / f'teacher-{tag}.pt', _use_new_zipfile_serialization=False)

    win_stats = {c: [0, 0] for c in ('all', 'calm', 'calm_fwd', 'wind', 'lateral', 'back', 'mixed', 'heavy', 'stand', 'backward', 'turn_fast')}
    mf_n = mf_surv = 0
    best_scale_seen = float(a.mixed_scale_start)
    best_mf_rate = -1.0
    last_save = time.monotonic()
    it = 0

    try:
        if a.algo == 'fasttd3':
            log_min, log_max = math.log(0.06), math.log(0.35)
            sigma_w = torch.exp(torch.linspace(log_min, log_max, n, device=dev)).unsqueeze(-1)
            eps_ar = torch.zeros((n, ACT_DIM), device=dev, dtype=torch.float32)
            rho = 0.65
            rho_s = math.sqrt(1.0 - rho * rho)
            upd_counter = [0]
            log_interval = 64  # every 64 steps (= 65,536 transitions at n=1024)
            step_batch = 2

            while time.monotonic() - started < a.seconds and total_steps < a.iterations * n * 64 and not (a.out / 'STOP').exists():
                t_blk = time.monotonic()
                span_vals, fx_vals, verr_vals, rew_vals = [], [], [], []
                q_losses, a_losses, q_means = [], [], []
                by_ep = {}

                for s_i in range(log_interval):
                    obs_norm.update(cur_obs163)
                    with torch.no_grad():
                        nobs = obs_norm(cur_obs163)
                        actor.eval()
                        mu = actor(nobs)
                        eps_ar = rho * eps_ar + rho_s * sigma_w * torch.randn_like(mu)
                        a_cmd = (mu + eps_ar).clamp(-1.0, 1.0)

                    raw_next, rew, term, trunc, h_span, fx_m, verr, rec_m = _step_physics_and_reward(a_cmd)
                    rew_vals.append(float(rew.mean()))
                    verr_vals.append(float(verr.mean()))
                    if bool(rec_m.any()):
                        span_vals.append(float(h_span[rec_m].mean()))
                        fx_vals.append(float(fx_m[rec_m].mean()))
                    else:
                        span_vals.append(float(h_span.mean()))
                        fx_vals.append(float(fx_m.mean()))

                    nxt_obs163_pre, _, _ = _get_obs163(raw_next)
                    replay.add_batch(cur_obs163, a_cmd, rew, nxt_obs163_pre, term)
                    total_steps += n

                    done_mask = term | trunc
                    done_idx = torch.nonzero(done_mask, as_tuple=False).flatten()
                    if len(done_idx):
                        for i_d in done_idx.tolist():
                            kd = world_kind[i_d]
                            fell = bool(term[i_d])
                            rec = by_ep.setdefault(kd, [0, 0])
                            rec[0] += 1
                            rec[1] += int(not fell)
                            win_stats['all'][0] += 1
                            win_stats['all'][1] += int(not fell)
                            if kd in win_stats:
                                win_stats[kd][0] += 1
                                win_stats[kd][1] += int(not fell)
                            if world_cell[i_d] is not None:
                                c0, c1, c2 = world_cell[i_d]
                                cell_fail_ema[c0, c1, c2] = 0.92 * cell_fail_ema[c0, c1, c2] + 0.08 * float(fell)
                            if a.phase == '2b' and kd == 'mixed':
                                mf_n += 1
                                mf_surv += int(not fell)

                        backend.reset(done_idx)
                        _reset_world_trackers(done_idx)
                        eps_ar[done_idx] = 0.0
                        cur_obs163, _, _ = _get_obs163(backend.observation)
                    else:
                        cur_obs163 = nxt_obs163_pre

                    if replay.size >= max(8192, a.batch_size) and ((s_i + 1) % step_batch == 0):
                        actor.train()
                        critic.train()
                        up = fasttd3_update(
                            actor, actor_targ, critic, critic_targ, obs_norm, a_opt, c_opt, replay,
                            batch_size=a.batch_size, utd=a.utd, gamma=a.gamma,
                            policy_noise=0.12, noise_clip=0.25, actor_delay=2, update_step_ref=upd_counter,
                        )
                        q_losses.append(up['q_loss'])
                        a_losses.append(up['a_loss'])
                        q_means.append(up['q_mean'])
                        if heartbeat is not None:
                            heartbeat.beat()

                it += 1
                dt_blk = max(1e-3, time.monotonic() - t_blk)
                if a.phase == '2b' and mf_n >= 80:
                    m_rate = mf_surv / mf_n
                    if m_rate >= a.curriculum_up:
                        cur_mixed_scale[0] = min(float(a.mixed_scale_end), cur_mixed_scale[0] + float(a.curriculum_step))
                        mf_n = mf_surv = 0
                    elif m_rate < a.curriculum_down:
                        cur_mixed_scale[0] = max(float(a.mixed_scale_start), cur_mixed_scale[0] - 0.05)
                        mf_n = mf_surv = 0

                def _wr(key):
                    tot, su = win_stats.get(key, (0, 0))
                    return round(su / tot, 4) if tot > 0 else None

                row = dict(
                    algo=a.algo, phase=a.phase, iteration=it, steps=total_steps,
                    decisions_per_s=round((log_interval * n) / dt_blk, 1),
                    rew_mean=round(float(np.mean(rew_vals)), 3),
                    verr_mean=round(float(np.mean(verr_vals)), 3),
                    hand_span_mean=round(float(np.mean(span_vals)), 3),
                    foot_x_mean=round(float(np.mean(fx_vals)), 3),
                    q_loss=(round(float(np.mean(q_losses)), 4) if q_losses else None),
                    q_mean=(round(float(np.mean(q_means)), 2) if q_means else None),
                    mixed_scale=round(float(cur_mixed_scale[0]), 3),
                    all_rate=_wr('all'),
                    calm_rate=(_wr('calm') if _wr('calm') is not None else _wr('calm_fwd')),
                    mixed_rate=_wr('mixed'),
                    heavy_rate=_wr('heavy'),
                    episodes={k: dict(n=v[0], survived=v[1]) for k, v in by_ep.items()},
                    replay_size=replay.size,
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

                if a.phase == '2b' and cur_mixed_scale[0] > best_scale_seen + 1e-4:
                    best_scale_seen = cur_mixed_scale[0]
                    best_mf_rate = -1.0
                    save_ckpt('best_scale', it)
                mx_r = row['mixed_rate'] if a.phase == '2b' else row['all_rate']
                if it >= 4 and mx_r is not None and mx_r > best_mf_rate:
                    best_mf_rate = mx_r
                    save_ckpt('best_rate', it)
                if it % max(1, a.save_every) == 0 or time.monotonic() - last_save > 60 * a.save_minutes:
                    save_ckpt(f'{it:05d}', it)
                    last_save = time.monotonic()
        else:
            # PPO + Lattice
            lr_mult, reverted = 1.0, 0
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
            hold_rem = torch.zeros((n,), device=dev, dtype=torch.float32)
            held_a = torch.zeros((n, ACT_DIM), device=dev, dtype=torch.float32)

            while time.monotonic() - started < a.seconds and it < a.iterations and not (a.out / 'STOP').exists():
                t0 = time.monotonic()
                span_vals, fx_vals, verr_vals = [], [], []
                by_ep = {}
                actor.eval()
                critic.eval()
                for t in range(roll_steps):
                    obs_norm.update(cur_obs163)
                    nobs = obs_norm(cur_obs163)
                    with torch.no_grad():
                        dist = actor.dist(nobs)
                        is_dec = hold_rem <= 0.5
                        cand = dist.sample().clamp(-1.0, 1.0)
                        a_cmd = torch.where(is_dec.unsqueeze(-1), cand, held_a)
                        held_a.copy_(a_cmd)
                        lp = torch.where(is_dec, dist.log_prob(a_cmd), torch.zeros_like(hold_rem))
                        v = critic(nobs)
                        hold_rem = torch.where(is_dec, torch.full_like(hold_rem, float(max(0, a.hold_ticks - 1))), (hold_rem - 1.0).clamp_min(0.0))

                    raw_next, rew, term, trunc, h_span, fx_m, verr, rec_m = _step_physics_and_reward(a_cmd)
                    nobs_buf[t].copy_(nobs); act_buf[t].copy_(a_cmd); lp_buf[t].copy_(lp)
                    val_buf[t].copy_(v); rew_buf[t].copy_(rew); term_buf[t].copy_(term)
                    trunc_buf[t].copy_(trunc); dec_buf[t].copy_(is_dec)

                    nxt_obs163_pre, _, _ = _get_obs163(raw_next)
                    with torch.no_grad():
                        nval_buf[t].copy_(critic(obs_norm(nxt_obs163_pre)))

                    verr_vals.append(float(verr.mean()))
                    if bool(rec_m.any()):
                        span_vals.append(float(h_span[rec_m].mean()))
                        fx_vals.append(float(fx_m[rec_m].mean()))
                    else:
                        span_vals.append(float(h_span.mean()))
                        fx_vals.append(float(fx_m.mean()))

                    total_steps += n
                    done_idx = torch.nonzero(term | trunc, as_tuple=False).flatten()
                    if len(done_idx):
                        for i_d in done_idx.tolist():
                            kd = world_kind[i_d]
                            fell = bool(term[i_d])
                            rec = by_ep.setdefault(kd, [0, 0])
                            rec[0] += 1; rec[1] += int(not fell)
                            win_stats['all'][0] += 1; win_stats['all'][1] += int(not fell)
                            if kd in win_stats:
                                win_stats[kd][0] += 1; win_stats[kd][1] += int(not fell)
                            if world_cell[i_d] is not None:
                                c0, c1, c2 = world_cell[i_d]
                                cell_fail_ema[c0, c1, c2] = 0.92 * cell_fail_ema[c0, c1, c2] + 0.08 * float(fell)
                            if a.phase == '2b' and kd == 'mixed':
                                mf_n += 1; mf_surv += int(not fell)
                        backend.reset(done_idx)
                        _reset_world_trackers(done_idx)
                        hold_rem[done_idx] = 0.0
                        held_a[done_idx] = 0.0
                        cur_obs163, _, _ = _get_obs163(backend.observation)
                    else:
                        cur_obs163 = nxt_obs163_pre

                collect_s = max(1e-3, time.monotonic() - t0)
                from human_fly.batched_task import advantages
                adv, ret = advantages(rew_buf, val_buf, nval_buf, term_buf, trunc_buf, gamma=a.gamma, lam=0.95)
                nobs_f = nobs_buf.reshape(-1, OBS_DIM)
                act_f = act_buf.reshape(-1, ACT_DIM)
                lp_f = lp_buf.reshape(-1)
                adv_f = adv.reshape(-1)
                ret_f = ret.reshape(-1)
                dec_f = dec_buf.reshape(-1)

                t1 = time.monotonic()
                critic.train(); actor.train()
                vl_sum, c_cnt = 0.0, 0
                c_mb = max(a.minibatch, 2048)
                for _ in range(a.epochs):
                    order = torch.randperm(len(nobs_f), device=dev)
                    for s0 in range(0, len(nobs_f), c_mb):
                        idx = order[s0:s0 + c_mb]
                        vl = 0.5 * ((critic(nobs_f[idx]) - ret_f[idx]) / 100.0).square().mean()
                        c_opt.zero_grad(set_to_none=True); vl.backward()
                        nn.utils.clip_grad_norm_(critic.parameters(), 1.0); c_opt.step()
                        vl_sum += float(vl.detach()); c_cnt += 1
                act_stats = dict(actor_steps=0, kl=0.0, pl=0.0, clipfrac=0.0, reverted=0, lr_mult=lr_mult)
                if it >= a.critic_warmup:
                    act_stats = ppo_lattice_update(
                        actor, a_opt, nobs_f, act_f, lp_f, adv_f, dec_f,
                        epochs=a.epochs, minibatch=a.minibatch, clip=0.20, target_kl=0.08,
                        lr_mult=lr_mult, base_lr=a.lr,
                    )
                    lr_mult = act_stats['lr_mult']
                    reverted += act_stats['reverted']
                if heartbeat is not None:
                    heartbeat.beat()

                it += 1
                if a.phase == '2b' and mf_n >= 80:
                    m_rate = mf_surv / mf_n
                    if m_rate >= a.curriculum_up:
                        cur_mixed_scale[0] = min(float(a.mixed_scale_end), cur_mixed_scale[0] + float(a.curriculum_step))
                        mf_n = mf_surv = 0
                    elif m_rate < a.curriculum_down:
                        cur_mixed_scale[0] = max(float(a.mixed_scale_start), cur_mixed_scale[0] - 0.05)
                        mf_n = mf_surv = 0

                def _wr2(key):
                    tot, su = win_stats.get(key, (0, 0))
                    return round(su / tot, 4) if tot > 0 else None

                row = dict(
                    algo=a.algo, phase=a.phase, iteration=it, steps=total_steps,
                    decisions_per_s=round((roll_steps * n) / collect_s, 1),
                    rew_mean=round(float(rew_buf.mean()), 3),
                    verr_mean=round(float(np.mean(verr_vals)), 3),
                    hand_span_mean=round(float(np.mean(span_vals)), 3),
                    foot_x_mean=round(float(np.mean(fx_vals)), 3),
                    vl=round(vl_sum / max(1, c_cnt), 5),
                    kl=round(act_stats['kl'], 5),
                    reverted=reverted,
                    lr_mult=round(lr_mult, 4),
                    mixed_scale=round(float(cur_mixed_scale[0]), 3),
                    all_rate=_wr2('all'),
                    calm_rate=(_wr2('calm') if _wr2('calm') is not None else _wr2('calm_fwd')),
                    mixed_rate=_wr2('mixed'),
                    heavy_rate=_wr2('heavy'),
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

                if a.phase == '2b' and cur_mixed_scale[0] > best_scale_seen + 1e-4:
                    best_scale_seen = cur_mixed_scale[0]
                    best_mf_rate = -1.0
                    save_ckpt('best_scale', it)
                mx_r = row['mixed_rate'] if a.phase == '2b' else row['all_rate']
                if it >= max(a.critic_warmup + 2, 4) and mx_r is not None and mx_r > best_mf_rate:
                    best_mf_rate = mx_r
                    save_ckpt('best_rate', it)
                if it % max(1, a.save_every) == 0 or time.monotonic() - last_save > 60 * a.save_minutes:
                    save_ckpt(f'{it:05d}', it)
                    last_save = time.monotonic()
        save_ckpt('final', it)
    finally:
        if saved_last[0] != it:
            save_ckpt(f'{it:05d}', it)
        if heartbeat is not None:
            heartbeat.close()


def _load_hier_ckpt(ck_path: Path, dev: torch.device):
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    algo = ck['algo']
    obs_norm = RunningObsNorm(OBS_DIM).to(dev).eval()
    obs_norm.load_state_dict(ck['obs_norm_state_dict'])
    if algo == 'fasttd3':
        actor = FastTD3Actor().to(dev).eval()
    else:
        actor = LatticeActor().to(dev).eval()
    actor.load_state_dict(ck['actor_state_dict'])
    return ck, actor, obs_norm


def _run_batched_hier_eval(
    ck: dict,
    actor: nn.Module,
    obs_norm: RunningObsNorm,
    mapper: MuscleMapper,
    struct: SkeletonStructure,
    model,
    key_ids,
    states,
    command,
    body_id,
    cases_list,
    pool,
    dev: torch.device,
):
    from human_fly.common_evaluation import DT, HORIZON, failure_outcome, should_continue

    algo = ck['algo']
    alpha = float(ck.get('alpha_smooth', 0.45))
    m_iters = int(ck.get('mapper_iters', 10))
    q_def_np, pos_span_np, neg_span_np, half_rng_np = build_default_pose_and_spans(struct)
    q_def_t = torch.from_numpy(q_def_np).to(dev)
    pos_span_t = torch.from_numpy(pos_span_np).to(dev)
    neg_span_t = torch.from_numpy(neg_span_np).to(dev)
    half_rng_t = torch.from_numpy(half_rng_np).to(dev)
    indep_q_t = torch.from_numpy(struct.indep_qpos_idx).to(dev)
    indep_d_t = torch.from_numpy(struct.indep_dof_idx).to(dev)
    jnt_lo_t = torch.from_numpy(struct.jnt_lo).to(dev)
    jnt_hi_t = torch.from_numpy(struct.jnt_hi).to(dev)

    floor_z = float(model.geom_pos[model.geom('floor').id, 2])
    tr_id, cr_id = body_id['toes_r'], body_id['calcn_r']
    tl_id, cl_id = body_id['toes_l'], body_id['calcn_l']

    sims = [StandaloneCaseSim(model, key_ids, states, command, body_id, c) for c in cases_list]
    n = len(sims)
    a_filt = torch.zeros((n, ACT_DIM), device=dev, dtype=torch.float32)
    in_rec = torch.zeros((n,), device=dev, dtype=torch.bool)
    calm_streak = torch.zeros((n,), device=dev, dtype=torch.float32)
    rec_ticks = [0] * n
    vel_cmd_fix = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float32)
    active = list(range(n))

    def _sample_sim(s: StandaloneCaseSim):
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
            batch = list(pool.map(_sample_sim, [sims[i] for i in active]))
            raw_t = torch.from_numpy(np.stack([b[0] for b in batch])).to(dev)
            q_t = torch.from_numpy(np.stack([b[1] for b in batch])).to(dev)
            v_t = torch.from_numpy(np.stack([b[2] for b in batch])).to(dev)
            al_t = torch.from_numpy(np.stack([b[3] for b in batch])).to(dev)
            av_t = torch.from_numpy(np.stack([b[4] for b in batch])).to(dev)
            jm_t = torch.from_numpy(np.stack([b[5] for b in batch])).to(dev)
            fc4_t = torch.from_numpy(np.stack([b[6] for b in batch])).to(dev)

            instab = is_recovery_state_v3(raw_t)
            act_t = torch.as_tensor(active, device=dev, dtype=torch.long)
            ir_prev = in_rec[act_t]
            cs_prev = calm_streak[act_t]
            nxt_cs = torch.where(~instab, cs_prev + 1.0, torch.zeros_like(cs_prev))
            nxt_ir = torch.where(instab, torch.ones_like(ir_prev), ir_prev & (nxt_cs < 25.0))
            in_rec[act_t] = nxt_ir
            calm_streak[act_t] = torch.where(nxt_ir, nxt_cs, torch.zeros_like(nxt_cs))

            cue_mask = (~nxt_ir).float()
            vel_cmds = vel_cmd_fix.unsqueeze(0).expand(len(active), -1)
            obs163, _, _ = compute_hier_obs(
                raw_t, q_t, v_t, indep_q_t, indep_d_t, q_def_t, half_rng_t,
                fc4_t, a_filt[act_t], vel_cmds, cue_mask,
            )
            nobs = obs_norm(obs163)
            a_cmd = actor(nobs) if algo == 'fasttd3' else actor.mean_only(nobs)
            af_nxt = (1.0 - alpha) * a_filt[act_t] + alpha * a_cmd.clamp(-1.0, 1.0)
            a_filt[act_t] = af_nxt
            q_des = actions_to_qdes(af_nxt, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
            act_700 = mapper.pd_targets_to_actions(q_t, v_t, al_t, av_t, jm_t, q_des, n_iters=m_iters).cpu().numpy()

            rec_np = nxt_ir.cpu().numpy()
            for idx_w, r_flag in zip(active, rec_np):
                if sims[idx_w].first_fall_tick is None and bool(r_flag):
                    rec_ticks[idx_w] += 1
            list(pool.map(lambda item: item[0].step_one(item[1]), zip([sims[i] for i in active], act_700)))
            active = [i for i in active if should_continue(sims[i].tick, sims[i].first_fall_tick, HORIZON)]

    rows = []
    for idx_w, s in enumerate(sims):
        out = failure_outcome(s.first_failure, None, s.tick * DT, HORIZON * DT)
        t_surv = HORIZON * DT if s.first_failure is None else float(s.first_failure)
        rows.append(dict(
            id=s.case['id'],
            condition=s.case['condition'],
            survived=(not out['event']),
            reason=out['reason'],
            t_end=round(t_surv, 2),
            min_foot_rel_x=round(s.min_foot_rel_x, 3),
            max_hand_span=round(s.max_hand_span, 3),
            max_crossover=round(s.max_crossover, 3),
            max_yaw_deg=round(s.max_yaw_deg, 1),
            rec_frac=round(rec_ticks[idx_w] / max(1, s.tick), 4),
        ))
    return rows


def _eval_v2_main(a):
    import mujoco
    from human_fly.free_mocap import BODY
    from human_fly.mocap_learning import rate_command

    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')

    sel_rep = json.loads(Path(a.selection_report).read_text())
    sel_ids = {r['id'] for r in sel_rep['rows']}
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
    best_ckpt, best_score = None, (-1, -1)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for ck_path in ckpts:
            ck, actor, obs_norm = _load_hier_ckpt(ck_path, dev)
            t0 = time.monotonic()
            rows = _run_batched_hier_eval(
                ck, actor, obs_norm, mapper, struct, model, key_ids, states, command, body_id, cases, pool, dev,
            )
            dt_s = time.monotonic() - t0
            summary = {}
            for c_nm in conds:
                sub = [r for r in rows if r['condition'] == c_nm]
                if not sub:
                    continue
                summary[c_nm] = dict(
                    survived=int(sum(r['survived'] for r in sub)),
                    total=len(sub),
                    mean_t=round(float(np.mean([r['t_end'] for r in sub])), 2),
                    rec_frac=round(float(np.mean([r['rec_frac'] for r in sub])), 3),
                    foot_x=round(float(np.mean([r['min_foot_rel_x'] for r in sub])), 3),
                    hand_span=round(float(np.mean([r['max_hand_span'] for r in sub])), 3),
                    xover=round(float(np.mean([r['max_crossover'] for r in sub])), 3),
                    yaw=round(float(np.mean([r['max_yaw_deg'] for r in sub])), 1),
                )
            tot_surv = int(sum(r['survived'] for r in rows))
            mx_surv = summary.get('mixed', {}).get('survived', 0)
            if (mx_surv, tot_surv) > best_score:
                best_score = (mx_surv, tot_surv)
                best_ckpt = ck_path
            name = f'{ck_path.parent.name}/{ck_path.name}' if len(ckpts) > 1 else ck_path.name
            results[name] = dict(
                ckpt=str(ck_path), algo=ck.get('algo'), phase=ck.get('phase'),
                iteration=ck.get('iteration'), steps=ck.get('steps'),
                mixed_scale=ck.get('mixed_scale'), eval_s=round(dt_s, 1),
                total_survived=tot_surv, total_cases=len(rows), summary=summary, rows=rows,
            )
            print(f"\n=== {name} ({ck.get('algo')} {ck.get('phase')} it={ck.get('iteration')} | {dt_s:.1f}s) | TOTAL {tot_surv}/{len(rows)} ===", flush=True)
            for c_nm, st_c in summary.items():
                print(
                    f"  {c_nm:8s}: {st_c['survived']:2d}/{st_c['total']:2d} | mean_t={st_c['mean_t']:5.2f}s | rec={st_c['rec_frac']:.3f} "
                    f"| foot_x={st_c['foot_x']:+.3f}m | span={st_c['hand_span']:.3f}m "
                    f"| xover={st_c['xover']:+.3f}m | yaw={st_c['yaw']:5.1f}deg",
                    flush=True,
                )
            by_id = {r['id']: r for r in rows}
            for cid in ('mixed-091', 'mixed-051', 'mixed-050'):
                if cid in by_id:
                    r = by_id[cid]
                    print(
                        f"    {cid}: {r['reason']:14s} t={r['t_end']:5.2f}s foot_x={r['min_foot_rel_x']:+.3f}m "
                        f"span={r['max_hand_span']:.3f}m xover={r['max_crossover']:+.3f}m yaw={r['max_yaw_deg']:5.1f}deg",
                        flush=True,
                    )
            del actor
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()

        if a.showcase_json is not None and best_ckpt is not None:
            ck, actor, obs_norm = _load_hier_ckpt(best_ckpt, dev)
            sh_cases = _build_heavy_showcase_cases(calm_cases)
            sh_rows = _run_batched_hier_eval(
                ck, actor, obs_norm, mapper, struct, model, key_ids, states, command, body_id, sh_cases, pool, dev,
            )
            sh_surv = int(sum(r['survived'] for r in sh_rows))
            sh_out = dict(ckpt=str(best_ckpt), survived=sh_surv, total=len(sh_rows), rows=sh_rows)
            a.showcase_json.parent.mkdir(parents=True, exist_ok=True)
            a.showcase_json.write_text(json.dumps(sh_out, indent=2))
            print(f"\n=== Heavy Showcase ({best_ckpt.name}) | {sh_surv}/{len(sh_rows)} survived ===", flush=True)
            for r in sh_rows:
                print(
                    f"  {r['id']:28s}: {r['reason']:14s} t={r['t_end']:5.2f}s foot_x={r['min_foot_rel_x']:+.3f}m "
                    f"span={r['max_hand_span']:.3f}m xover={r['max_crossover']:+.3f}m yaw={r['max_yaw_deg']:5.1f}deg",
                    flush=True,
                )

    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(results, indent=2))
    print(f'\nWrote eval summary -> {a.out_json}', flush=True)


def _bc_warmstart_main(a):
    """Behavior-clone 37-DOF `LatticeActor` from `graph-bal4` walking + `omni_clip_bank`."""
    import mujoco
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.free_mocap import BODY, PREPARED
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.mocap_learning import rate_command
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_observations import physical_batch
    from human_fly.warp_resident_reset import ResidentResetBank
    from scripts.gpu_dapg import load_graph_student

    a.out.mkdir(parents=True, exist_ok=True)
    if a.cloud_unthrottled:
        if Path('/dev/dxg').exists() or 'microsoft' in os.uname().release.lower():
            raise RuntimeError('Refusing --cloud-unthrottled on WSL2/WDDM host!')
        import warp as wp
        import mujoco_warp as mjw
        wp.init()
        wp.set_device(a.device)
        from scripts.mjwarp_tools import put_pinned_model
    else:
        from scripts.mjwarp_tools import load_warp, put_pinned_model
        wp, mjw, _ = load_warp(a.device)

    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(int(rng.integers(2**62)))

    model = mujoco.MjModel.from_binary_path(str(BODY))
    struct = extract_skeleton_structure(model)
    mapper = MuscleMapper(struct, reg=1e-3, n_iters=a.mapper_iters, compensate_passive=True).to(dev)
    q_def_np, pos_span_np, neg_span_np, half_rng_np = build_default_pose_and_spans(struct)
    q_def_t = torch.from_numpy(q_def_np).to(dev)
    pos_span_t = torch.from_numpy(pos_span_np).to(dev)
    neg_span_t = torch.from_numpy(neg_span_np).to(dev)
    half_rng_t = torch.from_numpy(half_rng_np).to(dev)
    indep_q_t = torch.from_numpy(struct.indep_qpos_idx).to(dev)
    indep_d_t = torch.from_numpy(struct.indep_dof_idx).to(dev)
    jnt_lo_t = torch.from_numpy(struct.jnt_lo).to(dev)
    jnt_hi_t = torch.from_numpy(struct.jnt_hi).to(dev)

    body_id = {model.body(i).name: i for i in range(model.nbody)}
    key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
    floor_z = float(model.geom_pos[model.geom('floor').id, 2])
    tr_id, cr_id = body_id['toes_r'], body_id['calcn_r']
    tl_id, cl_id = body_id['toes_l'], body_id['calcn_l']

    # --- Source 1: Closed-loop GPU rollout of pretrained muscle-space walking student ---
    n_walk_w = 256
    roll_ticks = 160
    zt = np.load(a.templates_npz, allow_pickle=False)
    n_walk_tpl = min(64, len(zt['qpos']))
    wm, _ = put_pinned_model(model, mjw, wp)
    helper = BalanceFeatures(model)
    template_arrays, first = None, None
    for row_i in range(n_walk_tpl):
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
    wd = mjw.put_data(model, first, nworld=n_walk_w, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=1_500_000_000)
    cmd_vec = rate_command('walk_forward', (1.0, 0.0), 1.0)
    commands = torch.as_tensor(cmd_vec, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_walk_w, -1).contiguous()
    f0 = torch.zeros((n_walk_w, roll_ticks + 10, 3), device=dev, dtype=torch.float32)
    b0 = torch.zeros((n_walk_w, roll_ticks + 10), device=dev, dtype=torch.int64)
    pacer = GentleGpuPacer(torch, wp, enabled=(cuda and not a.cloud_unthrottled), pause_ms=a.pause_ms, substep_pause_ms=a.substep_pause_ms)
    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=key_ids, pelvis=helper.root, upper=helper.upper,
        floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=commands, horizons=torch.full((n_walk_w,), roll_ticks + 5, device=dev, dtype=torch.int64),
        choose_templates=lambda idx: torch.randint(0, n_walk_tpl, idx.shape, device=dev),
        force=f0, force_body=b0, choose_schedules=lambda idx: (f0[idx], b0[idx]),
        use_cuda_graph=bool(cuda and a.cloud_unthrottled), pacer=pacer, substep_chunk=a.substep_chunk,
    )

    student = load_graph_student(a.bc_student_ckpt, arithmetic='dense').to(dev).eval()
    qpos_live = wp.to_torch(wd.qpos)
    qvel_live = wp.to_torch(wd.qvel)
    actlen_live = wp.to_torch(wd.actuator_length)
    actvel_live = wp.to_torch(wd.actuator_velocity)
    xpos_live = wp.to_torch(wd.xpos)

    all_idx = torch.arange(n_walk_w, device=dev, dtype=torch.int64)
    backend.needs_reset.fill_(True)
    raw = backend.reset(all_idx)
    a_filt = qdes_to_actions(qpos_live[:, indep_q_t].float(), q_def_t, pos_span_t, neg_span_t)
    vel_cmd_w = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float32).unsqueeze(0).expand(n_walk_w, -1)
    cue_w = torch.ones((n_walk_w,), device=dev, dtype=torch.float32)
    z10 = torch.zeros((n_walk_w, 10), device=dev, dtype=torch.float32)
    stud_state = None

    walk_obs_list, walk_act_list = [], []
    with torch.inference_mode():
        for _ in range(roll_ticks):
            fc4 = torch.stack((
                xpos_live[:, tr_id, 2] - floor_z, xpos_live[:, cr_id, 2] - floor_z,
                xpos_live[:, tl_id, 2] - floor_z, xpos_live[:, cl_id, 2] - floor_z,
            ), dim=-1)
            obs163, _, _ = compute_hier_obs(
                torch.cat((raw, z10), dim=1), qpos_live, qvel_live, indep_q_t, indep_d_t,
                q_def_t, half_rng_t, fc4, a_filt, vel_cmd_w, cue_w,
            )
            act_seq, stud_state = student.sequence(raw.unsqueeze(1), state=stud_state)
            act_s = act_seq[:, 0].clamp(-1.0, 1.0)
            c_s = torch.sigmoid(5.0 * (act_s - 0.5))
            jm = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
            a_mat, tau_pas = mapper.build_torque_matrix(qpos_live, actlen_live, actvel_live, jm)
            tau_pd = torch.bmm(a_mat, c_s.unsqueeze(-1)).squeeze(-1) + tau_pas.clamp(-400.0, 400.0)
            q_des_star = qpos_live[:, indep_q_t].float() + (tau_pd + mapper.kd_default * qvel_live[:, indep_d_t].float()) / mapper.kp_default
            a_star = qdes_to_actions(q_des_star.clamp(jnt_lo_t, jnt_hi_t), q_def_t, pos_span_t, neg_span_t)

            alive = (raw[:, 0] > 0.72) & (raw[:, 6] > 0.85)
            if bool(alive.any()):
                walk_obs_list.append(obs163[alive].float())
                walk_act_list.append(a_star[alive].float())
            a_filt = (1.0 - a.alpha_smooth) * a_filt + a.alpha_smooth * a_star
            _, _, term, trunc = backend.step(act_s)
            done = torch.nonzero(term | trunc, as_tuple=False).flatten()
            if len(done):
                backend.reset(done)
                raw = backend.observation
                a_filt[done] = qdes_to_actions(qpos_live[done][:, indep_q_t].float(), q_def_t, pos_span_t, neg_span_t)
                if stud_state is not None:
                    stud_state[:, done] = 0.0
            else:
                raw = backend.observation

    walk_obs = torch.cat(walk_obs_list, dim=0)
    walk_act = torch.cat(walk_act_list, dim=0)
    print(f'[BC Warm-Start] Collected {len(walk_obs)} closed-loop graph-bal4 transitions.', flush=True)
    del backend, bank, wd, wm, templates, student
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()

    # --- Source 2: Omnidirectional athletic recovery clips from omni_clip_bank.npz ---
    zc = np.load(a.omni_clips_npz, allow_pickle=True)
    q_all = zc['qpos']
    v_all = zc['qvel']
    ranges = json.loads(str(zc['ranges'].item() if hasattr(zc['ranges'], 'item') else zc['ranges']))
    d_cpu = mujoco.MjData(model)
    pelv_id = body_id['pelvis']
    n_f = len(q_all)
    qpos_c = np.zeros((n_f, model.nq), dtype=np.float32)
    qvel_c = np.zeros((n_f, model.nv), dtype=np.float32)
    act_c = np.full((n_f, model.nu), 0.05, dtype=np.float32)
    xpos_c = np.zeros((n_f, model.nbody, 3), dtype=np.float32)
    xmat_c = np.zeros((n_f, model.nbody, 3, 3), dtype=np.float32)
    alen_c = np.zeros((n_f, model.nu), dtype=np.float32)
    avel_c = np.zeros((n_f, model.nu), dtype=np.float32)
    for fi in range(n_f):
        mujoco.mj_resetData(model, d_cpu)
        d_cpu.qpos[:] = q_all[fi]
        d_cpu.qvel[:] = v_all[fi]
        d_cpu.act[:] = 0.05
        mujoco.mj_forward(model, d_cpu)
        qpos_c[fi] = d_cpu.qpos
        qvel_c[fi] = d_cpu.qvel
        xpos_c[fi] = d_cpu.xpos
        xmat_c[fi] = d_cpu.xmat.reshape(model.nbody, 3, 3)
        alen_c[fi] = d_cpu.actuator_length
        avel_c[fi] = d_cpu.actuator_velocity

    valid_idx, nxt_idx = [], []
    for rng_item in ranges:
        s_i, e_i = int(rng_item['start']), int(rng_item['end'])
        for fi in range(s_i, e_i - 2):
            valid_idx.append(fi)
            nxt_idx.append(fi + 2)
    valid_idx = np.asarray(valid_idx, dtype=np.int64)
    nxt_idx = np.asarray(nxt_idx, dtype=np.int64)

    vals_t = dict(
        qpos=torch.from_numpy(qpos_c[valid_idx]).to(dev),
        qvel=torch.from_numpy(qvel_c[valid_idx]).to(dev),
        act=torch.from_numpy(act_c[valid_idx]).to(dev),
        xpos=torch.from_numpy(xpos_c[valid_idx]).to(dev),
        xmat=torch.from_numpy(xmat_c[valid_idx]).to(dev),
        actuator_length=torch.from_numpy(alen_c[valid_idx]).to(dev),
        actuator_velocity=torch.from_numpy(avel_c[valid_idx]).to(dev),
    )
    phys_omni = physical_batch(vals_t, key_ids, pelv_id)
    n_o = len(valid_idx)
    raw_omni = torch.cat((phys_omni, torch.zeros((n_o, 25), device=dev, dtype=torch.float32)), dim=1)
    fc4_o = torch.stack((
        vals_t['xpos'][:, tr_id, 2] - floor_z, vals_t['xpos'][:, cr_id, 2] - floor_z,
        vals_t['xpos'][:, tl_id, 2] - floor_z, vals_t['xpos'][:, cl_id, 2] - floor_z,
    ), dim=-1)
    hn_o = torch.hypot(phys_omni[:, 1], phys_omni[:, 3]).clamp_min(1e-6)
    c_o, s_o = phys_omni[:, 1] / hn_o, phys_omni[:, 3] / hn_o
    v_fwd_o = c_o * phys_omni[:, 86] + s_o * phys_omni[:, 87]
    v_lat_o = -s_o * phys_omni[:, 86] + c_o * phys_omni[:, 87]
    w_yaw_o = phys_omni[:, 91]
    vel_cmd_o = torch.stack((v_fwd_o, v_lat_o, w_yaw_o), dim=-1)
    cue_o = torch.zeros((n_o,), device=dev, dtype=torch.float32)

    q_ind_cur = vals_t['qpos'][:, indep_q_t].float()
    q_ind_nxt = torch.from_numpy(qpos_c[nxt_idx]).to(dev)[:, indep_q_t].float()
    a_prev_o = qdes_to_actions(q_ind_cur, q_def_t, pos_span_t, neg_span_t)
    q_des_o = (q_ind_cur + 1.4 * (q_ind_nxt - q_ind_cur)).clamp(jnt_lo_t, jnt_hi_t)
    omni_act = qdes_to_actions(q_des_o, q_def_t, pos_span_t, neg_span_t)
    omni_obs, _, _ = compute_hier_obs(
        raw_omni, vals_t['qpos'], vals_t['qvel'], indep_q_t, indep_d_t,
        q_def_t, half_rng_t, fc4_o, a_prev_o, vel_cmd_o, cue_o,
    )
    print(f'[BC Warm-Start] Built {len(omni_obs)} omnidirectional clip transitions.', flush=True)

    # Fit obs_norm using 70% walk / 30% omni proportions
    obs_norm = RunningObsNorm(OBS_DIM).to(dev)
    obs_norm.update(walk_obs)
    omni_rep = max(1, round((0.30 / 0.70) * len(walk_obs) / max(1, len(omni_obs))))
    for _ in range(omni_rep):
        obs_norm.update(omni_obs)

    actor = LatticeActor().to(dev)
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.bc_epochs), eta_min=1e-4)
    bsz = 1024
    n_w_b = 716
    n_o_b = bsz - n_w_b
    steps_per_ep = max(10, len(walk_obs) // n_w_b)

    for ep in range(1, a.bc_epochs + 1):
        actor.train()
        mse_sum = 0.0
        for _ in range(steps_per_ep):
            iw = torch.randint(0, len(walk_obs), (n_w_b,), device=dev)
            io = torch.randint(0, len(omni_obs), (n_o_b,), device=dev)
            xb = obs_norm(torch.cat((walk_obs[iw], omni_obs[io]), dim=0))
            yb = torch.cat((walk_act[iw], omni_act[io]), dim=0)
            pred = actor.mean_only(xb)
            loss = 0.5 * F.mse_loss(pred, yb) + 0.5 * F.smooth_l1_loss(pred, yb, beta=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            mse_sum += float(F.mse_loss(pred.detach(), yb).item())
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == a.bc_epochs:
            actor.eval()
            with torch.no_grad():
                w_mse = float(F.mse_loss(actor.mean_only(obs_norm(walk_obs)), walk_act).item())
                o_mse = float(F.mse_loss(actor.mean_only(obs_norm(omni_obs)), omni_act).item())
            print(f'[BC ep {ep:2d}/{a.bc_epochs}] batch_mse={mse_sum/steps_per_ep:.5f} walk_mse={w_mse:.5f} omni_mse={o_mse:.5f}', flush=True)

    payload = dict(
        algo='ppo_lattice',
        phase='bc',
        obs_dim=OBS_DIM,
        act_dim=ACT_DIM,
        alpha_smooth=float(a.alpha_smooth),
        hold_ticks=int(a.hold_ticks),
        mapper_iters=int(a.mapper_iters),
        iteration=int(a.bc_epochs),
        steps=int(len(walk_obs) + len(omni_obs)),
        mixed_scale=0.55,
        actor_state_dict={k: v.detach().cpu() for k, v in actor.state_dict().items()},
        obs_norm_state_dict={k: v.detach().cpu() for k, v in obs_norm.state_dict().items()},
        config={k: str(v) for k, v in vars(a).items()},
    )
    out_pt = a.out / 'teacher-bc.pt'
    torch.save(payload, out_pt, _use_new_zipfile_serialization=False)
    print(f'Saved BC warm-start checkpoint -> {out_pt}', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('train', 'eval-v2', 'bc-warmstart'), default='train')
    p.add_argument('--algo', choices=('fasttd3', 'ppo_lattice'), default='fasttd3')
    p.add_argument('--phase', choices=('2a', '2b'), default='2a')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cloud-unthrottled', action='store_true')
    p.add_argument('--resume-ckpt', type=Path, default=None)
    p.add_argument('--templates-npz', type=Path, default=None)
    p.add_argument('--templates', type=int, default=80)
    p.add_argument('--out', type=Path)
    p.add_argument('--worlds', type=int, default=1024)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--horizon', type=int, default=1500)
    p.add_argument('--hold-ticks', type=int, default=1)
    p.add_argument('--alpha-smooth', type=float, default=0.65)
    p.add_argument('--mapper-iters', type=int, default=15)
    p.add_argument('--bc-student-ckpt', type=Path, default=None)
    p.add_argument('--omni-clips-npz', type=Path, default=None)
    p.add_argument('--bc-epochs', type=int, default=40)
    p.add_argument('--mix-v3', default='calm:0.06,wind:0.08,lateral:0.08,back:0.08,mixed:0.50,heavy:0.20')
    p.add_argument('--iterations', type=int, default=200)
    p.add_argument('--seconds', type=float, default=720.0)
    p.add_argument('--lr', type=float, default=3.0e-4)
    p.add_argument('--critic-lr', type=float, default=5.0e-4)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=2048)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--utd', type=int, default=4)
    p.add_argument('--replay-cap', type=int, default=1_500_000)
    p.add_argument('--critic-warmup', type=int, default=2)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--mixed-scale-start', type=float, default=0.55)
    p.add_argument('--mixed-scale-end', type=float, default=0.95)
    p.add_argument('--scale-spread', type=float, default=0.25)
    p.add_argument('--curriculum-up', type=float, default=0.55)
    p.add_argument('--curriculum-down', type=float, default=0.25)
    p.add_argument('--curriculum-step', type=float, default=0.10)
    p.add_argument('--save-every', type=int, default=20)
    p.add_argument('--save-minutes', type=float, default=6.0)
    p.add_argument('--pause-ms', type=float, default=9.0)
    p.add_argument('--substep-pause-ms', type=float, default=3.5)
    p.add_argument('--substep-chunk', type=int, default=5)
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
    if a.mode == 'train':
        if a.templates_npz is None or a.out is None:
            raise ValueError('--templates-npz and --out are required for --mode train')
        _train_main(a)
    elif a.mode == 'bc-warmstart':
        if any(x is None for x in (a.bc_student_ckpt, a.omni_clips_npz, a.templates_npz, a.out)):
            raise ValueError('bc-warmstart requires --bc-student-ckpt, --omni-clips-npz, --templates-npz, --out')
        _bc_warmstart_main(a)
    else:
        if any(x is None for x in (a.teacher_ckpt, a.cases_json, a.selection_report, a.init_states_npz, a.out_json)):
            raise ValueError('eval-v2 requires --teacher-ckpt, --cases-json, --selection-report, --init-states-npz, --out-json')
        _eval_v2_main(a)


if __name__ == '__main__':
    main()
