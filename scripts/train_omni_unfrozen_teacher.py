"""Full-Authority Yaw-Invariant Arm-Decoupled Recovery Teacher (`OmniUnfrozenTeacher`).

Solves the 5 structural bottlenecks that held `res33` at `0/20 mixed`:
1. Body-frame pelvis-heading canonicalization (`canonicalize_yaw_obs`): spins of
   90-170 deg stay completely in-distribution.
2. Arm-decoupled Stage 0 DAgger + jitter: breaks the spurious arm-as-gait-clock
   coupling so wide outward arm flings (`> 1.0 m` span) never crash walking.
3. Dead-zone-free `s = sqrt(ctrl)` parameterization + pure region-isolated
   31-D anatomical synergies + 32-D calm walking SVD (`M_63`), completely
   excluding spine-yanking `LD`/`PECM` from arm rows.
4. Full-authority 100% unfrozen 63-D recovery network (`rec_net`) with ZERO
   frozen straight-forward `u_walk` tether, bumpless entry, smooth `60 ms`
   macro-action filtering (`hold_ticks=3, alpha_smooth=0.45`), and hysteresis.
5. Survival-first `mixed`/`heavy` PPO reward on 1,024 Warp worlds with a broad
   impulse & multi-pulse curriculum (`0.55 -> 0.90+`).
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.train_omni_unfrozen_teacher', *sys.argv[1:]], _env)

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

from scripts.train_hybrid_teacher import is_recovery_state_v3
from scripts.train_joint63_teacher import (
    JOINT_DIM,
    SKEL_DIM,
    COMPACT_TEMP_DIM,
    _make_walk_trunk,
    compute_skeletal_ema_step,
)
from scripts.train_standalone_teacher import (
    PRIV_OBS_RAW_DIM,
    V3_CONDITIONS,
    StandaloneCaseSim,
    _build_heavy_showcase_cases,
    _schedule_aux_v3,
    diag_kl,
    diag_log_prob,
    parse_mix_v3,
)
from scripts.train_synergy_teacher import NUM_SYNERGIES, build_moment_arm_basis

WALK_SVD_DIM = 32
OMNI_DIM = WALK_SVD_DIM + NUM_SYNERGIES  # 63
OMNI_FEAT_DIM = COMPACT_TEMP_DIM + OMNI_DIM + 2  # 474
REC_LOG_STD_MIN = math.log(0.08)
REC_LOG_STD_MAX = math.log(1.40)

C_MIN = 1.0 / (1.0 + math.exp(7.5))
C_MAX = 1.0 / (1.0 + math.exp(-2.5))
S_MIN = math.sqrt(C_MIN)
S_MAX = math.sqrt(C_MAX)

_ARM_JOINT_KWS = (
    'elv', 'shoulder', 'elbow', 'pro_sup', 'wrist', 'clav', 'scap',
    'hum', 'hand', 'sternoclav', 'acromio', 'unrot',
)
_ARM_EXACT_NAMES = frozenset(('deviation_r', 'flexion_r', 'deviation_l', 'flexion_l'))


def u_to_s(u: torch.Tensor) -> torch.Tensor:
    """Map pre-tanh muscle command `u` to dead-zone-free `s = sqrt(ctrl)`."""
    c = torch.sigmoid(5.0 * (torch.tanh(u) - 0.5)).clamp(C_MIN, C_MAX)
    return c.sqrt()


def s_to_act(s: torch.Tensor) -> torch.Tensor:
    """Invert `s = sqrt(ctrl)` cleanly to bounded simulator action `[-1, 1]`."""
    c = s.clamp(S_MIN, S_MAX).square().clamp(C_MIN, C_MAX)
    return (0.5 + 0.2 * torch.logit(c)).clamp(-1.0, 1.0)


def canonicalize_yaw_obs(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate horizontal vectors into pelvis-heading frame `(hx, hy) -> (+|h|, 0)`."""
    o = obs.clone()
    raw = o[..., :2304]
    hx = raw[..., 1]
    hy = raw[..., 3]
    hn = torch.hypot(hx, hy).clamp_min(1e-6)
    c = hx / hn
    s = hy / hn

    def _rot_pair(t: torch.Tensor, ix: int, iy: int) -> None:
        vx = t[..., ix].clone()
        vy = t[..., iy].clone()
        t[..., ix] = c * vx + s * vy
        t[..., iy] = -s * vx + c * vy

    _rot_pair(raw, 1, 3)
    _rot_pair(raw, 2, 4)
    _rot_pair(raw, 86, 87)
    _rot_pair(raw, 89, 90)
    for k in range(6):
        _rot_pair(raw, 2271 + 3 * k, 2272 + 3 * k)
    raw[..., 2301] = 1.0
    raw[..., 2302] = 0.0

    if o.shape[-1] >= 2310:
        _rot_pair(o, 2304, 2305)
        _rot_pair(o, 2307, 2308)
    return o, c, s


def get_arm_obs_indices(model) -> tuple[list[int], list[int]]:
    """Return `(arm_q_obs_idx, arm_v_obs_idx)` inside `obs[..., :171]` dynamically."""
    arm_q, arm_v = [], []
    for j in range(1, model.njnt):
        nm = model.joint(j).name
        nl = nm.lower()
        if nm in _ARM_EXACT_NAMES or any(k in nl for k in _ARM_JOINT_KWS):
            qadr = int(model.jnt_qposadr[j])
            vadr = int(model.jnt_dofadr[j])
            arm_q.append(qadr)         # q[:, 7:] starts at obs idx 7
            arm_v.append(92 + vadr - 6)  # v[:, 6:] starts at obs idx 92
    return sorted(arm_q), sorted(arm_v)


def build_clean_synergy_basis(model, group_index, states_list=None) -> torch.Tensor:
    """Build `(31, 138)` unit-norm synergy basis with zero cross-region or LD/PECM leakage."""
    raw = build_moment_arm_basis(model, group_index, states_list=states_list).float().clone()

    leg_mask = torch.zeros(138, dtype=torch.bool)
    leg_mask[0:44] = True

    trunk_mask = torch.zeros(138, dtype=torch.bool)
    trunk_mask[44:46] = True
    trunk_mask[67:69] = True
    trunk_mask[90:99] = True
    trunk_mask[110:123] = True
    trunk_mask[134:138] = True

    neck_mask = torch.zeros(138, dtype=torch.bool)
    neck_mask[99:110] = True
    neck_mask[123:134] = True

    arm_mask = torch.zeros(138, dtype=torch.bool)
    arm_mask[46:53] = True
    arm_mask[55:67] = True
    arm_mask[69:76] = True
    arm_mask[78:90] = True

    raw[0:12, ~leg_mask] = 0.0
    raw[12:18, ~trunk_mask] = 0.0
    raw[18:21, ~neck_mask] = 0.0
    raw[21:31, ~arm_mask] = 0.0
    return raw / raw.norm(dim=1, keepdim=True).clamp_min(1e-8)


def omni63_gains(device=None) -> torch.Tensor:
    """Column gains weighting `V_walk_32` and `b31_clean_unit` inside `M_63`."""
    g = torch.empty((OMNI_DIM,), dtype=torch.float32, device=device)
    g[0:32] = 0.30
    g[32:44] = 0.35
    g[44:53] = 0.35
    g[53:63] = 1.10
    return g


def initial_omni63_std(device=None) -> torch.Tensor:
    """Well-conditioned initial exploration std across all 63 dims (var ratio <= 2.56x)."""
    std = torch.empty((OMNI_DIM,), dtype=torch.float32, device=device)
    std[0:32] = 0.25
    std[32:44] = 0.32
    std[44:53] = 0.32
    std[53:63] = 0.40
    return std


def build_omni63_basis(s_samples: torch.Tensor, b31_clean_unit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `(s_mean_138, V_walk_32x138, M_63x138)` in `s = sqrt(ctrl)` space."""
    s_f = s_samples.float().clamp(S_MIN, S_MAX)
    s_mean = s_f.mean(dim=0)
    _, _, vh = torch.linalg.svd(s_f - s_mean.unsqueeze(0), full_matrices=False)
    v_walk = vh[:WALK_SVD_DIM]
    raw_63 = torch.cat((v_walk, b31_clean_unit.float()), dim=0)
    gains = omni63_gains(raw_63.device)
    m_63 = gains.unsqueeze(1) * raw_63
    return s_mean.float(), v_walk.float(), m_63.float()


def _make_omni_rec_trunk() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(OMNI_FEAT_DIM, 512),
        nn.LayerNorm(512),
        nn.SiLU(),
        nn.Linear(512, 512),
        nn.LayerNorm(512),
        nn.SiLU(),
        nn.Linear(512, 256),
        nn.LayerNorm(256),
        nn.SiLU(),
    )


class OmniUnfrozenTeacher(nn.Module):
    """Frozen calm walk policy + 100% unfrozen yaw-invariant 63-D recovery policy."""

    def __init__(
        self,
        mean: torch.Tensor,
        scale: torch.Tensor,
        s_mean: torch.Tensor,
        v_walk32: torch.Tensor,
        basis_m63: torch.Tensor,
        walk_u_mean: torch.Tensor,
        walk_basis_q: torch.Tensor,
    ):
        super().__init__()
        self.register_buffer('mean', mean.detach().clone().float())
        self.register_buffer('scale', scale.detach().clone().float())
        self.register_buffer('s_mean', s_mean.detach().clone().float())
        self.register_buffer('v_walk32', v_walk32.detach().clone().float())
        self.register_buffer('basis_m63', basis_m63.detach().clone().float())
        self.register_buffer('walk_u_mean', walk_u_mean.detach().clone().float())
        self.register_buffer('walk_basis_q', walk_basis_q.detach().clone().float())

        self.walk_trunk = _make_walk_trunk()
        self.walk_z_head = nn.Linear(256, JOINT_DIM)

        self.rec_trunk = _make_omni_rec_trunk()
        self.rec_z_head = nn.Linear(256, OMNI_DIM)
        nn.init.orthogonal_(self.rec_z_head.weight, gain=0.01)
        nn.init.zeros_(self.rec_z_head.bias)
        self.rec_log_std = nn.Parameter(initial_omni63_std().log())

    def load_frozen_walk_ckpt(self, ck_path: Path) -> None:
        """Load frozen calm walk policy weights from a `Joint63Teacher` checkpoint."""
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        sd = ck['teacher_state_dict']
        dev = self.walk_u_mean.device
        self.walk_u_mean.copy_(sd['u_mean'].to(dev, dtype=torch.float32))
        self.walk_basis_q.copy_(sd['basis_q'].to(dev, dtype=torch.float32))
        w_sd = {}
        for k, v in sd.items():
            if k.startswith('trunk.'):
                w_sd['walk_trunk.' + k[len('trunk.'):]] = v.to(dev)
            elif k.startswith('z_head.'):
                w_sd['walk_z_head.' + k[len('z_head.'):]] = v.to(dev)
        self.load_state_dict(w_sd, strict=False)
        self.freeze_walk()

    def freeze_walk(self) -> None:
        for p in list(self.walk_trunk.parameters()) + list(self.walk_z_head.parameters()):
            p.requires_grad_(False)

    def rec_parameters(self) -> list[nn.Parameter]:
        return list(self.rec_trunk.parameters()) + list(self.rec_z_head.parameters()) + [self.rec_log_std]

    def walk_u_from_feat(self, feat_409_raw: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            mz_w = self.walk_z_head(self.walk_trunk(feat_409_raw)).clamp(-12.0, 12.0)
            return (self.walk_u_mean + mz_w @ self.walk_basis_q.T).clamp(-1.6, 1.8)

    def build_rec_feat(
        self,
        feat_409_canon: torch.Tensor,
        z_cur: torch.Tensor,
        c_yaw: torch.Tensor,
        s_yaw: torch.Tensor,
        cue_mask: float = 1.0,
    ) -> torch.Tensor:
        cue = torch.stack((1.0 - c_yaw, s_yaw), dim=-1) * float(cue_mask)
        return torch.cat((feat_409_canon, (z_cur / 4.0).clamp(-4.0, 4.0), cue), dim=-1)

    def rec_dist_params(self, feat_474: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mz = self.rec_z_head(self.rec_trunk(feat_474)).clamp(-12.0, 12.0)
        ls = self.rec_log_std.clamp(REC_LOG_STD_MIN, REC_LOG_STD_MAX).expand_as(mz)
        return mz, ls

    def project_s(self, z_63: torch.Tensor) -> torch.Tensor:
        return (self.s_mean + z_63 @ self.basis_m63).clamp(S_MIN, S_MAX)

    def project_z_walk(self, s_targ: torch.Tensor) -> torch.Tensor:
        """Project target `s_targ` onto the first 32 calm-walk SVD dims (+ 31 zeros)."""
        z_walk = ((s_targ.clamp(S_MIN, S_MAX) - self.s_mean) @ self.v_walk32.T) / 0.30
        zeros = s_targ.new_zeros((*s_targ.shape[:-1], NUM_SYNERGIES))
        return torch.cat((z_walk, zeros), dim=-1).clamp(-12.0, 12.0)


class OmniUnfrozenCritic(nn.Module):
    """Privileged asymmetric critic over exact 474-D canonicalized + filter + cue state."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OMNI_FEAT_DIM, 512),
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

    def forward(self, feat_474: torch.Tensor) -> torch.Tensor:
        return 100.0 * self.net(feat_474)[..., 0]


def update_recovery_hysteresis(
    instab_trig: torch.Tensor,
    c_yaw: torch.Tensor,
    s_yaw: torch.Tensor,
    in_rec_prev: torch.Tensor,
    rec_ticks_prev: torch.Tensor,
    calm_streak_prev: torch.Tensor,
    min_rec_ticks: int = 75,
    exit_calm_ticks: int = 25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hysteretic recovery state machine (`75` min ticks, `25` calm heading ticks to exit)."""
    can_be_calm = (~instab_trig) & (s_yaw.abs() < 0.30) & (c_yaw > 0.90)
    entered = (~in_rec_prev) & instab_trig

    streak_while = torch.where(can_be_calm, calm_streak_prev + 1.0, torch.zeros_like(calm_streak_prev))
    ticks_while = rec_ticks_prev + 1.0
    keep_rec = in_rec_prev & ~((ticks_while >= float(min_rec_ticks)) & (streak_while >= float(exit_calm_ticks)))

    nxt_in_rec = entered | keep_rec
    nxt_rec_ticks = torch.where(entered, torch.ones_like(rec_ticks_prev), torch.where(keep_rec, ticks_while, torch.zeros_like(rec_ticks_prev)))
    nxt_calm_streak = torch.where(keep_rec, streak_while, torch.zeros_like(calm_streak_prev))
    return nxt_in_rec, entered, nxt_rec_ticks, nxt_calm_streak


def step_omni_hold(
    nxt_in_rec: torch.Tensor,
    entered: torch.Tensor,
    hold_rem: torch.Tensor,
    held_z_cmd: torch.Tensor,
    z_cur_prev: torch.Tensor,
    mz: torch.Tensor,
    ls: torch.Tensor | None = None,
    hold_ticks: int = 3,
    alpha_smooth: float = 0.45,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bumpless entry + smooth `hold_ticks` macro-decision update on `nxt_in_rec`."""
    is_dec_rec = nxt_in_rec & (entered | (hold_rem <= 0.5))
    if deterministic:
        z_cand = mz
        lp_cand = torch.zeros_like(hold_rem)
    else:
        assert ls is not None
        z_cand = mz + torch.exp(ls) * torch.randn_like(mz)
        lp_cand = diag_log_prob(mz, ls, z_cand)

    nxt_held_cmd = torch.where(
        nxt_in_rec.unsqueeze(-1),
        torch.where(is_dec_rec.unsqueeze(-1), z_cand, held_z_cmd),
        torch.zeros_like(held_z_cmd),
    )
    z_base = torch.where(entered.unsqueeze(-1), mz, z_cur_prev)
    z_smooth = (1.0 - float(alpha_smooth)) * z_base + float(alpha_smooth) * nxt_held_cmd
    nxt_z_cur = torch.where(nxt_in_rec.unsqueeze(-1), z_smooth, torch.zeros_like(z_cur_prev))

    lp = torch.where(is_dec_rec, lp_cand, torch.zeros_like(lp_cand))
    rem_after = torch.full_like(hold_rem, float(max(0, hold_ticks - 1)))
    rem_dec = (hold_rem - 1.0).clamp_min(0.0)
    nxt_hold_rem = torch.where(
        nxt_in_rec,
        torch.where(is_dec_rec, rem_after, rem_dec),
        torch.zeros_like(hold_rem),
    )
    return nxt_z_cur, nxt_held_cmd, is_dec_rec, lp, nxt_hold_rem, z_cand


def omni_ppo_update(
    teacher: OmniUnfrozenTeacher,
    popt: torch.optim.Optimizer,
    feat_flat: torch.Tensor,
    z_cmd_flat: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    dec_flat: torch.Tensor,
    *,
    epochs: int = 4,
    minibatch: int = 1024,
    clip: float = 0.20,
    target_kl: float = 0.08,
    lr_mult: float = 1.0,
    base_lr: float = 3.0e-4,
    z_reg: float = 1e-5,
    heartbeat=None,
) -> dict:
    """Decision-tick-only Diagonal Gaussian PPO update for unfrozen 63-D `rec_net`."""
    dev = feat_flat.device
    dec_idx = torch.nonzero(dec_flat, as_tuple=False).flatten()
    n_dec = int(len(dec_idx))
    dec_frac = float(n_dec / max(1, len(dec_flat)))
    if n_dec < 64:
        return dict(
            actor_steps=0, kl=0.0, pl=0.0, clipfrac=0.0, reverted=0,
            lr_mult=lr_mult, z_std=0.0, z_maxabs=0.0, dec_frac=dec_frac,
        )

    feat_d = feat_flat[dec_idx]
    z_d = z_cmd_flat[dec_idx]
    old_lp_d = old_lp[dec_idx]
    adv_d = adv[dec_idx]
    nadv = (adv_d - adv_d.mean()) / (adv_d.std() + 1e-8)

    kl_n = min(n_dec, 4096)
    kl_idx = torch.randperm(n_dec, device=dev)[:kl_n]
    with torch.no_grad():
        m_old, ls_old = teacher.rec_dist_params(feat_d[kl_idx])

    params = teacher.rec_parameters()
    for g_ in popt.param_groups:
        g_['lr'] = base_lr * lr_mult

    pl_sum, clip_sum, kl_sum = 0.0, 0.0, 0.0
    actor_steps, reverted, opt_mb = 0, 0, 0
    stop = False

    for _ in range(epochs):
        if stop:
            break
        backup = [q.detach().clone() for q in params]
        order = torch.randperm(n_dec, device=dev)
        ep_mb = 0
        for s0 in range(0, n_dec, minibatch):
            idx = order[s0:s0 + minibatch]
            if len(idx) < 16 and n_dec >= minibatch:
                continue
            mz, ls = teacher.rec_dist_params(feat_d[idx])
            lp = diag_log_prob(mz, ls, z_d[idx])
            ratio = (lp - old_lp_d[idx]).clamp(-10.0, 10.0).exp()
            surr = torch.min(ratio * nadv[idx], ratio.clamp(1.0 - clip, 1.0 + clip) * nadv[idx]).mean()
            loss = -surr + z_reg * mz.square().mean()
            popt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 0.5)
            popt.step()
            with torch.no_grad():
                pl_sum += float(-surr.detach())
                clip_sum += float(((ratio - 1.0).abs() > clip).float().mean())
            ep_mb += 1
        if ep_mb == 0:
            break
        opt_mb += ep_mb
        actor_steps += 1
        if heartbeat is not None:
            heartbeat.beat()

        with torch.no_grad():
            m_new, ls_new = teacher.rec_dist_params(feat_d[kl_idx])
            kl = float(diag_kl(m_old, ls_old, m_new, ls_new).mean())
        kl_sum += kl
        if kl > 2.0 * target_kl:
            for q, b in zip(params, backup):
                q.data.copy_(b)
            lr_mult = max(lr_mult / 2.0, 1.0 / 32.0)
            reverted += 1
            stop = True
        else:
            if kl < 0.5 * target_kl:
                lr_mult = min(4.0, lr_mult * 1.15)
            if kl > target_kl:
                stop = True
        for g_ in popt.param_groups:
            g_['lr'] = base_lr * lr_mult

    with torch.no_grad():
        mz_k, _ = teacher.rec_dist_params(feat_d[kl_idx])
        z_std = float(mz_k.std())
        z_maxabs = float(mz_k.abs().max())

    denom = max(1, opt_mb)
    return dict(
        actor_steps=actor_steps,
        kl=kl_sum / max(1, actor_steps),
        pl=pl_sum / denom,
        clipfrac=clip_sum / denom,
        reverted=reverted,
        lr_mult=lr_mult,
        z_std=z_std,
        z_maxabs=z_maxabs,
        dec_frac=dec_frac,
    )


def _train_main(a):
    from scripts.review_sampler import CONDITIONS, training_case

    started = time.monotonic()
    mix_ppo = parse_mix_v3(a.mix_v3)
    a.out.mkdir(parents=True, exist_ok=True)
    if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED') == '1':
        os.environ['HUMAN_FLY_GPU_PACING_READY'] = '1'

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

    import mujoco
    from human_fly.batched_collector import Frontier, PolicyOutput, collect
    from human_fly.common_evaluation import schedule as make_schedule
    from human_fly.common_students import TEMPORAL_MEM_DIM, causal_delta_step
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.free_mocap import BODY, PREPARED
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.mocap_learning import rate_command
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_resident_reset import ResidentResetBank
    from scripts.gpu_dapg import load_graph_student
    from scripts.ppo_finetune import pre_tanh

    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    arith = 'dense' if cuda else 'sparse'

    best_j = load_graph_student(a.best_j, arithmetic=arith).to(dev).eval()
    for q in best_j.parameters():
        q.requires_grad_(False)
    if getattr(best_j, 'temporal_mode', None) != 'causal_delta_v1':
        raise ValueError('OmniUnfrozenTeacher Stage 0 expects causal_delta_v1 best_j')
    mean_buf = best_j.mean.detach().clone()
    scale_buf = best_j.scale.detach().clone()
    gi = best_j.group_index.to(dev)

    heartbeat = guard = None
    if cuda:
        from human_fly.vram_heartbeat import Heartbeat
        from scripts.benchmark_mjwarp import AllocationBudget
        heartbeat = Heartbeat(torch)
        wdev = wp.get_device(a.device)
        if a.cloud_unthrottled:
            guard = AllocationBudget(wdev.get_allocator(), int(max(a.warp_limit, 12e9)))
            wp.set_device_allocator(wdev, guard)
        else:
            limit = int(os.environ.get('HUMAN_FLY_TORCH_LIMIT_BYTES', '2200000000'))
            torch.cuda.set_per_process_memory_fraction(
                min(limit, 2_200_000_000) / torch.cuda.get_device_properties(0).total_memory, 0
            )
            guard = AllocationBudget(wdev.get_allocator(), int(a.warp_limit))
            wp.set_device_allocator(wdev, guard)
            wp.set_mempool_release_threshold(wdev, 0)

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(int(rng.integers(2**62)))

    template_arrays, first = None, None
    pose_states = []
    model = mujoco.MjModel.from_binary_path(str(BODY))
    key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
    arm_q_obs, arm_v_obs = get_arm_obs_indices(model)
    arm_obs_idx_t = torch.tensor(arm_q_obs + arm_v_obs, device=dev, dtype=torch.long)
    hand_obs_idx_t = torch.arange(183, 189, device=dev, dtype=torch.long)
    cmd_vec = rate_command('walk_forward', (1.0, 0.0), 1.0)
    helper = BalanceFeatures(model)
    wm, _ = put_pinned_model(model, mjw, wp)
    if a.templates_npz is None:
        raise ValueError('--templates-npz is required')
    zt = np.load(a.templates_npz)
    n_avail = len(zt['qpos'])
    for k_i in range(a.templates):
        row_i = k_i % n_avail
        d = mujoco.MjData(model)
        d.qpos[:] = zt['qpos'][row_i]
        d.qvel[:] = zt['qvel'][row_i]
        d.act[:] = zt['act'][row_i] if zt['act'].ndim == 2 else zt['act']
        d.xfrc_applied[:] = 0
        if len(pose_states) < 16:
            pose_states.append(dict(qpos=zt['qpos'][row_i].copy(), qvel=zt['qvel'][row_i].copy()))
        mujoco.mj_fwdPosition(model, d)
        mujoco.mj_fwdVelocity(model, d)
        one = mjw.put_data(model, d, nworld=1, nconmax=128, njmax=512)
        wp.synchronize()
        arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
        template_arrays = {nm: [v] for nm, v in arrays.items()} if template_arrays is None else {
            nm: template_arrays[nm] + [arrays[nm]] for nm in arrays
        }
        first = first or d

    b31_clean_cpu = build_clean_synergy_basis(model, gi, states_list=pose_states)
    templates = {nm: torch.cat(v) for nm, v in template_arrays.items()}
    n = a.worlds
    wd = mjw.put_data(model, first, nworld=n, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=2_000_000_000)
    bank.reset(torch.arange(n, device=dev), torch.arange(n, device=dev) % a.templates)

    body_id = {model.body(i).name: i for i in range(model.nbody)}
    world_kind = ['mixed'] * n
    staggered = [False] * n
    world_focus_mixed = [False] * n
    world_npulses = [1] * n
    next_horizons = np.full(n, a.horizon, dtype=np.int64)
    recent_imp_sched = torch.zeros((n, a.horizon + 75, 3), dtype=torch.float32, device=dev)
    arrest_mask_sched = torch.zeros((n, a.horizon + 75), dtype=torch.float32, device=dev)
    body_oh_sched = torch.zeros((n, a.horizon + 75, 4), dtype=torch.float32, device=dev)
    cur_mixed_scale = [float(a.mixed_scale_start)]
    sched_mode = ['basis']  # 'basis' -> 'dagger' -> 'calm_gate' -> 'ppo'

    def make_world_schedule(i: int, init_stagger: int | None = None):
        world_focus_mixed[i] = False
        world_npulses[i] = 1
        mode = sched_mode[0]
        if mode in ('basis', 'calm_gate'):
            cond = 'calm' if (mode == 'calm_gate' or rng.random() < 0.70) else 'wind'
            tc = training_case(rng, cond)
            force, bodies = make_schedule(tc)
            off = 0
            hz = a.horizon
            staggered[i] = False
        elif mode == 'dagger':
            cond = str(rng.choice(('calm', 'wind', 'back', 'lateral'), p=(0.40, 0.25, 0.175, 0.175)))
            tc = training_case(rng, cond)
            force, bodies = make_schedule(tc)
            off = 0
            hz = a.horizon
            staggered[i] = False
        else:
            sc = float(cur_mixed_scale[0])
            cond = str(rng.choice(V3_CONDITIONS, p=mix_ppo))
            if cond == 'heavy':
                ep_sc = float(rng.uniform(0.55, 1.05))
                force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
                bodies = ['thoracic1'] * len(force)
                rh = rng.random()
                t_p = int(rng.integers(8, 18))
                if rh < 0.40:
                    n_p = 1 if sc < 0.72 else int(rng.choice((1, 2)))
                    hz = 320 if n_p == 1 else 450
                    for _ in range(n_p):
                        ang = float(rng.uniform(-np.pi, np.pi))
                        dur = int(rng.integers(4, 9))
                        strength = float(rng.uniform(180.0, 360.0)) * ep_sc
                        if t_p + dur <= a.horizon:
                            force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                            bodies[t_p:t_p + dur] = ['head_neck'] * dur
                        t_p += dur + int(rng.integers(90, 150))
                elif rh < 0.75:
                    n_p = 1 if sc < 0.72 else int(rng.choice((1, 2)))
                    hz = 340 if n_p == 1 else 450
                    for _ in range(n_p):
                        ang = float(rng.uniform(-np.pi, np.pi))
                        body = str(rng.choice(('humerus_l', 'humerus_r')))
                        dur = int(rng.integers(15, 41))
                        strength = float(rng.uniform(100.0, 180.0)) * ep_sc
                        if t_p + dur <= a.horizon:
                            force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                            bodies[t_p:t_p + dur] = [body] * dur
                        t_p += dur + int(rng.integers(90, 160))
                else:
                    hz = 450
                    ang = float(rng.uniform(np.pi - 0.55, np.pi + 0.55))
                    dur = int(rng.integers(25, 55))
                    strength = float(rng.uniform(100.0, 180.0)) * ep_sc
                    if t_p + dur <= a.horizon:
                        force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                        bodies[t_p:t_p + dur] = ['thoracic1'] * dur
                off = 0
                hz = min(a.horizon, hz)
                staggered[i] = True
            elif cond == 'mixed' and rng.random() < 0.90:
                lo_m = max(0.30, sc - a.scale_spread)
                hi_m = min(1.15, sc + a.scale_spread)
                ep_sc = float(rng.uniform(lo_m, max(lo_m, hi_m)))
                force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
                bodies = ['thoracic1'] * len(force)
                rm_np = rng.random()
                if sc < 0.65:
                    n_p = 1 if rm_np < 0.50 else (2 if rm_np < 0.85 else 3)
                elif sc < 0.85:
                    n_p = 1 if rm_np < 0.25 else (2 if rm_np < 0.60 else (3 if rm_np < 0.85 else 5))
                else:
                    n_p = 1 if rm_np < 0.15 else (2 if rm_np < 0.40 else (3 if rm_np < 0.70 else 5))
                hz = 450 if n_p == 1 else (750 if n_p <= 3 else 1200)
                t_p = int(rng.integers(8, 22))
                for _ in range(n_p):
                    ang = float(rng.uniform(-np.pi, np.pi))
                    body = str(rng.choice(('humerus_r', 'humerus_l', 'thoracic1')))
                    dur = int(rng.integers(5, 41))
                    strength = float(rng.uniform(30.0, 180.0)) * ep_sc
                    if t_p + dur <= a.horizon:
                        force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                        bodies[t_p:t_p + dur] = [body] * dur
                    t_p += dur + int(rng.integers(100, 190))
                off = 0
                hz = min(a.horizon, hz)
                staggered[i] = True
                world_focus_mixed[i] = True
                world_npulses[i] = n_p
            else:
                assert cond in CONDITIONS
                tc = training_case(rng, cond)
                force, bodies = make_schedule(tc)
                if cond == 'mixed':
                    lo_f = max(0.30, sc - a.scale_spread)
                    hi_f = min(1.15, sc + a.scale_spread)
                    ep_sc = float(rng.uniform(lo_f, max(lo_f, hi_f)))
                    force = force * ep_sc
                    p0 = int(tc['pulses'][0]['start_tick']) if tc['pulses'] else 100
                    lead = int(rng.integers(10, 22))
                    off = max(0, p0 - lead)
                    hz = min(a.horizon - off, 1200)
                    staggered[i] = True
                    world_focus_mixed[i] = True
                    world_npulses[i] = len(tc['pulses'])
                else:
                    off = 0
                    if cond == 'calm':
                        hz = min(a.horizon, 200)
                    else:
                        hz = min(a.horizon, 450)
                    staggered[i] = False

        if off > 0:
            force = np.concatenate((force[off:], np.zeros((off, 3))))
            bodies = list(bodies[off:]) + ['thoracic1'] * off
        world_kind[i] = cond
        next_horizons[i] = hz
        rimp, conv, boh = _schedule_aux_v3(force, bodies, dt=0.02)
        recent_imp_sched[i] = torch.from_numpy(rimp).to(dev)
        arrest_mask_sched[i] = torch.from_numpy(conv).to(dev)
        body_oh_sched[i] = torch.from_numpy(boh).to(dev)
        return force, [body_id[b] for b in bodies]

    backend_holder = [None]

    def schedules(indices, offsets=None):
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
        return torch.randint(0, a.templates, indices.shape, device=dev)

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

    def make_priv_obs(raw):
        t_clamp = backend.ticks.clamp_max(backend.force.shape[1] - 1)
        frc = backend.force[backend.rows, t_clamp]
        imp = recent_imp_sched[backend.rows, t_clamp]
        boh = body_oh_sched[backend.rows, t_clamp]
        return torch.cat((raw, frc, imp, boh), dim=1)

    all_idx = torch.arange(n, device=dev, dtype=torch.int64)
    qpos_live = wp.to_torch(wd.qpos)
    qvel_live = wp.to_torch(wd.qvel)
    xpos_live = wp.to_torch(wd.xpos)
    hand_r_id, hand_l_id = body_id['proximal_row_r'], body_id['proximal_row_l']
    pelv_id = body_id['pelvis']

    # ------------------------------------------------------------------
    # Stage 0a: Build M_63 in s-space + construct OmniUnfrozenTeacher
    # ------------------------------------------------------------------
    if a.resume_ckpt is not None:
        ck = torch.load(a.resume_ckpt, map_location='cpu', weights_only=False)
        sd = ck['teacher_state_dict']
        teacher = OmniUnfrozenTeacher(
            mean_buf, scale_buf, sd['s_mean'], sd['v_walk32'], sd['basis_m63'],
            sd['walk_u_mean'], sd['walk_basis_q'],
        ).to(dev)
        teacher.load_state_dict(sd)
        teacher.freeze_walk()
        critic = OmniUnfrozenCritic().to(dev)
        if 'critic_state_dict' in ck:
            critic.load_state_dict(ck['critic_state_dict'])
    else:
        backend.needs_reset.fill_(True)
        raw = backend.reset(all_idx)
        mem_j = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)
        s_samples = []
        for _ in range(100):
            with torch.no_grad():
                d_feat, next_mem = causal_delta_step(best_j.normalize(raw), mem_j)
                u_base = pre_tanh(best_j, raw, temporal=d_feat)
                s_samples.append(u_to_s(u_base).cpu())
            obs_next, _, term, trunc = backend.step(torch.tanh(u_base)[:, gi])
            done_idx = torch.nonzero(term | trunc).flatten()
            if len(done_idx):
                next_mem[done_idx] = 0.0
                backend.reset(done_idx)
                raw = backend.observation
            else:
                raw = obs_next
            mem_j = next_mem
        s_cat = torch.cat(s_samples, dim=0)
        s_mean_cpu, v_walk32_cpu, basis_m63_cpu = build_omni63_basis(s_cat, b31_clean_cpu)
        del s_samples, s_cat
        teacher = OmniUnfrozenTeacher(
            mean_buf, scale_buf, s_mean_cpu.to(dev), v_walk32_cpu.to(dev), basis_m63_cpu.to(dev),
            torch.zeros(138, device=dev), torch.zeros(138, JOINT_DIM, device=dev),
        ).to(dev)
        teacher.load_frozen_walk_ckpt(a.walk_ckpt)
        critic = OmniUnfrozenCritic().to(dev)

    # ------------------------------------------------------------------
    # Stage 0b: Arm-Decoupled, Yaw-Invariant DAgger + 3 Automated Gates
    # ------------------------------------------------------------------
    sched_mode[0] = 'dagger'
    dag_opt = torch.optim.AdamW(
        list(teacher.rec_trunk.parameters()) + list(teacher.rec_z_head.parameters()),
        lr=1e-3, weight_decay=1e-4,
    )
    buf_feat409, buf_zcur, buf_ztarg = [], [], []

    def _apply_arm_feat_jitter(f409: torch.Tensor, mask_rows: torch.Tensor) -> torch.Tensor:
        out = f409.clone()
        m_f = mask_rows.unsqueeze(-1)
        rnd_q = torch.randn((len(f409), len(arm_obs_idx_t)), device=dev) * 1.5
        rnd_h = torch.randn((len(f409), 6), device=dev) * 1.5
        rnd_d = torch.randn((len(f409), len(arm_obs_idx_t)), device=dev) * 0.8
        out[:, arm_obs_idx_t] = torch.where(m_f, rnd_q, out[:, arm_obs_idx_t])
        out[:, hand_obs_idx_t] = torch.where(m_f, rnd_h, out[:, hand_obs_idx_t])
        out[:, SKEL_DIM + 67 + arm_obs_idx_t] = torch.where(m_f, rnd_d, out[:, SKEL_DIM + 67 + arm_obs_idx_t])
        return out

    def run_dagger_round(beta: float, ticks: int, opt_steps: int, r_idx: int):
        backend.needs_reset.fill_(True)
        raw = backend.reset(all_idx)
        mj = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)
        ema_c = torch.zeros((n, SKEL_DIM), device=dev, dtype=torch.float32)
        ema_v = torch.zeros((n,), device=dev, dtype=torch.float32)
        z_cur = torch.zeros((n, OMNI_DIM), device=dev, dtype=torch.float32)
        world_arm_jit = (torch.rand(n, device=dev) < 0.50) if r_idx > 0 else torch.zeros(n, dtype=torch.bool, device=dev)

        teacher.eval()
        for t_i in range(ticks):
            obs_2314 = make_priv_obs(raw)
            with torch.no_grad():
                df, nxt_mj = causal_delta_step(best_j.normalize(raw), mj)
                ub = pre_tanh(best_j, raw, temporal=df)
                s_targ = u_to_s(ub)
                z_targ = teacher.project_z_walk(s_targ)

                o_can, c_y, s_y = canonicalize_yaw_obs(obs_2314)
                f409_c, nxt_emac, nxt_emav = compute_skeletal_ema_step(o_can, mean_buf, scale_buf, ema_c, ema_v)

                f409_in = _apply_arm_feat_jitter(f409_c, world_arm_jit) if r_idx > 0 else f409_c
                feat_474 = teacher.build_rec_feat(f409_in, z_cur, c_y, s_y, cue_mask=0.0)
                mz, _ = teacher.rec_dist_params(feat_474)
                z_cur_next = torch.where(
                    torch.full((n, 1), t_i == 0, device=dev, dtype=torch.bool),
                    mz,
                    0.55 * z_cur + 0.45 * mz,
                )
                s_stu = teacher.project_s(z_cur_next)
                s_exec = beta * s_targ + (1.0 - beta) * s_stu
                act_exec = s_to_act(s_exec)[:, gi]

            buf_feat409.append(f409_c.half().cpu())
            buf_zcur.append(z_cur.half().cpu())
            buf_ztarg.append(z_targ.half().cpu())

            obs_next, _, term, trunc = backend.step(act_exec)
            done_idx = torch.nonzero(term | trunc).flatten()
            if len(done_idx):
                nxt_mj[done_idx] = 0.0
                nxt_emac[done_idx] = 0.0
                nxt_emav[done_idx] = 0.0
                z_cur_next[done_idx] = 0.0
                backend.reset(done_idx)
                raw = backend.observation
            else:
                raw = obs_next
            mj, ema_c, ema_v, z_cur = nxt_mj, nxt_emac, nxt_emav, z_cur_next
            if heartbeat is not None:
                heartbeat.beat()

        max_chunks = max(1, 350_000 // n)
        if len(buf_feat409) > max_chunks:
            del buf_feat409[:len(buf_feat409) - max_chunks]
            del buf_zcur[:len(buf_zcur) - max_chunks]
            del buf_ztarg[:len(buf_ztarg) - max_chunks]

        all_f = torch.cat(buf_feat409, dim=0).to(dev)
        all_zc = torch.cat(buf_zcur, dim=0).to(dev)
        all_zt = torch.cat(buf_ztarg, dim=0).to(dev)
        teacher.train()
        last_l = 0.0
        for _ in range(opt_steps):
            b_idx = torch.randint(0, len(all_f), (min(1024, len(all_f)),), device=dev)
            fb = all_f[b_idx].float()
            zcb = all_zc[b_idx].float()
            ztb = all_zt[b_idx].float()

            drop_m = torch.rand(len(fb), device=dev) < 0.50
            fb_aug = _apply_arm_feat_jitter(fb, drop_m)
            zcb_aug = zcb + 0.35 * torch.randn_like(zcb)
            f474 = torch.cat((fb_aug, (zcb_aug / 4.0).clamp(-4.0, 4.0), torch.zeros((len(fb), 2), device=dev)), dim=-1)

            mz, _ = teacher.rec_dist_params(f474)
            s_pred = teacher.project_s(mz)
            s_targ = teacher.project_s(ztb)
            loss = 0.5 * (mz - ztb).square().mean() + 8.0 * (s_pred - s_targ).square().mean()
            dag_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(teacher.rec_trunk.parameters()) + list(teacher.rec_z_head.parameters()), 1.0)
            dag_opt.step()
            last_l = float(loss.detach())
            if heartbeat is not None:
                heartbeat.beat()
        del all_f, all_zc, all_zt
        print(json.dumps(dict(
            stage='dagger', round=r_idx, beta=beta, buf_rows=sum(len(x) for x in buf_feat409),
            loss=round(last_l, 5), wall=round(time.monotonic() - started, 1),
        )), flush=True)

    def _run_stage0_gate(
        *,
        horizon_ticks: int,
        n_check: int,
        arm_noise_std: float = 0.0,
        rotate_angles_deg: tuple[float, ...] | None = None,
    ) -> tuple[int, float]:
        prev_mode = sched_mode[0]
        sched_mode[0] = 'calm_gate'
        backend.needs_reset.fill_(True)
        raw_c = backend.reset(all_idx)
        if rotate_angles_deg is not None:
            for w_i in range(n_check):
                ang = math.radians(rotate_angles_deg[w_i % len(rotate_angles_deg)])
                cw, sw = math.cos(0.5 * ang), math.sin(0.5 * ang)
                ow, ox, oy, oz = qpos_live[w_i, 3:7].tolist()
                qpos_live[w_i, 3] = cw * ow - sw * oz
                qpos_live[w_i, 4] = cw * ox - sw * oy
                qpos_live[w_i, 5] = cw * oy + sw * ox
                qpos_live[w_i, 6] = cw * oz + sw * ow
                ca, sa = math.cos(ang), math.sin(ang)
                vx, vy = float(qvel_live[w_i, 0]), float(qvel_live[w_i, 1])
                qvel_live[w_i, 0] = ca * vx - sa * vy
                qvel_live[w_i, 1] = sa * vx + ca * vy
            mjw.fwd_position(wm, wd)
            mjw.fwd_velocity(wm, wd)
            mjw.subtree_vel(wm, wd)
            wp.synchronize()
            raw_c, backend.mechanics = backend._extract_obs_and_mechanics()
            backend.observation = raw_c

        ema_c = torch.zeros((n, SKEL_DIM), device=dev, dtype=torch.float32)
        ema_v = torch.zeros((n,), device=dev, dtype=torch.float32)
        z_cur = torch.zeros((n, OMNI_DIM), device=dev, dtype=torch.float32)
        z_arm_held = torch.zeros((n, 10), device=dev, dtype=torch.float32)
        fell = torch.zeros((n,), dtype=torch.bool, device=dev)
        max_span = torch.zeros((n_check,), device=dev, dtype=torch.float32)
        teacher.eval()
        with torch.no_grad():
            for tk in range(horizon_ticks):
                obs_2314 = make_priv_obs(raw_c)
                o_can, c_y, s_y = canonicalize_yaw_obs(obs_2314)
                f409_c, nxt_emac, nxt_emav = compute_skeletal_ema_step(o_can, mean_buf, scale_buf, ema_c, ema_v)
                f474 = teacher.build_rec_feat(f409_c, z_cur, c_y, s_y, cue_mask=0.0)
                mz, _ = teacher.rec_dist_params(f474)
                z_cmd = mz.clone()
                if arm_noise_std > 0.0:
                    if tk % a.hold_ticks == 0:
                        z_arm_held = arm_noise_std * torch.randn((n, 10), device=dev)
                    z_cmd[:, 53:63] = z_cmd[:, 53:63] + z_arm_held
                z_cur_next = mz.clone() if tk == 0 else (1.0 - a.alpha_smooth) * z_cur + a.alpha_smooth * z_cmd
                act_exec = s_to_act(teacher.project_s(z_cur_next))[:, gi]
                obs_next, _, term, trunc = backend.step(act_exec)
                fell |= term
                active_chk = ~fell[:n_check]
                if bool(active_chk.any()):
                    pv = xpos_live[:n_check, pelv_id]
                    hr = xpos_live[:n_check, hand_r_id]
                    hl = xpos_live[:n_check, hand_l_id]
                    hn_s = torch.hypot(obs_next[:n_check, 1], obs_next[:n_check, 3]).clamp_min(1e-6)
                    c_h, s_h = obs_next[:n_check, 1] / hn_s, obs_next[:n_check, 3] / hn_s
                    out_r = -(-s_h * (hr[:, 0] - pv[:, 0]) + c_h * (hr[:, 1] - pv[:, 1]))
                    out_l = (-s_h * (hl[:, 0] - pv[:, 0]) + c_h * (hl[:, 1] - pv[:, 1]))
                    max_span = torch.where(active_chk, torch.maximum(max_span, out_r + out_l), max_span)
                done_idx = torch.nonzero(term | trunc).flatten()
                if len(done_idx):
                    nxt_emac[done_idx] = 0.0
                    nxt_emav[done_idx] = 0.0
                    z_cur_next[done_idx] = 0.0
                    z_arm_held[done_idx] = 0.0
                    backend.reset(done_idx)
                    raw_c = backend.observation
                else:
                    raw_c = obs_next
                ema_c, ema_v, z_cur = nxt_emac, nxt_emav, z_cur_next
                if heartbeat is not None:
                    heartbeat.beat()
        sched_mode[0] = prev_mode
        return int((~fell[:n_check]).sum()), float(max_span.mean())

    if a.resume_ckpt is None:
        for r_i, (beta, steps_opt) in enumerate(((1.0, 600), (0.5, 600), (0.2, 600), (0.0, 600))):
            run_dagger_round(beta, 180, steps_opt, r_i)

        calm_ok, _ = _run_stage0_gate(horizon_ticks=a.horizon, n_check=min(64, n))
        if calm_ok < min(56, n):
            run_dagger_round(0.0, 180, 600, 4)
            calm_ok, _ = _run_stage0_gate(horizon_ticks=a.horizon, n_check=min(64, n))
        arm_ok, arm_span = _run_stage0_gate(horizon_ticks=250, n_check=16, arm_noise_std=0.40)
        yaw_ok, _ = _run_stage0_gate(horizon_ticks=250, n_check=16, rotate_angles_deg=(90.0, -90.0, 150.0, -150.0))

        gate_rep = dict(
            stage='stage0_gates',
            calm_30s=calm_ok, calm_req=min(56, n), calm_of=min(64, n),
            arm_fling_5s=arm_ok, arm_span_m=round(arm_span, 3), arm_req=12, arm_of=16,
            yaw_rot_5s=yaw_ok, yaw_req=12, yaw_of=16,
            wall=round(time.monotonic() - started, 1),
        )
        print(json.dumps(gate_rep), flush=True)
        torch.save(dict(
            teacher_state_dict={k: v.detach().cpu() for k, v in teacher.state_dict().items()},
            critic_state_dict={k: v.detach().cpu() for k, v in critic.state_dict().items()},
            group_index=gi.detach().cpu(),
            hold_ticks=int(a.hold_ticks),
            alpha_smooth=float(a.alpha_smooth),
            iteration=0,
            steps=0,
            mixed_scale=round(float(cur_mixed_scale[0]), 4),
            stage0_gates=gate_rep,
            config={k: str(v) for k, v in vars(a).items()},
        ), a.out / 'teacher-stage0.pt', _use_new_zipfile_serialization=False)

        if calm_ok < min(56, n) or arm_ok < 12 or arm_span < 1.00 or yaw_ok < 12:
            raise RuntimeError(f'Stage 0 gate failed: {gate_rep}')

    del buf_feat409, buf_zcur, buf_ztarg, dag_opt, best_j
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 1: Full-Authority Unfrozen 63-D Whole-Body PPO
    # ------------------------------------------------------------------
    sched_mode[0] = 'ppo'
    finished = []
    extra_fall_pen = float(a.fall_penalty - 10.0)
    floor_z = float(first.geom_xpos[model.geom('floor').id, 2])
    toes_r_id, calcn_r_id = body_id['toes_r'], body_id['calcn_r']
    toes_l_id, calcn_l_id = body_id['toes_l'], body_id['calcn_l']

    prev_speed_err = torch.zeros((n,), device=dev, dtype=torch.float32)
    prev_yaw_err = torch.zeros((n,), device=dev, dtype=torch.float32)
    prev_tilt_err = torch.zeros((n,), device=dev, dtype=torch.float32)
    prev_dist_cap = torch.zeros((n,), device=dev, dtype=torch.float32)
    prev_toes_r = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_toes_l = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_hand_r = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_hand_l = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    in_rec_cur = torch.zeros((n,), device=dev, dtype=torch.bool)
    rollout_span_vals, rollout_footx_vals = [], []

    class Wrapped:
        def _obs(self, raw):
            t_clamp = backend.ticks.clamp_max(backend.force.shape[1] - 1)
            frc = backend.force[backend.rows, t_clamp]
            imp = recent_imp_sched[backend.rows, t_clamp]
            boh = body_oh_sched[backend.rows, t_clamp]
            return torch.cat((raw, frc, imp, boh), dim=1)

        def step(self, act_138):
            nonlocal prev_speed_err, prev_yaw_err, prev_tilt_err, prev_dist_cap
            obs, r, term, trunc = backend.step(act_138[:, gi])
            t_clamp = (backend.ticks - 1).clamp(0, arrest_mask_sched.shape[1] - 1)
            in_arrest = arrest_mask_sched[backend.rows, t_clamp] > 0.5
            is_survival_kind = torch.tensor(
                [k in ('mixed', 'heavy') for k in world_kind], device=dev, dtype=torch.bool
            )
            com_xy = backend.mechanics['com'][:, :2]
            v_com_xy = backend.mechanics['com_velocity'][:, :2]
            p_cap = com_xy + v_com_xy / 3.132
            err_xy = v_com_xy - commands[:, 12:14]
            cur_err = torch.linalg.vector_norm(err_xy, dim=1)
            upright_ok = (backend.mechanics['upright'] > 0.45) & (backend.mechanics['pelvis_height'] > 0.56) & (~term)

            cur_tr, cur_tl = xpos_live[:, toes_r_id], xpos_live[:, toes_l_id]
            cur_cr, cur_cl = xpos_live[:, calcn_r_id], xpos_live[:, calcn_l_id]
            cur_hr, cur_hl = xpos_live[:, hand_r_id], xpos_live[:, hand_l_id]
            sup_r = 0.5 * (cur_tr[:, :2] + cur_cr[:, :2])
            sup_l = 0.5 * (cur_tl[:, :2] + cur_cl[:, :2])
            vr_xy = (cur_tr[:, :2] - prev_toes_r[:, :2]) * 50.0
            vl_xy = (cur_tl[:, :2] - prev_toes_l[:, :2]) * 50.0
            hr_toe = cur_tr[:, 2] - floor_z
            hl_toe = cur_tl[:, 2] - floor_z
            r_stance = torch.minimum(hr_toe, cur_cr[:, 2] - floor_z) < 0.038
            l_stance = torch.minimum(hl_toe, cur_cl[:, 2] - floor_z) < 0.038
            r_spd = torch.linalg.vector_norm(vr_xy, dim=1)
            l_spd = torch.linalg.vector_norm(vl_xy, dim=1)

            d_cap_r = torch.linalg.vector_norm(p_cap - sup_r, dim=1)
            d_cap_l = torch.linalg.vector_norm(p_cap - sup_l, dim=1)
            cur_dist_cap = torch.where(
                r_stance & (~l_stance), d_cap_r,
                torch.where(l_stance & (~r_stance), d_cap_l, torch.minimum(d_cap_r, d_cap_l)),
            )
            hn_now = torch.hypot(obs[:, 1], obs[:, 3]).clamp_min(1e-6)
            c_h, s_h = obs[:, 1] / hn_now, obs[:, 3] / hn_now
            yaw_sin_now = s_h.abs()
            v_fwd_body = c_h * v_com_xy[:, 0] + s_h * v_com_xy[:, 1]
            back_retreat = (v_fwd_body < -0.05) | (cur_dist_cap > 0.24)
            balance_lost = (cur_dist_cap > 0.20) | (backend.mechanics['upright'] < 0.92) | back_retreat | (yaw_sin_now > 0.32)

            if a.alive_bonus > 0.0:
                r = torch.where(upright_ok, r + a.alive_bonus, r)

            vel_pen = (0.8 - backend.reward_terms['velocity']).clamp_min(0.0)
            ang_pen = (-backend.reward_terms['excess_net_angular_momentum']).clamp_min(0.0)
            cancel_surv = is_survival_kind & in_rec_cur & upright_ok
            r = torch.where(cancel_surv, r + vel_pen + ang_pen, r)

            non_surv_rec = (~is_survival_kind) & (in_arrest | balance_lost) & upright_ok
            if bool(non_surv_rec.any()):
                brake = a.brake_bonus * (prev_speed_err - cur_err).clamp(-0.6, 0.6) * ((prev_speed_err > 0.45) & (~balance_lost)).float()
                r = torch.where(non_surv_rec, r + vel_pen + ang_pen + brake, r)

            foot_adj = torch.zeros_like(r)
            need_step = (cur_err > 0.28) | (cur_dist_cap > 0.16)
            scuff_r = (l_stance & (r_spd > 0.70)).float() * ((0.030 - hr_toe) / 0.030).clamp(0.0, 1.0)
            scuff_l = (r_stance & (l_spd > 0.70)).float() * ((0.030 - hl_toe) / 0.030).clamp(0.0, 1.0)
            foot_adj = foot_adj - a.toe_scuff_pen * (scuff_r + scuff_l) * need_step.float()

            u_to_cap_l = (p_cap - cur_tl[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tl[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
            u_to_cap_r = (p_cap - cur_tr[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tr[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
            clr_l_cap = ((hl_toe - 0.038) / 0.045).clamp(0.0, 1.0)
            clr_r_cap = ((hr_toe - 0.038) / 0.045).clamp(0.0, 1.0)
            cap_sw_l = (r_stance & (~l_stance) & (d_cap_r > 0.16)).float() * clr_l_cap * (vl_xy * u_to_cap_l).sum(dim=1).clamp(0.0, 2.8)
            cap_sw_r = (l_stance & (~r_stance) & (d_cap_l > 0.16)).float() * clr_r_cap * (vr_xy * u_to_cap_r).sum(dim=1).clamp(0.0, 2.8)
            cap_land = ((prev_dist_cap > 0.18) & (r_stance | l_stance)).float() * (prev_dist_cap - cur_dist_cap).clamp(-0.12, 0.35) * 2.2
            foot_adj = foot_adj + a.cap_step_bonus * (0.55 * torch.maximum(cap_sw_l, cap_sw_r) + cap_land)

            vl_fwd = c_h * (vl_xy[:, 0] - v_com_xy[:, 0]) + s_h * (vl_xy[:, 1] - v_com_xy[:, 1])
            vr_fwd = c_h * (vr_xy[:, 0] - v_com_xy[:, 0]) + s_h * (vr_xy[:, 1] - v_com_xy[:, 1])
            bk_sw_l = (r_stance & (~l_stance)).float() * ((hl_toe - 0.030) / 0.045).clamp(0.0, 1.0) * (-vl_fwd).clamp(0.0, 2.6)
            bk_sw_r = (l_stance & (~r_stance)).float() * ((hr_toe - 0.030) / 0.045).clamp(0.0, 1.0) * (-vr_fwd).clamp(0.0, 2.6)
            cur_pelv = xpos_live[:, pelv_id]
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
            bk_plant = (r_stance | l_stance).float() * (-fx_min - 0.06).clamp(0.0, 0.45) * 1.8
            foot_adj = foot_adj + a.back_step_bonus * (v_fwd_body < -0.05).float() * (0.55 * torch.maximum(bk_sw_l, bk_sw_r) + bk_plant)

            span_ft = cur_cr[:, :2] - cur_cl[:, :2]
            u_out_r = span_ft / torch.linalg.vector_norm(span_ft, dim=1, keepdim=True).clamp_min(1e-3)
            u_out_l = -u_out_r
            ipsi_r = r_stance & (~l_stance) & (((p_cap - cur_cr[:, :2]) * u_out_r).sum(dim=1) > 0.05)
            ipsi_l = l_stance & (~r_stance) & (((p_cap - cur_cl[:, :2]) * u_out_l).sum(dim=1) > 0.05)
            cross_l = ((vl_xy - v_com_xy) * u_out_r).sum(dim=1).clamp(0.0, 2.5) * (ipsi_r & (hl_toe > 0.040)).float()
            cross_r = ((vr_xy - v_com_xy) * u_out_l).sum(dim=1).clamp(0.0, 2.5) * (ipsi_l & (hr_toe > 0.040)).float()
            hop = ((~r_stance) & (~l_stance) & ((cur_err > 0.55) | (cur_dist_cap > 0.24)) & (backend.mechanics['pelvis_height'] > 0.72)).float() * 0.45
            foot_adj = foot_adj + a.crossover_bonus * (cross_l + cross_r + hop)

            cur_yaw_err = yaw_sin_now + 0.22 * obs[:, 91].abs()
            yaw_prog = (prev_yaw_err - cur_yaw_err).clamp(-0.25, 0.25) * 4.0 * (prev_yaw_err > 0.18).float()
            yaw_pen = -0.15 * (yaw_sin_now - 0.32).clamp_min(0.0) * (~in_arrest).float()
            foot_adj = foot_adj + (~is_survival_kind).float() * (a.yaw_bonus * yaw_prog + yaw_pen)
            prev_yaw_err = cur_yaw_err.detach()

            cur_tilt_err = (1.0 - backend.mechanics['upright']) + 0.16 * torch.hypot(obs[:, 89], obs[:, 90])
            tilt_prog = (prev_tilt_err - cur_tilt_err).clamp(-0.20, 0.28) * 4.5 * (prev_tilt_err > 0.06).float()
            foot_adj = foot_adj + a.tilt_arrest_bonus * tilt_prog
            prev_tilt_err = cur_tilt_err.detach()

            dhr, dhl = cur_hr - cur_pelv, cur_hl - cur_pelv
            out_hr = -(-s_h * dhr[:, 0] + c_h * dhr[:, 1])
            out_hl = (-s_h * dhl[:, 0] + c_h * dhl[:, 1])
            arm_spread = (out_hr - 0.25).clamp(0.0, 0.50) + (out_hl - 0.25).clamp(0.0, 0.50)
            arm_lift = 0.55 * ((dhr[:, 2] + 0.03).clamp(0.0, 0.40) + (dhl[:, 2] + 0.03).clamp(0.0, 0.40))
            vhr_rel = (cur_hr[:, :2] - prev_hand_r[:, :2]) * 50.0 - v_com_xy
            vhl_rel = (cur_hl[:, :2] - prev_hand_l[:, :2]) * 50.0 - v_com_xy
            fwd_throw = (v_fwd_body < -0.05).float() * (0.5 * (c_h * (vhr_rel[:, 0] + vhl_rel[:, 0]) + s_h * (vhr_rel[:, 1] + vhl_rel[:, 1]))).clamp(0.0, 2.2) * 0.35
            foot_adj = foot_adj + a.arm_react_bonus * (in_rec_cur | balance_lost).float() * (arm_spread + arm_lift + fwd_throw)

            r = torch.where(upright_ok, r + foot_adj, r)

            act_m = (in_arrest | balance_lost | in_rec_cur) & upright_ok
            if bool(act_m.any()):
                rollout_span_vals.append(float((out_hr[act_m] + out_hl[act_m]).mean()))
                rollout_footx_vals.append(float(fx_min[act_m].mean()))

            prev_toes_r.copy_(cur_tr)
            prev_toes_l.copy_(cur_tl)
            prev_hand_r.copy_(cur_hr)
            prev_hand_l.copy_(cur_hl)
            prev_speed_err = cur_err.detach().clone()
            prev_dist_cap = cur_dist_cap.detach()
            if extra_fall_pen != 0.0:
                r = torch.where(term, r - extra_fall_pen, r)
            done = torch.nonzero(term | trunc).flatten().tolist()
            if done:
                for i in done:
                    finished.append((world_kind[i], bool(term[i]), staggered[i], world_focus_mixed[i], world_npulses[i]))
            return self._obs(obs), r, term, trunc

        def reset(self, indices):
            backend.reset(indices)
            prev_speed_err[indices] = torch.linalg.vector_norm(
                backend.mechanics['com_velocity'][indices, :2] - commands[indices, 12:14], dim=1
            )
            prev_toes_r[indices] = xpos_live[indices, toes_r_id]
            prev_toes_l[indices] = xpos_live[indices, toes_l_id]
            prev_hand_r[indices] = xpos_live[indices, hand_r_id]
            prev_hand_l[indices] = xpos_live[indices, hand_l_id]
            robs = backend.observation[indices]
            rhn = torch.hypot(robs[:, 1], robs[:, 3]).clamp_min(1e-6)
            prev_yaw_err[indices] = (robs[:, 3] / rhn).abs() + 0.22 * robs[:, 91].abs()
            prev_tilt_err[indices] = (1.0 - backend.mechanics['upright'][indices]) + 0.16 * torch.hypot(robs[:, 89], robs[:, 90])
            rp_cap = backend.mechanics['com'][indices, :2] + backend.mechanics['com_velocity'][indices, :2] / 3.132
            rsup_r = 0.5 * (xpos_live[indices, toes_r_id, :2] + xpos_live[indices, calcn_r_id, :2])
            rsup_l = 0.5 * (xpos_live[indices, toes_l_id, :2] + xpos_live[indices, calcn_l_id, :2])
            prev_dist_cap[indices] = torch.minimum(
                torch.linalg.vector_norm(rp_cap - rsup_r, dim=1),
                torch.linalg.vector_norm(rp_cap - rsup_l, dim=1),
            )
            return self._obs(backend.observation)[indices]

    env = Wrapped()
    backend.needs_reset.fill_(True)
    init_obs_ppo = env.reset(all_idx)
    finished.clear()
    rollout_span_vals.clear()
    rollout_footx_vals.clear()

    teacher.freeze_walk()
    popt = torch.optim.Adam(teacher.rec_parameters(), lr=a.lr)
    copt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    (a.out / 'config.json').write_text(json.dumps(
        dict({k: str(v) for k, v in vars(a).items()}, versions=versions), indent=2,
    ))

    # Memory layout: [ema_w(171), ema_c(171), ema_v(1), in_rec(1), rec_ticks(1), calm_streak(1), hold_rem(1), held_z(63), z_cur(63)]
    OFF_EW = 0
    OFF_EC = SKEL_DIM
    OFF_EV = 2 * SKEL_DIM
    OFF_IR = OFF_EV + 1
    OFF_RT = OFF_IR + 1
    OFF_CS = OFF_RT + 1
    OFF_HR = OFF_CS + 1
    OFF_HZ = OFF_HR + 1
    OFF_ZC = OFF_HZ + OMNI_DIM
    MEM_WIDTH = OFF_ZC + OMNI_DIM  # 473

    rollout_f474, rollout_zcmd, rollout_is_dec, rollout_is_rec = [], [], [], []
    last_nxt_mem = [torch.zeros((n, MEM_WIDTH), device=dev, dtype=torch.float32)]

    def _compute_step_features(obs, memory):
        ema_w = memory[:, OFF_EW:OFF_EC]
        ema_c = memory[:, OFF_EC:OFF_EV]
        ema_v = memory[:, OFF_EV]
        in_rec_p = memory[:, OFF_IR] > 0.5
        rec_ticks_p = memory[:, OFF_RT]
        calm_streak_p = memory[:, OFF_CS]
        hold_rem_p = memory[:, OFF_HR]
        held_z_p = memory[:, OFF_HZ:OFF_ZC]
        z_cur_p = memory[:, OFF_ZC:MEM_WIDTH]

        f409_w, nxt_emaw, _ = compute_skeletal_ema_step(obs, mean_buf, scale_buf, ema_w, ema_v)
        o_can, c_y, s_y = canonicalize_yaw_obs(obs)
        f409_c, nxt_emac, nxt_emav = compute_skeletal_ema_step(o_can, mean_buf, scale_buf, ema_c, ema_v)
        instab_trig = is_recovery_state_v3(obs)
        nxt_in_rec, entered, nxt_rt, nxt_cs = update_recovery_hysteresis(
            instab_trig, c_y, s_y, in_rec_p, rec_ticks_p, calm_streak_p,
        )
        f474 = teacher.build_rec_feat(f409_c, z_cur_p, c_y, s_y, cue_mask=1.0)
        return (
            f409_w, f474, nxt_emaw, nxt_emac, nxt_emav,
            nxt_in_rec, entered, nxt_rt, nxt_cs, hold_rem_p, held_z_p, z_cur_p,
        )

    def act(obs, memory=None):
        with torch.no_grad():
            (f409_w, f474, nxt_emaw, nxt_emac, nxt_emav,
             nxt_in_rec, entered, nxt_rt, nxt_cs, hold_rem_p, held_z_p, z_cur_p) = _compute_step_features(obs, memory)
            in_rec_cur.copy_(nxt_in_rec)

            act_walk = torch.tanh(teacher.walk_u_from_feat(f409_w))
            mz_r, ls_r = teacher.rec_dist_params(f474)
            nxt_zcur, nxt_hz, is_dec_rec, lp, nxt_hr, z_cand = step_omni_hold(
                nxt_in_rec, entered, hold_rem_p, held_z_p, z_cur_p, mz_r, ls_r,
                hold_ticks=a.hold_ticks, alpha_smooth=a.alpha_smooth, deterministic=False,
            )
            act_rec = s_to_act(teacher.project_s(nxt_zcur))
            act_138 = torch.where(nxt_in_rec.unsqueeze(-1), act_rec, act_walk)

            v = critic(f474)
            nxt_mem = torch.cat((
                nxt_emaw, nxt_emac, nxt_emav.unsqueeze(-1),
                nxt_in_rec.float().unsqueeze(-1), nxt_rt.unsqueeze(-1), nxt_cs.unsqueeze(-1),
                nxt_hr.unsqueeze(-1), nxt_hz, nxt_zcur,
            ), dim=1)
            last_nxt_mem[0] = nxt_mem
            rollout_f474.append(f474.detach())
            rollout_zcmd.append(z_cand.detach())
            rollout_is_dec.append(is_dec_rec.detach())
            rollout_is_rec.append(nxt_in_rec.detach())
        return PolicyOutput(act_138, lp, v, memory=nxt_mem)

    def value_fn(obs):
        with torch.no_grad():
            carry = last_nxt_mem[0]
            ema_c = carry[:, OFF_EC:OFF_EV]
            ema_v = carry[:, OFF_EV]
            z_cur_p = carry[:, OFF_ZC:MEM_WIDTH]
            o_can, c_y, s_y = canonicalize_yaw_obs(obs)
            f409_c, _, _ = compute_skeletal_ema_step(o_can, mean_buf, scale_buf, ema_c, ema_v)
            f474 = teacher.build_rec_feat(f409_c, z_cur_p, c_y, s_y, cue_mask=1.0)
            return critic(f474)

    frontier = Frontier(
        init_obs_ppo,
        backend.ticks.clone(),
        torch.zeros(n, device=dev, dtype=torch.int64),
        memory=torch.zeros((n, MEM_WIDTH), device=dev, dtype=torch.float32),
    )

    log = (a.out / 'metrics.jsonl').open('a')
    last_save = time.monotonic()
    lr_mult, reverted = 1.0, 0
    it, total = 0, 0
    mf_n, mf_surv = 0, 0
    rate_n, rate_surv = 0, 0
    last_mf_rate = last_heavy_rate = last_wind_rate = None
    last_calm_rate = 1.0
    calm_win_n = calm_win_surv = wind_win_n = wind_win_surv = 0
    best_scale_seen = float(a.mixed_scale_start)
    best_mf_rate = -1.0
    saved_last = [None]

    def save(tag: str):
        saved_last[0] = it
        if heartbeat is not None:
            heartbeat.beat()
        payload = dict(
            teacher_state_dict={k: v.detach().cpu() for k, v in teacher.state_dict().items()},
            critic_state_dict={k: v.detach().cpu() for k, v in critic.state_dict().items()},
            group_index=gi.detach().cpu(),
            hold_ticks=int(a.hold_ticks),
            alpha_smooth=float(a.alpha_smooth),
            iteration=it,
            steps=total,
            mixed_scale=round(float(cur_mixed_scale[0]), 4),
            config={k: str(v) for k, v in vars(a).items()},
        )
        torch.save(payload, a.out / f'teacher-{tag}.pt', _use_new_zipfile_serialization=False)
        if heartbeat is not None:
            heartbeat.beat()

    try:
        while (it < a.iterations and time.monotonic() - started < a.seconds
               and time.time() < a.deadline and not (a.out / 'STOP').exists()):
            t0 = time.monotonic()
            finished.clear()
            rollout_span_vals.clear()
            rollout_footx_vals.clear()
            rollout_f474.clear()
            rollout_zcmd.clear()
            rollout_is_dec.clear()
            rollout_is_rec.clear()
            teacher.eval()
            rollout = collect(
                frontier, steps=a.steps, action_size=138, max_retained_bytes=8_000_000_000,
                policy=act, value_fn=value_fn, backend=env, gamma=a.gamma, lam=a.lam,
            )
            frontier = rollout.frontier
            if cuda:
                torch.cuda.synchronize()
            if heartbeat is not None:
                heartbeat.beat()
            collect_s = time.monotonic() - t0

            d = rollout.data
            old_lp = d['log_prob'].reshape(-1)
            adv, ret = d['advantage'].reshape(-1), d['return'].reshape(-1)
            f474_flat = torch.stack(rollout_f474, dim=0).reshape(-1, OMNI_FEAT_DIM)
            zcmd_flat = torch.stack(rollout_zcmd, dim=0).reshape(-1, OMNI_DIM)
            dec_flat = torch.stack(rollout_is_dec, dim=0).reshape(-1)
            rec_flat = torch.stack(rollout_is_rec, dim=0).reshape(-1)
            rollout_f474.clear()
            rollout_zcmd.clear()
            rollout_is_dec.clear()
            rollout_is_rec.clear()
            m_total = len(old_lp)
            total += m_total

            t1 = time.monotonic()
            teacher.train()
            critic.train()
            c_epochs = 6 if it < a.critic_warmup else a.epochs
            vl_sum, c_cnt = 0.0, 0
            c_mb = max(a.minibatch, 2048)
            for _ in range(c_epochs):
                order = torch.randperm(m_total, device=dev)
                n_chunks = -(-m_total // c_mb)
                for ci, s0 in enumerate(range(0, m_total, c_mb), 1):
                    if (ci - 1) % 4 == 0:
                        pacer.mark_start()
                    idx = order[s0:s0 + c_mb]
                    vloss = 0.5 * ((critic(f474_flat[idx]) - ret[idx]) / 100.0).square().mean()
                    copt.zero_grad()
                    vloss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    copt.step()
                    vl_sum += float(vloss.detach())
                    c_cnt += 1
                    if ci % 4 == 0 or ci == n_chunks:
                        pacer.sync_and_yield(substep=True)
                if heartbeat is not None:
                    heartbeat.beat()

            act_stats = dict(
                actor_steps=0, kl=0.0, pl=0.0, clipfrac=0.0, reverted=0,
                lr_mult=lr_mult, z_std=0.0, z_maxabs=0.0, dec_frac=float(dec_flat.float().mean()),
            )
            if it >= a.critic_warmup:
                act_stats = omni_ppo_update(
                    teacher, popt, f474_flat, zcmd_flat, old_lp, adv, dec_flat,
                    epochs=a.epochs, minibatch=a.minibatch, clip=a.clip,
                    target_kl=a.target_kl, lr_mult=lr_mult, base_lr=a.lr,
                    z_reg=a.z_reg, heartbeat=heartbeat,
                )
                lr_mult = act_stats['lr_mult']
                reverted += act_stats['reverted']

            update_s = time.monotonic() - t1
            it += 1

            by = {c: dict(n=0, fell=0, survived=0) for c in (*V3_CONDITIONS, 'mixed_focus', 'stagger')}
            for kind, fell, stag, fmix, _ in finished:
                key = 'mixed_focus' if fmix else ('stagger' if (stag and kind != 'heavy') else kind)
                g = by[key]
                g['n'] += 1
                g['fell'] += fell
                g['survived'] += not fell

            cur_mf_rate = round(by['mixed_focus']['survived'] / by['mixed_focus']['n'], 4) if by['mixed_focus']['n'] > 0 else None
            cur_heavy_rate = round(by['heavy']['survived'] / by['heavy']['n'], 4) if by['heavy']['n'] > 0 else None
            if cur_mf_rate is not None and last_mf_rate is None:
                last_mf_rate = cur_mf_rate
            if cur_heavy_rate is not None:
                last_heavy_rate = cur_heavy_rate

            calm_win_n += by['calm']['n']
            calm_win_surv += by['calm']['survived']
            if calm_win_n >= 8:
                last_calm_rate = round(calm_win_surv / calm_win_n, 4)
                if calm_win_n >= 32:
                    calm_win_n //= 2
                    calm_win_surv //= 2

            wind_win_n += by['wind']['n']
            wind_win_surv += by['wind']['survived']
            if wind_win_n >= 8:
                last_wind_rate = round(wind_win_surv / wind_win_n, 4)
                if wind_win_n >= 32:
                    wind_win_n //= 2
                    wind_win_surv //= 2

            if it > a.critic_warmup:
                mf_n += by['mixed_focus']['n']
                mf_surv += by['mixed_focus']['survived']
                rate_n += by['mixed_focus']['n']
                rate_surv += by['mixed_focus']['survived']
                if mf_n > 0:
                    last_mf_rate = round(mf_surv / mf_n, 4)
                if mf_n >= 80:
                    mf_rate_val = mf_surv / mf_n
                    if mf_rate_val >= a.curriculum_up:
                        cur_mixed_scale[0] = min(float(a.mixed_scale_end), cur_mixed_scale[0] + float(a.curriculum_step))
                        mf_n = mf_surv = 0
                    elif mf_rate_val < a.curriculum_down:
                        cur_mixed_scale[0] = max(float(a.mixed_scale_start), cur_mixed_scale[0] - 0.05)
                        mf_n = mf_surv = 0
                    elif mf_n >= 160:
                        mf_n //= 2
                        mf_surv //= 2

            with torch.no_grad():
                std_vec = torch.exp(teacher.rec_log_std.clamp(REC_LOG_STD_MIN, REC_LOG_STD_MAX))
                std_walk = round(float(std_vec[0:32].mean()), 4)
                std_leg = round(float(std_vec[32:44].mean()), 4)
                std_tr = round(float(std_vec[44:53].mean()), 4)
                std_arm = round(float(std_vec[53:63].mean()), 4)

            row = dict(
                iteration=it,
                steps=total,
                decisions_per_s=round(m_total / collect_s, 1),
                wall_decisions_per_s=round(m_total / (collect_s + update_s), 1),
                collect_s=round(collect_s, 2),
                update_s=round(update_s, 2),
                reward_per_step=round(float(d['reward'].mean()), 4),
                mean_ret=round(float(ret.mean()), 2),
                episodes={k: v for k, v in by.items() if v['n']},
                actor_steps=act_stats['actor_steps'],
                lr_mult=round(lr_mult, 4),
                reverted=reverted,
                active_frac=round(float(rec_flat.float().mean()), 4),
                dec_frac=round(act_stats['dec_frac'], 4),
                mixed_scale=round(float(cur_mixed_scale[0]), 3),
                mf_10=last_mf_rate,
                heavy_rate=last_heavy_rate,
                calm_rate=last_calm_rate,
                wind_rate=last_wind_rate,
                z_std=round(act_stats['z_std'], 4),
                z_maxabs=round(act_stats['z_maxabs'], 4),
                std_walk=std_walk,
                std_leg=std_leg,
                std_tr=std_tr,
                std_arm=std_arm,
                hand_span_mean=(None if not rollout_span_vals else round(float(np.mean(rollout_span_vals)), 3)),
                back_foot_x_mean=(None if not rollout_footx_vals else round(float(np.mean(rollout_footx_vals)), 3)),
                vl=round(vl_sum / max(1, c_cnt), 5),
                pl=round(act_stats['pl'], 5),
                kl=round(act_stats['kl'], 5),
                clipfrac=round(act_stats['clipfrac'], 5),
                wall=round(time.monotonic() - started),
            )
            if cuda:
                row.update(
                    device_used_gb=round(torch.cuda.mem_get_info()[1] / 1e9 - torch.cuda.mem_get_info()[0] / 1e9, 3),
                    warp_peak_gb=round(guard.peak / 1e9, 3),
                    torch_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
                )
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)

            if it >= a.critic_warmup and float(cur_mixed_scale[0]) > best_scale_seen + 1e-4:
                best_scale_seen = float(cur_mixed_scale[0])
                best_mf_rate = -1.0
                rate_n = rate_surv = 0
                save('best_scale')
            if it >= max(a.critic_warmup + 15, 25) and rate_n >= 48:
                rr = rate_surv / rate_n
                if float(cur_mixed_scale[0]) >= best_scale_seen - 1e-4 and rr > best_mf_rate:
                    best_mf_rate = rr
                    save('best_rate')
                if rate_n >= 96:
                    rate_n //= 2
                    rate_surv //= 2
            if (a.save_every > 0 and it >= a.critic_warmup and it % a.save_every == 0) or (time.monotonic() - last_save > 60 * a.save_minutes):
                save(f'{it:05d}')
                last_save = time.monotonic()
        save('final')
    finally:
        if saved_last[0] != it:
            save(f'{it:05d}')
        if heartbeat is not None:
            heartbeat.close()


def _load_omni_teacher_ckpt(ck_path: Path, dev: torch.device, default_hold: int, default_alpha: float):
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    sd = ck['teacher_state_dict']
    ht = int(ck.get('hold_ticks', default_hold))
    al = float(ck.get('alpha_smooth', default_alpha))
    gi = ck['group_index'].to(dev)
    teacher = OmniUnfrozenTeacher(
        sd['mean'], sd['scale'], sd['s_mean'], sd['v_walk32'], sd['basis_m63'],
        sd['walk_u_mean'], sd['walk_basis_q'],
    ).to(dev).eval()
    teacher.load_state_dict(sd)
    return ck, teacher, gi, ht, al


def _run_batched_omni_eval(
    teacher: OmniUnfrozenTeacher,
    gi: torch.Tensor,
    model,
    key_ids,
    states,
    command,
    body_id,
    cases_list,
    pool,
    dev,
    hold_ticks: int,
    alpha_smooth: float,
):
    from human_fly.common_evaluation import DT, HORIZON, failure_outcome, should_continue

    sims = [StandaloneCaseSim(model, key_ids, states, command, body_id, c) for c in cases_list]
    n = len(sims)
    rec_ticks = [0] * n
    ema_w = torch.zeros((n, SKEL_DIM), device=dev, dtype=torch.float32)
    ema_c = torch.zeros((n, SKEL_DIM), device=dev, dtype=torch.float32)
    ema_v = torch.zeros((n,), device=dev, dtype=torch.float32)
    in_rec = torch.zeros((n,), device=dev, dtype=torch.bool)
    rec_t = torch.zeros((n,), device=dev, dtype=torch.float32)
    calm_st = torch.zeros((n,), device=dev, dtype=torch.float32)
    hold_rem = torch.zeros((n,), device=dev, dtype=torch.float32)
    held_z = torch.zeros((n, OMNI_DIM), device=dev, dtype=torch.float32)
    z_cur = torch.zeros((n, OMNI_DIM), device=dev, dtype=torch.float32)
    mean_b, scale_b = teacher.mean, teacher.scale
    active = list(range(n))

    with torch.inference_mode():
        while active:
            obs_batch = np.stack(list(pool.map(lambda s: s.priv_obs_2314(), [sims[i] for i in active])))
            obs_t = torch.from_numpy(obs_batch).to(dev)
            f409_w, nxt_emaw, _ = compute_skeletal_ema_step(obs_t, mean_b, scale_b, ema_w[active], ema_v[active])
            o_can, c_y, s_y = canonicalize_yaw_obs(obs_t)
            f409_c, nxt_emac, nxt_emav = compute_skeletal_ema_step(o_can, mean_b, scale_b, ema_c[active], ema_v[active])
            instab_trig = is_recovery_state_v3(obs_t)
            nxt_ir, entered, nxt_rt, nxt_cs = update_recovery_hysteresis(
                instab_trig, c_y, s_y, in_rec[active], rec_t[active], calm_st[active],
            )
            f474 = teacher.build_rec_feat(f409_c, z_cur[active], c_y, s_y, cue_mask=1.0)
            act_walk = torch.tanh(teacher.walk_u_from_feat(f409_w))
            mz_r, _ = teacher.rec_dist_params(f474)
            nxt_zc, nxt_hz, _, _, nxt_hr, _ = step_omni_hold(
                nxt_ir, entered, hold_rem[active], held_z[active], z_cur[active], mz_r,
                hold_ticks=hold_ticks, alpha_smooth=alpha_smooth, deterministic=True,
            )
            act_rec = s_to_act(teacher.project_s(nxt_zc))
            act_138 = torch.where(nxt_ir.unsqueeze(-1), act_rec, act_walk)

            ema_w[active], ema_c[active], ema_v[active] = nxt_emaw, nxt_emac, nxt_emav
            in_rec[active], rec_t[active], calm_st[active] = nxt_ir, nxt_rt, nxt_cs
            hold_rem[active], held_z[active], z_cur[active] = nxt_hr, nxt_hz, nxt_zc

            act_np = act_138[:, gi].cpu().numpy()
            rec_np = nxt_ir.cpu().numpy()
            for idx_w, r_flag in zip(active, rec_np):
                if sims[idx_w].first_fall_tick is None and bool(r_flag):
                    rec_ticks[idx_w] += 1
            list(pool.map(lambda item: item[0].step_one(item[1]), zip([sims[i] for i in active], act_np)))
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
    with np.load(a.init_states_npz) as z:
        key_ids = z['key_body_ids'].tolist()
        states = {k: z[k].copy() for k in z.files if k != 'key_body_ids'}
    command = rate_command('walk_forward', (1.0, 0.0), 1.0)
    body_id = {model.body(i).name: i for i in range(model.nbody)}

    seen_paths, ckpts = set(), []
    for p in a.teacher_ckpt:
        rp = str(Path(p).resolve())
        if rp not in seen_paths and Path(p).exists():
            seen_paths.add(rp)
            ckpts.append(Path(p))

    results = {}
    best_ckpt_for_showcase = None
    best_score = (-1, -1.0)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for ck_path in ckpts:
            ck, teacher, gi, ht, al = _load_omni_teacher_ckpt(ck_path, dev, a.hold_ticks, a.alpha_smooth)
            t0 = time.monotonic()
            rows = _run_batched_omni_eval(
                teacher, gi, model, key_ids, states, command, body_id, cases, pool, dev, ht, al,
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
                best_ckpt_for_showcase = ck_path

            name = ck_path.name
            results[name] = dict(
                ckpt=str(ck_path),
                iteration=ck.get('iteration'),
                mixed_scale=ck.get('mixed_scale'),
                hold_ticks=ht,
                alpha_smooth=al,
                eval_s=round(dt_s, 1),
                total_survived=tot_surv,
                total_cases=len(rows),
                summary=summary,
                rows=rows,
            )
            print(f"\n=== {name} (it={ck.get('iteration')} scale={ck.get('mixed_scale')} hold={ht} a={al:.2f} | {dt_s:.1f}s) | TOTAL {tot_surv}/{len(rows)} ===", flush=True)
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
            del teacher
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()

        if a.showcase_json is not None and best_ckpt_for_showcase is not None:
            _, teacher, gi, ht, al = _load_omni_teacher_ckpt(best_ckpt_for_showcase, dev, a.hold_ticks, a.alpha_smooth)
            sh_cases = _build_heavy_showcase_cases(calm_cases)
            sh_rows = _run_batched_omni_eval(
                teacher, gi, model, key_ids, states, command, body_id, sh_cases, pool, dev, ht, al,
            )
            sh_surv = int(sum(r['survived'] for r in sh_rows))
            sh_out = dict(ckpt=str(best_ckpt_for_showcase), survived=sh_surv, total=len(sh_rows), rows=sh_rows)
            a.showcase_json.parent.mkdir(parents=True, exist_ok=True)
            a.showcase_json.write_text(json.dumps(sh_out, indent=2))
            print(f"\n=== Heavy Showcase ({best_ckpt_for_showcase.name}) | {sh_surv}/{len(sh_rows)} survived ===", flush=True)
            for r in sh_rows:
                print(
                    f"  {r['id']:28s}: {r['reason']:14s} t={r['t_end']:5.2f}s foot_x={r['min_foot_rel_x']:+.3f}m "
                    f"span={r['max_hand_span']:.3f}m xover={r['max_crossover']:+.3f}m yaw={r['max_yaw_deg']:5.1f}deg",
                    flush=True,
                )
            del teacher

    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(results, indent=2))
    print(f'\nWrote eval summary -> {a.out_json}', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('train', 'eval-v2'), default='train')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cloud-unthrottled', action='store_true')
    p.add_argument('--best-j', type=Path)
    p.add_argument('--walk-ckpt', type=Path)
    p.add_argument('--resume-ckpt', type=Path, default=None)
    p.add_argument('--templates-npz', type=Path, default=None)
    p.add_argument('--templates', type=int, default=64)
    p.add_argument('--out', type=Path)
    p.add_argument('--worlds', type=int, default=1024)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--horizon', type=int, default=1500)
    p.add_argument('--hold-ticks', type=int, default=3)
    p.add_argument('--alpha-smooth', type=float, default=0.45)
    p.add_argument('--z-reg', type=float, default=1e-5)
    p.add_argument('--mix-v3', default='calm:0.02,wind:0.06,lateral:0.08,back:0.10,mixed:0.54,heavy:0.20')
    p.add_argument('--iterations', type=int, default=180)
    p.add_argument('--seconds', type=float, default=3900.0)
    p.add_argument('--deadline', type=float, default=float('inf'))
    p.add_argument('--critic-warmup', type=int, default=3)
    p.add_argument('--lr', type=float, default=3.0e-4)
    p.add_argument('--critic-lr', type=float, default=5.0e-4)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=1024)
    p.add_argument('--target-kl', type=float, default=0.08)
    p.add_argument('--clip', type=float, default=0.20)
    p.add_argument('--gamma', type=float, default=0.995)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--mixed-scale-start', type=float, default=0.55)
    p.add_argument('--mixed-scale-end', type=float, default=0.90)
    p.add_argument('--scale-spread', type=float, default=0.25)
    p.add_argument('--curriculum-up', type=float, default=0.55)
    p.add_argument('--curriculum-down', type=float, default=0.25)
    p.add_argument('--curriculum-step', type=float, default=0.08)
    p.add_argument('--alive-bonus', type=float, default=0.60)
    p.add_argument('--fall-penalty', type=float, default=40.0)
    p.add_argument('--brake-bonus', type=float, default=0.35)
    p.add_argument('--cap-step-bonus', type=float, default=1.00)
    p.add_argument('--back-step-bonus', type=float, default=1.60)
    p.add_argument('--crossover-bonus', type=float, default=1.40)
    p.add_argument('--yaw-bonus', type=float, default=0.60)
    p.add_argument('--tilt-arrest-bonus', type=float, default=0.90)
    p.add_argument('--arm-react-bonus', type=float, default=1.50)
    p.add_argument('--toe-scuff-pen', type=float, default=0.25)
    p.add_argument('--save-every', type=int, default=30)
    p.add_argument('--save-minutes', type=float, default=8.0)
    p.add_argument('--pause-ms', type=float, default=9.0)
    p.add_argument('--substep-pause-ms', type=float, default=3.5)
    p.add_argument('--substep-chunk', type=int, default=5)
    p.add_argument('--warp-limit', type=float, default=4.2e9)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=92112901)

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
        if a.best_j is None or a.walk_ckpt is None or a.out is None:
            raise ValueError('--best-j, --walk-ckpt, and --out are required for --mode train')
        _train_main(a)
    else:
        if any(x is None for x in (a.teacher_ckpt, a.cases_json, a.selection_report, a.init_states_npz, a.out_json)):
            raise ValueError('eval-v2 requires --teacher-ckpt, --cases-json, --selection-report, --init-states-npz, --out-json')
        _eval_v2_main(a)


if __name__ == '__main__':
    main()
