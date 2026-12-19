"""31-D Moment-Arm Synergy Macro-Decision Teacher (`MomentArmSynergyTeacher`).

Solves the 138-D white-noise cancellation and KL-budget bottleneck:
- Builds an anatomical 31 x 138 skeletal moment-arm basis B from MuJoCo `actuator_moment`
  (`-M_acc`, thresholded at 12%, per-sign normalized to [-1, 1]) covering 31 major leg,
  trunk, neck, and arm DOFs.
- Runs frozen `best_j` deterministically on calm (`~is_rec`) ticks; on recovery (`is_rec`)
  ticks outputs pure additive synergy deltas `u_base + 5.0 * tanh((z @ B) / 5.0)`.
- Evaluates a zero-latency 60 ms (`hold_ticks=3`) macro-decision semi-MDP strictly on
  decision ticks `is_dec` in 31-D (`minibatch=512, lr=3e-4, target_kl=0.04`).
- Decouples `mixed_scale` curriculum (`mixed_focus` only) from `heavy` head/body impacts.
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.train_synergy_teacher', *sys.argv[1:]], _env)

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
from scripts.train_standalone_teacher import (
    NECK_IDX,
    PRIV_FEAT_DIM,
    PRIV_OBS_RAW_DIM,
    SHOULDER_ARM_SCAP_IDX,
    V3_CONDITIONS,
    StandaloneCaseSim,
    StandalonePrivCritic,
    _build_heavy_showcase_cases,
    _schedule_aux_v3,
    compute_priv_features_v3,
    diag_kl,
    diag_log_prob,
    parse_mix_v3,
)

SYNERGY_DOFS = (
    # Right leg (0..5)
    'hip_flexion_r', 'hip_adduction_r', 'hip_rotation_r',
    'knee_angle_r', 'ankle_angle_r', 'subtalar_angle_r',
    # Left leg (6..11)
    'hip_flexion_l', 'hip_adduction_l', 'hip_rotation_l',
    'knee_angle_l', 'ankle_angle_l', 'subtalar_angle_l',
    # Trunk (12..17)
    'L5_S1_FE', 'L5_S1_LB', 'L5_S1_AR',
    'T12_L1_FE', 'T12_L1_LB', 'T12_L1_AR',
    # Neck (18..20)
    'T1_head_neck_FE', 'T1_head_neck_LB', 'T1_head_neck_AR',
    # Right arm (21..25)
    'elv_angle_r', 'shoulder_elv_r', 'shoulder_rot_r',
    'elbow_flexion_r', 'pro_sup_r',
    # Left arm (26..30)
    'elv_angle_l', 'shoulder_elv_l', 'shoulder_rot_l',
    'elbow_flexion_l', 'pro_sup_l',
)
NUM_SYNERGIES = len(SYNERGY_DOFS)
Z_LOG_STD_MIN = -2.2
Z_LOG_STD_MAX = 0.2
C_MIN = 1.0 / (1.0 + math.exp(7.5))
C_MAX = 1.0 / (1.0 + math.exp(-2.5))
COMPACT_PRIV_FEAT_DIM = 238


def compute_compact_priv_features_v4(
    obs_2314: torch.Tensor,
    mean: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Slice strictly the 238-D skeletal + landmark + command + force/impulse + biomech features."""
    feat_v3 = compute_priv_features_v3(obs_2314, mean, scale)
    return torch.cat((feat_v3[..., :171], feat_v3[..., 2271:2314], feat_v3[..., -24:]), dim=-1)


def build_moment_arm_basis(model, group_index, states_list=None) -> torch.Tensor:
    """Compute (31, 138) normalized moment-arm synergy basis (-M_acc) across up to 16 poses."""
    import mujoco

    gi = group_index.detach().cpu().numpy() if isinstance(group_index, torch.Tensor) else np.asarray(group_index)
    dof_idx = [int(model.jnt_dofadr[model.joint(nm).id]) for nm in SYNERGY_DOFS]
    d = mujoco.MjData(model)
    m_acc = np.zeros((model.nu, NUM_SYNERGIES), dtype=np.float64)

    poses = list(states_list[:16]) if states_list else [None]
    for st in poses:
        mujoco.mj_resetData(model, d)
        if st is not None:
            if isinstance(st, dict):
                d.qpos[:] = st['qpos']
                if 'qvel' in st:
                    d.qvel[:] = st['qvel']
            elif len(st) == mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION):
                mujoco.mj_setState(model, d, st, mujoco.mjtState.mjSTATE_INTEGRATION)
            else:
                d.qpos[:] = st[:model.nq]
        mujoco.mj_forward(model, d)
        mom = np.zeros((model.nu, model.nv), dtype=np.float64)
        mujoco.mju_sparse2dense(mom, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        m_acc += (-mom[:, dof_idx]) / len(poses)

    basis = np.zeros((NUM_SYNERGIES, 138), dtype=np.float32)
    for g in range(138):
        mask = (gi == g)
        if bool(mask.any()):
            basis[:, g] = m_acc[mask].mean(axis=0)

    for j in range(NUM_SYNERGIES):
        row = basis[j]
        mx = float(np.abs(row).max())
        if mx > 0.0:
            row[np.abs(row) < 0.12 * mx] = 0.0
            pmax = float(row.max())
            nmax = float((-row).max())
            if pmax > 0.0:
                row[row > 0.0] /= pmax
            if nmax > 0.0:
                row[row < 0.0] /= nmax
        basis[j] = row
    basis_t = torch.from_numpy(basis)
    col_norms = torch.linalg.vector_norm(basis_t, dim=0).clamp_min(1.0)
    return basis_t / col_norms.unsqueeze(0)


def initial_synergy_std(device=None, control_space: str = 'u') -> torch.Tensor:
    """Anatomical exploration std over the 31 skeletal synergies."""
    if control_space == 'exc':
        std = torch.full((NUM_SYNERGIES,), 0.18, dtype=torch.float32, device=device)
        std[18:21] = 0.24
        std[21:31] = 0.35
        return std
    if control_space == 'u_clip':
        std = torch.full((NUM_SYNERGIES,), 0.22, dtype=torch.float32, device=device)
        std[12:18] = 0.20
        std[18:21] = 0.26
        std[21:31] = 0.36
        return std
    std = torch.full((NUM_SYNERGIES,), 0.26, dtype=torch.float32, device=device)
    std[12:18] = 0.24
    std[18:21] = 0.30
    std[21:31] = 0.36
    return std


class MomentArmSynergyTeacher(nn.Module):
    """31-D privileged synergy policy mapping observations to additive muscle-group deltas."""

    def __init__(
        self,
        mean: torch.Tensor,
        scale: torch.Tensor,
        basis: torch.Tensor,
        *,
        control_space: str = 'u',
        obs_mode: str = 'full2338',
    ):
        super().__init__()
        if control_space not in ('u', 'u_clip', 'exc'):
            raise ValueError(f'Unknown control_space: {control_space}')
        if obs_mode not in ('full2338', 'compact238'):
            raise ValueError(f'Unknown obs_mode: {obs_mode}')
        self.control_space = control_space
        self.obs_mode = obs_mode
        self.register_buffer('mean', mean.detach().clone().float())
        self.register_buffer('scale', scale.detach().clone().float())
        self.register_buffer('basis', basis.detach().clone().float())
        in_dim = COMPACT_PRIV_FEAT_DIM if obs_mode == 'compact238' else PRIV_FEAT_DIM
        h1 = 384 if obs_mode == 'compact238' else 512
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.LayerNorm(h1),
            nn.SiLU(),
            nn.Linear(h1, h1),
            nn.LayerNorm(h1),
            nn.SiLU(),
            nn.Linear(h1, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.z_head = nn.Linear(256, NUM_SYNERGIES)
        nn.init.zeros_(self.z_head.weight)
        nn.init.zeros_(self.z_head.bias)
        self.log_std = nn.Parameter(initial_synergy_std(control_space=control_space).log())

    def dist_params(self, obs_2314: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = (
            compute_compact_priv_features_v4(obs_2314, self.mean, self.scale)
            if self.obs_mode == 'compact238'
            else compute_priv_features_v3(obs_2314, self.mean, self.scale)
        )
        h = self.trunk(feat)
        if self.control_space == 'exc':
            mz = 3.0 * torch.tanh(self.z_head(h) / 3.0)
            ls = self.log_std.clamp(-2.6, 0.0).expand_as(mz)
        else:
            mz = 5.0 * torch.tanh(self.z_head(h) / 5.0)
            ls = self.log_std.clamp(Z_LOG_STD_MIN, Z_LOG_STD_MAX).expand_as(mz)
        return mz, ls

    def project_u(self, u_base: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        dz = 5.0 * torch.tanh((z @ self.basis) / 5.0)
        if self.control_space == 'u_clip':
            u_c = u_base.clamp(-1.25, 1.55)
            gate = torch.tanh(dz.abs() / 0.6)
            return u_base + gate * (u_c - u_base) + dz
        return u_base + dz

    def project_action(self, u_base: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if self.control_space == 'exc':
            a_base = torch.tanh(u_base)
            c_base = torch.sigmoid(5.0 * (a_base - 0.5))
            c_out = (c_base + 0.95 * torch.tanh(z @ self.basis)).clamp(C_MIN, C_MAX)
            return (0.5 + 0.2 * torch.logit(c_out)).clamp(-1.0, 1.0)
        return torch.tanh(self.project_u(u_base, z))

    def forward(
        self,
        obs_2314: torch.Tensor,
        u_base: torch.Tensor,
        is_rec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if is_rec is None:
            is_rec = is_recovery_state_v3(obs_2314)
        if not torch.is_grad_enabled() and not bool(is_rec.any()):
            return u_base
        mz, _ = self.dist_params(obs_2314)
        u_rec = self.project_u(u_base, mz)
        return torch.where(is_rec.unsqueeze(-1), u_rec, u_base)


class CompactPrivCritic(nn.Module):
    """Compact 238-D privileged value network over skeletal, landmark, force, and biomech features."""

    def __init__(self, mean: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer('mean', mean.detach().clone().float())
        self.register_buffer('scale', scale.detach().clone().float())
        self.net = nn.Sequential(
            nn.Linear(COMPACT_PRIV_FEAT_DIM, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(self, obs_2314: torch.Tensor) -> torch.Tensor:
        feat = compute_compact_priv_features_v4(obs_2314, self.mean, self.scale)
        return 100.0 * self.net(feat)[..., 0]


def step_macro_hold(
    is_rec: torch.Tensor,
    hold_rem: torch.Tensor,
    held_z: torch.Tensor,
    mz: torch.Tensor,
    ls: torch.Tensor | None = None,
    hold_ticks: int = 3,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-latency macro-decision hold state machine across batched environments.

    Triggers a new decision with 0-tick lag whenever `is_rec & (hold_rem <= 0.5)`, holds the
    selected `z` for `hold_ticks` total active ticks (unless `~is_rec`), and clears hold on calm.
    Returns `(z_use, is_dec, lp, next_hold_rem, next_held_z)`.
    """
    is_dec = is_rec & (hold_rem <= 0.5)
    if deterministic:
        z_cand = mz
        lp_cand = torch.zeros_like(hold_rem)
    else:
        assert ls is not None
        z_cand = mz + torch.exp(ls) * torch.randn_like(mz)
        lp_cand = diag_log_prob(mz, ls, z_cand)

    z_active = torch.where(is_dec.unsqueeze(-1), z_cand, held_z)
    z_zeros = torch.zeros_like(mz)
    z_use = torch.where(is_rec.unsqueeze(-1), z_active, z_zeros)
    lp = torch.where(is_dec, lp_cand, torch.zeros_like(lp_cand))

    rem_after_dec = torch.full_like(hold_rem, float(max(0, hold_ticks - 1)))
    rem_dec = (hold_rem - 1.0).clamp_min(0.0)
    next_hold_rem = torch.where(
        is_rec,
        torch.where(is_dec, rem_after_dec, rem_dec),
        torch.zeros_like(hold_rem),
    )
    next_held_z = z_use.detach()
    return z_use, is_dec, lp, next_hold_rem, next_held_z


def shield_base_obs(
    raw: torch.Tensor,
    is_rec: torch.Tensor,
    act_shadow: torch.Tensor,
    act_valid: torch.Tensor,
    best_j,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shield frozen `best_j` from OOD muscle activation/tendon spikes during recovery.

    Replaces `171:871` (muscle activations) with the internal `act_shadow` driven by
    `best_j`'s own baseline excitation and clamps normalized `871:2271` muscle
    lengths/velocities to `[-3.0, 3.0]` strictly when `is_rec & (act_valid > 0.5)`.
    """
    use_shadow = is_rec & (act_valid > 0.5)
    cur_shadow = torch.where(use_shadow.unsqueeze(-1), act_shadow, raw[:, 171:871])
    if not bool(use_shadow.any()):
        return raw, cur_shadow
    raw_j = raw.clone()
    raw_j[:, 171:871] = torch.where(use_shadow.unsqueeze(-1), cur_shadow, raw[:, 171:871])
    xn = best_j.normalize(raw_j)
    xn_m = xn[:, 871:2271].clamp(-3.0, 3.0)
    raw_m = xn_m * best_j.scale[871:2271] + best_j.mean[871:2271]
    raw_j[:, 871:2271] = torch.where(use_shadow.unsqueeze(-1), raw_m, raw_j[:, 871:2271])
    return raw_j, cur_shadow


def advance_act_shadow(
    cur_shadow: torch.Tensor,
    u_base: torch.Tensor,
    gi: torch.Tensor,
) -> torch.Tensor:
    """Advance first-order shadow muscle activations from `u_base` excitation."""
    c_b_700 = torch.sigmoid(5.0 * (torch.tanh(u_base) - 0.5))[:, gi]
    alpha = torch.where(c_b_700 > cur_shadow, 0.65, 0.35)
    return cur_shadow + alpha * (c_b_700 - cur_shadow)


def synergy_ppo_update(
    teacher: MomentArmSynergyTeacher,
    popt: torch.optim.Optimizer,
    obs: torch.Tensor,
    z: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    is_dec: torch.Tensor,
    *,
    epochs: int,
    minibatch: int,
    clip: float,
    target_kl: float,
    lr_mult: float,
    base_lr: float,
    anchor_obs: torch.Tensor | None = None,
    z_anchor: float = 0.0,
    cem_obs: torch.Tensor | None = None,
    cem_z: torch.Tensor | None = None,
    cem_bc_weight: float = 0.0,
    aux_batch: int = 256,
    z_reg: float = 1e-4,
    heartbeat=None,
) -> dict[str, float]:
    """Semi-MDP Diagonal Gaussian PPO update strictly on decision ticks `is_dec` (31-D)."""
    dec_mask = is_dec.reshape(-1)
    dec_frac = float(dec_mask.float().mean()) if len(dec_mask) else 0.0
    dec_idx = torch.nonzero(dec_mask).flatten()
    n_dec = int(len(dec_idx))
    if n_dec < 32:
        return dict(
            actor_steps=0, kl=0.0, pl=0.0, clipfrac=0.0, reverted=0,
            lr_mult=lr_mult, z_std=0.0, z_maxabs=0.0, dec_frac=dec_frac,
        )

    dev = obs.device
    obs_d = obs.detach()[dec_idx]
    z_d = z.detach()[dec_idx]
    old_lp_d = old_lp.detach()[dec_idx]
    adv_d = adv.detach()[dec_idx]
    nadv = (adv_d - adv_d.mean()) / (adv_d.std() + 1e-8)

    kl_n = min(4096, n_dec)
    kl_idx = torch.randperm(n_dec, device=dev)[:kl_n]
    with torch.no_grad():
        m_old, ls_old = teacher.dist_params(obs_d[kl_idx])
        ls_old = ls_old.detach()

    params = list(teacher.parameters())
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
            mz, ls = teacher.dist_params(obs_d[idx])
            lp = diag_log_prob(mz, ls, z_d[idx])
            ratio = (lp - old_lp_d[idx]).clamp(-10.0, 10.0).exp()
            surr = torch.min(ratio * nadv[idx], ratio.clamp(1.0 - clip, 1.0 + clip) * nadv[idx]).mean()
            loss = -surr + z_reg * mz.square().mean()
            if z_anchor > 0.0 and anchor_obs is not None and len(anchor_obs) > 0:
                a_idx = torch.randint(0, len(anchor_obs), (min(aux_batch, len(anchor_obs)),), device=dev)
                mz_anc, _ = teacher.dist_params(anchor_obs[a_idx].float())
                loss = loss + z_anchor * mz_anc.square().mean()
            if cem_bc_weight > 0.0 and cem_obs is not None and cem_z is not None and len(cem_obs) > 0:
                c_idx = torch.randint(0, len(cem_obs), (min(aux_batch, len(cem_obs)),), device=dev)
                mz_cem, _ = teacher.dist_params(cem_obs[c_idx].float())
                loss = loss + cem_bc_weight * (mz_cem - cem_z[c_idx].float()).square().mean()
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
            m_new, ls_new = teacher.dist_params(obs_d[kl_idx])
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
        mz_k, _ = teacher.dist_params(obs_d[kl_idx])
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
    mix = parse_mix_v3(a.mix_v3)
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

    best_j = load_graph_student(a.init, arithmetic=arith).to(dev).eval()
    for q in best_j.parameters():
        q.requires_grad_(False)
    if getattr(best_j, 'temporal_mode', None) != 'causal_delta_v1':
        raise ValueError('Synergy teacher expects causal_delta_v1 best_j init')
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
    cmd_vec = rate_command('walk_forward', (1.0, 0.0), 1.0)
    helper = BalanceFeatures(model)
    wm, _ = put_pinned_model(model, mjw, wp)
    if a.templates_npz is not None:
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
    else:
        raise ValueError('--templates-npz is required')

    basis_cpu = build_moment_arm_basis(model, gi, states_list=pose_states)
    basis_dev = basis_cpu.to(dev)

    templates = {nm: torch.cat(v) for nm, v in template_arrays.items()}
    n = a.worlds
    wd = mjw.put_data(model, first, nworld=n, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=512_000_000)
    bank.reset(torch.arange(n, device=dev), torch.arange(n, device=dev) % a.templates)

    body_id = {model.body(i).name: i for i in range(model.nbody)}
    world_kind = ['mixed'] * n
    staggered = [False] * n
    world_focus_mixed = [False] * n
    next_horizons = np.full(n, a.horizon, dtype=np.int64)
    recent_imp_sched = torch.zeros((n, a.horizon + 75, 3), dtype=torch.float32, device=dev)
    arrest_mask_sched = torch.zeros((n, a.horizon + 75), dtype=torch.float32, device=dev)
    body_oh_sched = torch.zeros((n, a.horizon + 75, 4), dtype=torch.float32, device=dev)
    cur_mixed_scale = [float(a.mixed_scale_start)]

    def make_world_schedule(i: int, init_stagger: int | None = None):
        sc = float(cur_mixed_scale[0])
        world_focus_mixed[i] = False
        cond = str(rng.choice(V3_CONDITIONS, p=mix))
        if init_stagger is not None and init_stagger > 0:
            tc_cond = 'mixed' if cond == 'heavy' else cond
            tc = training_case(rng, tc_cond)
            force, bodies = make_schedule(tc)
            if cond in ('mixed', 'heavy'):
                force = force * min(0.50, sc)
            off = int(init_stagger)
            hz = max(64, a.horizon - off)
            staggered[i] = True
        elif cond == 'heavy':
            lo_h = max(0.45, sc - 0.20)
            ep_sc = float(rng.uniform(lo_h, max(lo_h, min(1.10, sc + 0.15))))
            force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            t_p = int(rng.integers(6, 15))
            rh = rng.random()
            if rh < 0.45:
                n_p = 1 if sc < 0.75 else int(rng.choice((1, 2)))
                hz = 160 if n_p == 1 else 290
                for _ in range(n_p):
                    ang = float(rng.uniform(-np.pi, np.pi))
                    dur = int(rng.integers(3, 9))
                    strength = float(rng.uniform(120.0, 320.0)) * ep_sc
                    if t_p + dur <= a.horizon:
                        force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                        bodies[t_p:t_p + dur] = ['head_neck'] * dur
                    t_p += dur + int(rng.integers(80, 140))
            elif rh < 0.80:
                n_p = 1 if sc < 0.80 else int(rng.choice((1, 2)))
                hz = 160 if n_p == 1 else 290
                for _ in range(n_p):
                    ang = float(rng.uniform(np.pi - 0.7, np.pi + 0.7)) if rng.random() < 0.50 else float(rng.uniform(-np.pi, np.pi))
                    body = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r')))
                    dur = int(rng.integers(8, 21))
                    strength = float(rng.uniform(180.0, 340.0)) * ep_sc
                    if t_p + dur <= a.horizon:
                        force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                        bodies[t_p:t_p + dur] = [body] * dur
                    t_p += dur + int(rng.integers(80, 140))
            else:
                hz = 190
                ang = float(rng.uniform(-np.pi, np.pi))
                dur = int(rng.integers(30, 61))
                strength = float(rng.uniform(100.0, 200.0)) * ep_sc
                if t_p + dur <= a.horizon:
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                    bodies[t_p:t_p + dur] = ['thoracic1'] * dur
            off = 0
            hz = min(a.horizon, hz)
            staggered[i] = True
        elif cond == 'mixed' and rng.random() < 0.85:
            lo_m = max(0.45, sc - a.scale_spread)
            ep_sc = float(rng.uniform(lo_m, max(lo_m, min(1.15, sc + a.scale_spread))))
            force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            if sc < 0.85:
                if rng.random() < 0.70:
                    n_p, hz = 1, a.focus_horizon
                else:
                    n_p, hz = 2, min(a.horizon, a.focus_horizon + 120)
            else:
                rm_np = rng.random()
                if rm_np < 0.40:
                    n_p, hz = 1, a.focus_horizon
                elif rm_np < 0.80:
                    n_p, hz = 2, min(a.horizon, a.focus_horizon + 120)
                else:
                    n_p, hz = 3, min(a.horizon, a.focus_horizon + 240)
            t_p = int(rng.integers(6, 15))
            for _ in range(n_p):
                rm = rng.random()
                if rm < 0.40:
                    ang = float(rng.uniform(np.pi - 0.65, np.pi + 0.65))
                    body = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r')))
                elif rm < 0.75:
                    ang = float(rng.uniform(-np.pi, np.pi))
                    body = str(rng.choice(('humerus_l', 'humerus_r')))
                else:
                    ang = float(rng.uniform(-np.pi, np.pi))
                    body = str(rng.choice(('humerus_r', 'humerus_l', 'thoracic1')))
                dur = int(rng.integers(5, 41))
                strength = float(rng.uniform(30.0, 180.0)) * ep_sc
                if t_p + dur <= a.horizon:
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                    bodies[t_p:t_p + dur] = [body] * dur
                t_p += dur + int(rng.integers(80, 150))
            off = 0
            hz = min(a.horizon, hz)
            staggered[i] = True
            world_focus_mixed[i] = True
        else:
            assert cond in CONDITIONS
            tc = training_case(rng, cond)
            force, bodies = make_schedule(tc)
            if cond == 'mixed':
                lo_f = max(0.45, sc - 0.15)
                ep_sc = float(rng.uniform(lo_f, max(lo_f, min(1.05, sc + 0.15))))
                force = force * ep_sc
                if tc['pulses']:
                    p0 = int(tc['pulses'][0]['start_tick'])
                    lead = int(rng.integers(8, 18))
                    off = max(0, p0 - lead)
                    hz = min(a.horizon - off, 520)
                    staggered[i] = True
                else:
                    off = 0
                    hz = a.horizon
                    staggered[i] = False
            elif cond in ('lateral', 'back') and tc['pulses'] and rng.random() < 0.85:
                p0 = int(tc['pulses'][0]['start_tick'])
                lead = int(rng.integers(6, 16))
                off = max(0, p0 - lead)
                hz = min(a.horizon - off, 160)
                staggered[i] = True
            else:
                off = 0
                hz = a.horizon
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
        for j, i in enumerate(idx_list):
            o = None if offsets is None else int(offsets[j])
            f, b = make_world_schedule(i, init_stagger=o)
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

    ck = None
    ctrl_space = a.control_space
    obs_mode = a.obs_mode
    if a.resume_ckpt is not None:
        ck = torch.load(a.resume_ckpt, map_location='cpu', weights_only=False)
        ctrl_space = ck.get('control_space', ctrl_space)
        obs_mode = ck.get('obs_mode', obs_mode)
    teacher = MomentArmSynergyTeacher(
        mean_buf, scale_buf, basis_dev, control_space=ctrl_space, obs_mode=obs_mode,
    ).to(dev)
    critic = (CompactPrivCritic(mean_buf, scale_buf) if obs_mode == 'compact238' else StandalonePrivCritic(mean_buf, scale_buf)).to(dev)
    if ck is not None:
        teacher.load_state_dict(ck['teacher_state_dict'])
        if 'critic_state_dict' in ck:
            critic.load_state_dict(ck['critic_state_dict'])

    finished = []
    extra_fall_pen = float(a.fall_penalty - 10.0)
    prev_speed_err = torch.linalg.vector_norm(backend.mechanics['com_velocity'][:, :2] - commands[:, 12:14], dim=1).clone()
    floor_z = float(first.geom_xpos[model.geom('floor').id, 2])
    toes_r_id, calcn_r_id = body_id['toes_r'], body_id['calcn_r']
    toes_l_id, calcn_l_id = body_id['toes_l'], body_id['calcn_l']
    hand_r_id, hand_l_id = body_id['proximal_row_r'], body_id['proximal_row_l']
    pelv_id = body_id['pelvis']
    xpos_live = wp.to_torch(wd.xpos)
    prev_toes_r = xpos_live[:, toes_r_id].clone()
    prev_toes_l = xpos_live[:, toes_l_id].clone()
    prev_hand_r = xpos_live[:, hand_r_id].clone()
    prev_hand_l = xpos_live[:, hand_l_id].clone()
    init_obs = backend.observation
    init_hn = torch.hypot(init_obs[:, 1], init_obs[:, 3]).clamp_min(1e-6)
    prev_yaw_err = ((init_obs[:, 3] / init_hn).abs() + 0.22 * init_obs[:, 91].abs()).clone()
    prev_tilt_err = ((1.0 - backend.mechanics['upright']) + 0.16 * torch.hypot(init_obs[:, 89], init_obs[:, 90])).clone()
    init_p_cap = backend.mechanics['com'][:, :2] + backend.mechanics['com_velocity'][:, :2] / 3.132
    init_sup_r = 0.5 * (xpos_live[:, toes_r_id, :2] + xpos_live[:, calcn_r_id, :2])
    init_sup_l = 0.5 * (xpos_live[:, toes_l_id, :2] + xpos_live[:, calcn_l_id, :2])
    prev_dist_cap = torch.minimum(
        torch.linalg.vector_norm(init_p_cap - init_sup_r, dim=1),
        torch.linalg.vector_norm(init_p_cap - init_sup_l, dim=1),
    ).clone()

    rollout_span_vals = []
    rollout_footx_vals = []

    class Wrapped:
        def _obs(self, raw):
            t_clamp = backend.ticks.clamp_max(backend.force.shape[1] - 1)
            frc = backend.force[backend.rows, t_clamp]
            imp = recent_imp_sched[backend.rows, t_clamp]
            boh = body_oh_sched[backend.rows, t_clamp]
            return torch.cat((raw, frc, imp, boh), dim=1)

        def step(self, u):
            nonlocal prev_speed_err, prev_yaw_err, prev_tilt_err, prev_dist_cap
            act_exec = u[:, gi] if teacher.control_space == 'exc' else torch.tanh(u)[:, gi]
            obs, r, term, trunc = backend.step(act_exec)
            t_clamp = (backend.ticks - 1).clamp(0, arrest_mask_sched.shape[1] - 1)
            in_arrest = arrest_mask_sched[backend.rows, t_clamp] > 0.5
            com_xy = backend.mechanics['com'][:, :2]
            v_com_xy = backend.mechanics['com_velocity'][:, :2]
            p_cap = com_xy + v_com_xy / 3.132
            err_xy = v_com_xy - commands[:, 12:14]
            cur_err = torch.linalg.vector_norm(err_xy, dim=1)
            upright_ok = (backend.mechanics['upright'] > 0.45) & (backend.mechanics['pelvis_height'] > 0.56) & (~term)

            cur_tr = xpos_live[:, toes_r_id]
            cur_tl = xpos_live[:, toes_l_id]
            cur_cr = xpos_live[:, calcn_r_id]
            cur_cl = xpos_live[:, calcn_l_id]
            cur_hr = xpos_live[:, hand_r_id]
            cur_hl = xpos_live[:, hand_l_id]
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
            back_retreat = (v_com_xy[:, 0] < -0.05) | (p_cap[:, 0] < torch.minimum(sup_r[:, 0], sup_l[:, 0]) - 0.06)
            balance_lost = (cur_dist_cap > 0.20) | (backend.mechanics['upright'] < 0.92) | back_retreat | (yaw_sin_now > 0.32)

            if a.alive_bonus > 0.0:
                r = torch.where(upright_ok, r + a.alive_bonus, r)

            act_rew_mask = in_arrest | balance_lost
            if bool(act_rew_mask.any()):
                vel_pen = (0.8 - backend.reward_terms['velocity']).clamp_min(0.0)
                ang_pen = (-backend.reward_terms['excess_net_angular_momentum']).clamp_min(0.0)
                brake = a.brake_bonus * (prev_speed_err - cur_err).clamp(-0.6, 0.6) * ((prev_speed_err > 0.45) & (~balance_lost)).float()
                r = torch.where(act_rew_mask & upright_ok, r + vel_pen + ang_pen + brake, r)

            foot_adj = torch.zeros_like(r)
            need_step = (cur_err > 0.28) | (cur_dist_cap > 0.16)
            scuff_r = (l_stance & (r_spd > 0.70)).float() * ((0.030 - hr_toe) / 0.030).clamp(0.0, 1.0)
            scuff_l = (r_stance & (l_spd > 0.70)).float() * ((0.030 - hl_toe) / 0.030).clamp(0.0, 1.0)
            foot_adj = foot_adj - a.toe_scuff_pen * (scuff_r + scuff_l) * need_step.float()

            err_dir = err_xy / cur_err[:, None].clamp_min(1e-4)
            adv_r = ((vr_xy - v_com_xy) * err_dir).sum(dim=1).clamp(0.0, 2.2) * (l_stance & (hr_toe > 0.044)).float()
            adv_l = ((vl_xy - v_com_xy) * err_dir).sum(dim=1).clamp(0.0, 2.2) * (r_stance & (hl_toe > 0.044)).float()
            foot_adj = foot_adj + a.swing_clear_bonus * torch.maximum(adv_r, adv_l) * (cur_err > 0.38).float()

            u_to_cap_l = (p_cap - cur_tl[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tl[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
            u_to_cap_r = (p_cap - cur_tr[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tr[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
            clr_l_cap = ((hl_toe - 0.038) / 0.045).clamp(0.0, 1.0)
            clr_r_cap = ((hr_toe - 0.038) / 0.045).clamp(0.0, 1.0)
            cap_sw_l = (r_stance & (~l_stance) & (d_cap_r > 0.16)).float() * clr_l_cap * (vl_xy * u_to_cap_l).sum(dim=1).clamp(0.0, 2.8)
            cap_sw_r = (l_stance & (~r_stance) & (d_cap_l > 0.16)).float() * clr_r_cap * (vr_xy * u_to_cap_r).sum(dim=1).clamp(0.0, 2.8)
            cap_land = ((prev_dist_cap > 0.18) & (r_stance | l_stance)).float() * (prev_dist_cap - cur_dist_cap).clamp(-0.12, 0.35) * 2.2
            foot_adj = foot_adj + a.cap_step_bonus * (0.55 * torch.maximum(cap_sw_l, cap_sw_r) + cap_land)

            bk_sw_l = (r_stance & (~l_stance)).float() * ((hl_toe - 0.030) / 0.045).clamp(0.0, 1.0) * (v_com_xy[:, 0] - vl_xy[:, 0]).clamp(0.0, 2.6)
            bk_sw_r = (l_stance & (~r_stance)).float() * ((hr_toe - 0.030) / 0.045).clamp(0.0, 1.0) * (v_com_xy[:, 0] - vr_xy[:, 0]).clamp(0.0, 2.6)
            bk_plant = (r_stance | l_stance).float() * (com_xy[:, 0] - torch.minimum(sup_r[:, 0], sup_l[:, 0]) - 0.06).clamp(0.0, 0.40) * 1.8
            foot_adj = foot_adj + a.back_step_bonus * back_retreat.float() * (0.55 * torch.maximum(bk_sw_l, bk_sw_r) + bk_plant)

            span = cur_cr[:, :2] - cur_cl[:, :2]
            u_out_r = span / torch.linalg.vector_norm(span, dim=1, keepdim=True).clamp_min(1e-3)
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
            foot_adj = foot_adj + a.yaw_bonus * yaw_prog + yaw_pen
            prev_yaw_err = cur_yaw_err.detach()

            cur_tilt_err = (1.0 - backend.mechanics['upright']) + 0.16 * torch.hypot(obs[:, 89], obs[:, 90])
            tilt_prog = (prev_tilt_err - cur_tilt_err).clamp(-0.20, 0.28) * 4.5 * (prev_tilt_err > 0.06).float()
            foot_adj = foot_adj + a.tilt_arrest_bonus * tilt_prog
            prev_tilt_err = cur_tilt_err.detach()

            cur_pelv = xpos_live[:, pelv_id]
            dhr = cur_hr - cur_pelv
            dhl = cur_hl - cur_pelv
            out_hr = -(-s_h * dhr[:, 0] + c_h * dhr[:, 1])
            out_hl = (-s_h * dhl[:, 0] + c_h * dhl[:, 1])
            arm_spread = (out_hr - 0.25).clamp(0.0, 0.42) + (out_hl - 0.25).clamp(0.0, 0.42)
            arm_lift = 0.55 * ((dhr[:, 2] + 0.03).clamp(0.0, 0.35) + (dhl[:, 2] + 0.03).clamp(0.0, 0.35))
            vhr_rel = (cur_hr[:, :2] - prev_hand_r[:, :2]) * 50.0 - v_com_xy
            vhl_rel = (cur_hl[:, :2] - prev_hand_l[:, :2]) * 50.0 - v_com_xy
            vhr_fwd = c_h * vhr_rel[:, 0] + s_h * vhr_rel[:, 1]
            vhl_fwd = c_h * vhl_rel[:, 0] + s_h * vhl_rel[:, 1]
            fwd_throw = back_retreat.float() * (0.5 * (vhr_fwd + vhl_fwd)).clamp(0.0, 2.2) * 0.35
            yaw_throw = (obs[:, 91].abs() > 0.40).float() * (-torch.sign(obs[:, 91]) * (vhr_fwd - vhl_fwd)).clamp(0.0, 2.5) * 0.28
            foot_adj = foot_adj + a.arm_react_bonus * balance_lost.float() * (arm_spread + arm_lift + fwd_throw + yaw_throw)

            r = torch.where(upright_ok, r + foot_adj, r)

            act_m = act_rew_mask & upright_ok
            if bool(act_m.any()):
                rollout_span_vals.append(float((out_hr[act_m] + out_hl[act_m]).mean()))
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
            for i in done:
                finished.append((world_kind[i], bool(term[i]), staggered[i], world_focus_mixed[i]))
            return self._obs(obs), r, term, trunc

        def reset(self, indices):
            nonlocal prev_speed_err, prev_yaw_err, prev_tilt_err, prev_dist_cap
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

    def force_reset_all():
        backend.needs_reset.fill_(True)
        return env.reset(torch.arange(n, device=dev))

    finished.clear()
    rollout_span_vals.clear()
    rollout_footx_vals.clear()
    init_obs_ppo = force_reset_all()

    popt = torch.optim.Adam(teacher.parameters(), lr=a.lr)
    copt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    (a.out / 'config.json').write_text(json.dumps(
        dict({k: str(v) for k, v in vars(a).items()}, versions=versions),
        indent=2,
    ))

    rollout_z = []
    rollout_is_dec = []
    rollout_is_rec = []

    def act(obs, memory=None):
        with torch.no_grad():
            raw = obs[:, :2304]
            mem_j = memory[:, :TEMPORAL_MEM_DIM]
            hold_rem = memory[:, TEMPORAL_MEM_DIM]
            held_z = memory[:, TEMPORAL_MEM_DIM + 1:TEMPORAL_MEM_DIM + 1 + NUM_SYNERGIES]
            act_valid = memory[:, TEMPORAL_MEM_DIM + 1 + NUM_SYNERGIES]
            act_shadow = memory[:, TEMPORAL_MEM_DIM + 2 + NUM_SYNERGIES:]

            is_rec = is_recovery_state_v3(obs)
            if a.shield_base:
                raw_j, cur_shadow = shield_base_obs(raw, is_rec, act_shadow, act_valid, best_j)
            else:
                raw_j = raw
                cur_shadow = raw[:, 171:871]

            d_feat, next_mem_j = causal_delta_step(best_j.normalize(raw_j), mem_j)
            u_base = pre_tanh(best_j, raw_j, temporal=d_feat)
            next_shadow = advance_act_shadow(cur_shadow, u_base, gi)
            next_valid = torch.ones_like(act_valid)

            mz, ls = teacher.dist_params(obs)
            z_use, is_dec, lp, next_rem, next_hz = step_macro_hold(
                is_rec, hold_rem, held_z, mz, ls, hold_ticks=a.hold_ticks, deterministic=False,
            )
            if teacher.control_space == 'exc':
                u_out = torch.where(is_rec.unsqueeze(-1), teacher.project_action(u_base, z_use), torch.tanh(u_base))
            else:
                u_out = torch.where(is_rec.unsqueeze(-1), teacher.project_u(u_base, z_use), u_base)
            v = critic(obs)
            next_memory = torch.cat(
                (next_mem_j, next_rem.unsqueeze(-1), next_hz, next_valid.unsqueeze(-1), next_shadow),
                dim=1,
            )
            rollout_z.append(z_use.detach())
            rollout_is_dec.append(is_dec.detach())
            rollout_is_rec.append(is_rec.detach())
        return PolicyOutput(u_out, lp, v, memory=next_memory)

    def value_fn(obs):
        with torch.no_grad():
            return critic(obs)

    frontier = Frontier(
        init_obs_ppo,
        backend.ticks.clone(),
        torch.zeros(n, device=dev, dtype=torch.int64),
        memory=torch.zeros((n, TEMPORAL_MEM_DIM + 1 + NUM_SYNERGIES + 1 + 700), device=dev, dtype=torch.float32),
    )
    log = (a.out / 'metrics.jsonl').open('a')
    last_save = time.monotonic()
    lr_mult, reverted = 1.0, 0
    it, total = 0, 0
    mf_n, mf_surv = 0, 0
    rate_n, rate_surv = 0, 0
    last_mf_rate = None
    last_heavy_rate = None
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
            control_space=teacher.control_space,
            obs_mode=teacher.obs_mode,
            shield_base=bool(a.shield_base),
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
            rollout_z.clear()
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
            obs = d['observation'].reshape(-1, PRIV_OBS_RAW_DIM)
            old_lp = d['log_prob'].reshape(-1)
            adv, ret = d['advantage'].reshape(-1), d['return'].reshape(-1)
            z_flat = torch.stack(rollout_z, dim=0).reshape(-1, NUM_SYNERGIES)
            dec_flat = torch.stack(rollout_is_dec, dim=0).reshape(-1)
            rec_flat = torch.stack(rollout_is_rec, dim=0).reshape(-1)
            rollout_z.clear()
            rollout_is_dec.clear()
            rollout_is_rec.clear()
            m_total = len(obs)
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
                    vloss = 0.5 * ((critic(obs[idx]) - ret[idx]) / 100.0).square().mean()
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
                lr_mult=lr_mult, z_std=0.0, z_maxabs=0.0,
                dec_frac=float(dec_flat.float().mean()),
            )
            if it >= a.critic_warmup:
                act_stats = synergy_ppo_update(
                    teacher, popt, obs, z_flat, old_lp, adv, dec_flat,
                    epochs=a.epochs, minibatch=a.minibatch, clip=a.clip,
                    target_kl=a.target_kl, lr_mult=lr_mult, base_lr=a.lr,
                    z_reg=a.z_reg, heartbeat=heartbeat,
                )
                lr_mult = act_stats['lr_mult']
                reverted += act_stats['reverted']

            update_s = time.monotonic() - t1
            it += 1

            by = {c: dict(n=0, fell=0, survived=0) for c in (*V3_CONDITIONS, 'mixed_focus', 'stagger')}
            for kind, fell, stag, fmix in finished:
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

            # Decoupled curriculum: driven strictly by mixed_focus alone (heavy logged separately)
            if it > a.critic_warmup:
                mf_n += by['mixed_focus']['n']
                mf_surv += by['mixed_focus']['survived']
                rate_n += by['mixed_focus']['n']
                rate_surv += by['mixed_focus']['survived']
                if mf_n > 0:
                    last_mf_rate = round(mf_surv / mf_n, 4)
                if mf_n >= 48:
                    mf_rate_val = mf_surv / mf_n
                    if mf_rate_val >= a.curriculum_up:
                        cur_mixed_scale[0] = min(float(a.mixed_scale_end), cur_mixed_scale[0] + float(a.curriculum_step))
                        mf_n = mf_surv = 0
                    elif mf_rate_val < a.curriculum_down:
                        cur_mixed_scale[0] = max(float(a.mixed_scale_start), cur_mixed_scale[0] - 0.05)
                        mf_n = mf_surv = 0
                    elif mf_n >= 96:
                        mf_n //= 2
                        mf_surv //= 2

            with torch.no_grad():
                std_clamp = (-2.6, 0.0) if teacher.control_space == 'exc' else (Z_LOG_STD_MIN, Z_LOG_STD_MAX)
                std_vec = torch.exp(teacher.log_std.clamp(*std_clamp))
                std_leg = round(float(std_vec[:12].mean()), 4)
                std_neck = round(float(std_vec[18:21].mean()), 4)
                std_arm = round(float(std_vec[21:31].mean()), 4)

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
                mixed_focus_rate=(cur_mf_rate if cur_mf_rate is not None else last_mf_rate),
                heavy_rate=(cur_heavy_rate if cur_heavy_rate is not None else last_heavy_rate),
                z_std=round(act_stats['z_std'], 4),
                z_maxabs=round(act_stats['z_maxabs'], 4),
                std_leg=std_leg,
                std_arm=std_arm,
                std_neck=std_neck,
                hand_span_mean=(None if not rollout_span_vals else round(float(np.mean(rollout_span_vals)), 3)),
                back_foot_x_mean=(None if not rollout_footx_vals else round(float(np.mean(rollout_footx_vals)), 3)),
                vl=round(vl_sum / max(1, c_cnt), 5),
                pl=round(act_stats['pl'], 5),
                kl=round(act_stats['kl'], 5),
                clipfrac=round(act_stats['clipfrac'], 5),
                wall=round(time.monotonic() - started),
            )
            if cuda:
                free, total_mem = torch.cuda.mem_get_info()
                row.update(
                    device_used_gb=round((total_mem - free) / 1e9, 3),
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
            if it >= max(a.critic_warmup + 15, 25) and rate_n >= 40:
                rr = rate_surv / rate_n
                if float(cur_mixed_scale[0]) >= best_scale_seen - 1e-4 and rr > best_mf_rate:
                    best_mf_rate = rr
                    save('best_rate')
                if rate_n >= 80:
                    rate_n //= 2
                    rate_surv //= 2
            if (a.save_every > 0 and it >= a.critic_warmup and it % a.save_every == 0) or (time.monotonic() - last_save > 60 * a.save_minutes):
                save(f'{it:05d}')
                last_save = time.monotonic()
    finally:
        if saved_last[0] != it:
            save(f'{it:05d}')
        if heartbeat is not None:
            heartbeat.close()


def _run_batched_synergy_eval(
    teacher: MomentArmSynergyTeacher,
    best_j,
    gi,
    model,
    key_ids,
    states,
    command,
    body_id,
    cases_list,
    pool,
    dev,
    hold_ticks: int,
    shield_base: bool = False,
):
    from human_fly.common_evaluation import DT, HORIZON, failure_outcome, should_continue
    from human_fly.common_students import TEMPORAL_MEM_DIM, causal_delta_step
    from scripts.ppo_finetune import pre_tanh

    sims = [StandaloneCaseSim(model, key_ids, states, command, body_id, c) for c in cases_list]
    n = len(sims)
    rec_ticks = [0] * n
    hidden = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)
    hold_rem = torch.zeros((n,), device=dev, dtype=torch.float32)
    held_z = torch.zeros((n, NUM_SYNERGIES), device=dev, dtype=torch.float32)
    act_valid = torch.zeros((n,), device=dev, dtype=torch.float32)
    act_shadow = torch.zeros((n, 700), device=dev, dtype=torch.float32)
    active = list(range(n))

    with torch.inference_mode():
        while active:
            obs_batch = np.stack(list(pool.map(lambda s: s.priv_obs_2314(), [sims[i] for i in active])))
            obs_t = torch.from_numpy(obs_batch).to(dev)
            raw_t = obs_t[:, :2304]
            is_rec = is_recovery_state_v3(obs_t)
            if shield_base:
                raw_j, cur_shadow = shield_base_obs(raw_t, is_rec, act_shadow[active], act_valid[active], best_j)
            else:
                raw_j = raw_t
                cur_shadow = raw_t[:, 171:871]
            d_feat, next_hid = causal_delta_step(best_j.normalize(raw_j), hidden[active])
            hidden[active] = next_hid
            u_base = pre_tanh(best_j, raw_j, temporal=d_feat)
            act_shadow[active] = advance_act_shadow(cur_shadow, u_base, gi)
            act_valid[active] = 1.0

            if not bool(is_rec.any()):
                hold_rem[active] = 0.0
                held_z[active] = 0.0
                act_all = torch.tanh(u_base)
            else:
                mz, _ = teacher.dist_params(obs_t)
                z_use, _, _, next_rem, next_hz = step_macro_hold(
                    is_rec, hold_rem[active], held_z[active], mz, hold_ticks=hold_ticks, deterministic=True,
                )
                hold_rem[active] = next_rem
                held_z[active] = next_hz
                act_all = torch.where(is_rec.unsqueeze(-1), teacher.project_action(u_base, z_use), torch.tanh(u_base))

            act_np = act_all[:, gi].cpu().numpy()
            rec_np = is_rec.cpu().numpy()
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
    from scripts.gpu_dapg import load_graph_student

    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    arith = 'dense' if cuda else 'sparse'

    best_j = load_graph_student(str(a.best_j), arithmetic=arith).to(dev).eval()
    gi = best_j.group_index.to(dev)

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

    seen_paths = set()
    ckpts = []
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
            ck = torch.load(ck_path, map_location='cpu', weights_only=False)
            sd = ck['teacher_state_dict']
            ht = int(ck.get('hold_ticks', a.hold_ticks))
            sh_flag = bool(ck.get('shield_base', False))
            teacher = MomentArmSynergyTeacher(
                sd['mean'], sd['scale'], sd['basis'],
                control_space=ck.get('control_space', 'u'),
                obs_mode=ck.get('obs_mode', 'full2338'),
            ).to(dev).eval()
            teacher.load_state_dict(sd)

            t0 = time.monotonic()
            rows = _run_batched_synergy_eval(
                teacher, best_j, gi, model, key_ids, states, command, body_id, cases, pool, dev, ht,
                shield_base=sh_flag,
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
                eval_s=round(dt_s, 1),
                total_survived=tot_surv,
                total_cases=len(rows),
                summary=summary,
                rows=rows,
            )

            print(f"\n=== {name} (it={ck.get('iteration')} scale={ck.get('mixed_scale')} hold={ht} | {dt_s:.1f}s) | TOTAL {tot_surv}/{len(rows)} ===", flush=True)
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
            ck = torch.load(best_ckpt_for_showcase, map_location='cpu', weights_only=False)
            sd = ck['teacher_state_dict']
            ht = int(ck.get('hold_ticks', a.hold_ticks))
            sh_flag = bool(ck.get('shield_base', False))
            teacher = MomentArmSynergyTeacher(
                sd['mean'], sd['scale'], sd['basis'],
                control_space=ck.get('control_space', 'u'),
                obs_mode=ck.get('obs_mode', 'full2338'),
            ).to(dev).eval()
            teacher.load_state_dict(sd)
            sh_cases = _build_heavy_showcase_cases(calm_cases)
            sh_rows = _run_batched_synergy_eval(
                teacher, best_j, gi, model, key_ids, states, command, body_id, sh_cases, pool, dev, ht,
                shield_base=sh_flag,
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
    p.add_argument('--init', type=Path)
    p.add_argument('--resume-ckpt', type=Path, default=None)
    p.add_argument('--templates-npz', type=Path, default=None)
    p.add_argument('--templates', type=int, default=64)
    p.add_argument('--out', type=Path)
    p.add_argument('--worlds', type=int, default=512)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--horizon', type=int, default=1500)
    p.add_argument('--hold-ticks', type=int, default=3)
    p.add_argument('--control-space', choices=('u', 'u_clip', 'exc'), default='u_clip')
    p.add_argument('--obs-mode', choices=('full2338', 'compact238'), default='compact238')
    p.add_argument('--shield-base', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--z-reg', type=float, default=5e-4)
    p.add_argument('--focus-horizon', type=int, default=140)
    p.add_argument('--mix-v3', default='calm:0.0,wind:0.0,lateral:0.08,back:0.12,mixed:0.60,heavy:0.20')
    p.add_argument('--iterations', type=int, default=260)
    p.add_argument('--seconds', type=float, default=2400.0)
    p.add_argument('--deadline', type=float, default=float('inf'))
    p.add_argument('--critic-warmup', type=int, default=8)
    p.add_argument('--lr', type=float, default=1.5e-4)
    p.add_argument('--critic-lr', type=float, default=5e-4)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=512)
    p.add_argument('--target-kl', type=float, default=0.04)
    p.add_argument('--clip', type=float, default=0.20)
    p.add_argument('--gamma', type=float, default=0.995)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--mixed-scale-start', type=float, default=0.45)
    p.add_argument('--mixed-scale-end', type=float, default=1.15)
    p.add_argument('--scale-spread', type=float, default=0.25)
    p.add_argument('--curriculum-up', type=float, default=0.65)
    p.add_argument('--curriculum-down', type=float, default=0.28)
    p.add_argument('--curriculum-step', type=float, default=0.10)
    p.add_argument('--alive-bonus', type=float, default=0.50)
    p.add_argument('--fall-penalty', type=float, default=40.0)
    p.add_argument('--brake-bonus', type=float, default=0.35)
    p.add_argument('--cap-step-bonus', type=float, default=0.35)
    p.add_argument('--back-step-bonus', type=float, default=0.50)
    p.add_argument('--crossover-bonus', type=float, default=0.40)
    p.add_argument('--yaw-bonus', type=float, default=0.40)
    p.add_argument('--tilt-arrest-bonus', type=float, default=0.35)
    p.add_argument('--arm-react-bonus', type=float, default=0.50)
    p.add_argument('--swing-clear-bonus', type=float, default=0.25)
    p.add_argument('--toe-scuff-pen', type=float, default=0.25)
    p.add_argument('--save-every', type=int, default=40)
    p.add_argument('--save-minutes', type=float, default=8.0)
    p.add_argument('--pause-ms', type=float, default=9.0)
    p.add_argument('--substep-pause-ms', type=float, default=3.5)
    p.add_argument('--substep-chunk', type=int, default=5)
    p.add_argument('--warp-limit', type=float, default=4.2e9)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=82112855)

    p.add_argument('--best-j', type=Path, default=None)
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
        if a.init is None or a.out is None:
            raise ValueError('--init and --out are required for --mode train')
        _train_main(a)
    else:
        if any(x is None for x in (a.best_j, a.teacher_ckpt, a.cases_json, a.selection_report, a.init_states_npz, a.out_json)):
            raise ValueError('eval-v2 requires --best-j, --teacher-ckpt, --cases-json, --selection-report, --init-states-npz, --out-json')
        _eval_v2_main(a)


if __name__ == '__main__':
    main()
