"""Standalone Unfrozen 63-D Joint-Synergy Whole-Body Teacher (`Joint63Teacher`).

Breaks through the frozen-`best_j` residual ceiling (`0/20 mixed`):
- Builds an orthonormal (138, 63) joint basis Q from top-32 calm-walking SVD modes
  plus 31 MuJoCo anatomical moment-arm synergies (`QR([Vh[:32]; basis31]^T)`), with
  dead-zone-free clamping `u_out = (u_mean + z @ Q.T).clamp(-1.8, 2.0)`.
- Feeds a 409-D compact skeletal temporal feature (`238-D` `compute_compact_priv_features_v4`
  + `171-D` causal skeletal EMA delta), excluding all 2,100 noisy muscle/tendon dims.
- Stage 0 runs On-Policy Warp-GPU DAgger against `best_j` with a hard 30s calm gate,
  harvests 32,768 calm-only (`~is_rec`) anchors, then frees `best_j` completely.
- Stage 1 runs unfrozen 63-D whole-body PPO (`calm:0.08, wind:0.06, lateral:0.08,
  back:0.10, mixed:0.50, heavy:0.18`) with calm-anchor protection so calm walking
  stays locked while arm flings, backsteps, and crossover steps optimize end-to-end.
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.train_joint63_teacher', *sys.argv[1:]], _env)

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
    PRIV_OBS_RAW_DIM,
    V3_CONDITIONS,
    StandaloneCaseSim,
    _build_heavy_showcase_cases,
    _schedule_aux_v3,
    diag_kl,
    diag_log_prob,
    parse_mix_v3,
)
from scripts.train_synergy_teacher import (
    COMPACT_PRIV_FEAT_DIM,
    NUM_SYNERGIES,
    build_moment_arm_basis,
    compute_compact_priv_features_v4,
)

WALK_SVD_DIM = 32
JOINT_DIM = WALK_SVD_DIM + NUM_SYNERGIES  # 63
BRAKE_DIM = 2
REC_DIM = NUM_SYNERGIES + BRAKE_DIM  # 33
BRAKE_BIAS = -2.4
SKEL_DIM = 171
COMPACT_TEMP_DIM = COMPACT_PRIV_FEAT_DIM + SKEL_DIM  # 409
CALM_LOG_STD = math.log(0.12)
REC_LOG_STD_MIN = math.log(0.08)
REC_LOG_STD_MAX = math.log(1.60)


def compute_skeletal_ema_step(
    obs_2314: torch.Tensor,
    mean: torch.Tensor,
    scale: torch.Tensor,
    ema_skel: torch.Tensor,
    ema_valid: torch.Tensor,
    alpha: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 409-D temporal compact feature `(feat_238, d_skel_171)` with causal EMA."""
    feat_238 = compute_compact_priv_features_v4(obs_2314, mean, scale)
    x_skel = feat_238[..., :SKEL_DIM]
    cur_ema = torch.where((ema_valid > 0.5).unsqueeze(-1), ema_skel, x_skel)
    d_skel = (x_skel - cur_ema).clamp(-5.0, 5.0)
    next_ema = (1.0 - alpha) * cur_ema + alpha * x_skel
    next_valid = torch.ones_like(ema_valid)
    feat_409 = torch.cat((feat_238, d_skel), dim=-1)
    return feat_409, next_ema, next_valid


def build_joint63_basis(u_samples: torch.Tensor, basis31: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(u_mean_138, Q_138x63)` orthonormal basis from calm walking SVD + 31 synergies."""
    u_clamped = u_samples.float().clamp(-1.6, 1.8)
    u_mean = u_clamped.mean(dim=0)
    u_centered = u_clamped - u_mean.unsqueeze(0)
    _, _, vh = torch.linalg.svd(u_centered, full_matrices=False)
    walk_modes = vh[:WALK_SVD_DIM]
    joint = torch.cat((walk_modes, basis31.float()), dim=0)  # (63, 138)
    q, _ = torch.linalg.qr(joint.T, mode='reduced')  # (138, 63)
    return u_mean.float(), q.float()


def build_unit_synergy_basis(basis31: torch.Tensor) -> torch.Tensor:
    """Normalize each row of `(31, 138)` moment-arm basis to unit L2 norm."""
    b31_f = basis31.float()
    return b31_f / b31_f.norm(dim=1, keepdim=True).clamp_min(1e-8)


def initial_joint63_rec_std(device=None) -> torch.Tensor:
    """Well-conditioned 33-D initial recovery exploration std (31 pure synergies + 2 brakes)."""
    std = torch.empty((REC_DIM,), dtype=torch.float32, device=device)
    std[0:12] = 0.30   # pure leg synergies
    std[12:18] = 0.30  # trunk synergies
    std[18:21] = 0.35  # neck synergies
    std[21:31] = 0.80  # pure arm synergies (zero leg leakage)
    std[31:33] = 0.45  # leg brake + upper-body brake
    return std


def _make_walk_trunk() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(COMPACT_TEMP_DIM, 512),
        nn.LayerNorm(512),
        nn.SiLU(),
        nn.Linear(512, 512),
        nn.LayerNorm(512),
        nn.SiLU(),
        nn.Linear(512, 256),
        nn.LayerNorm(256),
        nn.SiLU(),
    )


def _make_rec_trunk() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(COMPACT_TEMP_DIM, 384),
        nn.LayerNorm(384),
        nn.SiLU(),
        nn.Linear(384, 384),
        nn.LayerNorm(384),
        nn.SiLU(),
        nn.Linear(384, 256),
        nn.LayerNorm(256),
        nn.SiLU(),
    )


class Joint63Teacher(nn.Module):
    """Frozen 63-D calm walking policy + unfrozen 33-D anatomical residual & split-brake recovery."""

    def __init__(
        self,
        mean: torch.Tensor,
        scale: torch.Tensor,
        u_mean: torch.Tensor,
        basis_q: torch.Tensor,
        basis_syn: torch.Tensor | None = None,
    ):
        super().__init__()
        self.register_buffer('mean', mean.detach().clone().float())
        self.register_buffer('scale', scale.detach().clone().float())
        self.register_buffer('u_mean', u_mean.detach().clone().float())
        self.register_buffer('basis_q', basis_q.detach().clone().float())
        if basis_syn is None:
            bsyn = torch.zeros((NUM_SYNERGIES, 138), dtype=torch.float32)
        else:
            bsyn = basis_syn.detach().clone().float()
        self.register_buffer('basis_syn', bsyn)
        self.trunk = _make_walk_trunk()
        self.z_head = nn.Linear(256, JOINT_DIM)
        nn.init.orthogonal_(self.z_head.weight, gain=0.01)
        nn.init.zeros_(self.z_head.bias)

        self.rec_trunk = _make_rec_trunk()
        self.rec_z_head = nn.Linear(256, REC_DIM)
        nn.init.zeros_(self.rec_z_head.weight)
        nn.init.zeros_(self.rec_z_head.bias)
        self.rec_log_std = nn.Parameter(initial_joint63_rec_std().log())

    def rec_parameters(self) -> list[nn.Parameter]:
        return list(self.rec_trunk.parameters()) + list(self.rec_z_head.parameters()) + [self.rec_log_std]

    @torch.no_grad()
    def set_synergy_basis(self, basis_syn: torch.Tensor) -> None:
        self.basis_syn.copy_(basis_syn.to(self.basis_syn.device, dtype=torch.float32))

    def walk_u_from_feat(self, feat_409: torch.Tensor) -> torch.Tensor:
        if any(p.requires_grad for p in self.trunk.parameters()):
            mz_w = self.z_head(self.trunk(feat_409)).clamp(-12.0, 12.0)
        else:
            with torch.no_grad():
                mz_w = self.z_head(self.trunk(feat_409)).clamp(-12.0, 12.0)
        return (self.u_mean + mz_w @ self.basis_q.T).clamp(-1.6, 1.8)

    def rec_dist_params_from_feat(self, feat_409: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mz_r = self.rec_z_head(self.rec_trunk(feat_409)).clamp(-8.0, 8.0)
        ls_r = self.rec_log_std.clamp(REC_LOG_STD_MIN, REC_LOG_STD_MAX).expand_as(mz_r)
        return mz_r, ls_r

    def compose_u(self, u_walk: torch.Tensor, z_33: torch.Tensor, is_rec: torch.Tensor) -> torch.Tensor:
        z_syn = z_33[..., :NUM_SYNERGIES]
        a_leg = torch.sigmoid(z_33[..., NUM_SYNERGIES:NUM_SYNERGIES + 1] + BRAKE_BIAS)
        a_up = torch.sigmoid(z_33[..., NUM_SYNERGIES + 1:NUM_SYNERGIES + 2] + BRAKE_BIAS)
        alpha = torch.cat(
            (a_leg.expand(*u_walk.shape[:-1], 44), a_up.expand(*u_walk.shape[:-1], 94)),
            dim=-1,
        )
        u_rec = ((1.0 - alpha) * u_walk + alpha * self.u_mean + z_syn @ self.basis_syn).clamp(-1.8, 2.0)
        return torch.where(is_rec.unsqueeze(-1), u_rec, u_walk)

    def project_u(self, z_63: torch.Tensor) -> torch.Tensor:
        return (self.u_mean + z_63 @ self.basis_q.T).clamp(-1.8, 2.0)

    def project_action(self, z_63: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.project_u(z_63))

    def forward(
        self,
        feat_409: torch.Tensor,
        is_rec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        u_walk = self.walk_u_from_feat(feat_409)
        if is_rec is None:
            return u_walk
        mz_r, _ = self.rec_dist_params_from_feat(feat_409)
        return self.compose_u(u_walk, mz_r, is_rec)


class Joint63Critic(nn.Module):
    """Stateless 238-D compact skeletal critic matching batched_collector's bootstrap contract."""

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


def step_joint63_hold(
    is_rec: torch.Tensor,
    hold_rem: torch.Tensor,
    held_z: torch.Tensor,
    mz: torch.Tensor,
    ls: torch.Tensor | None = None,
    hold_ticks: int = 2,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dual-regime decision hold: zero residual on calm (~is_rec), held 33-D residual on recovery."""
    is_dec_rec = is_rec & (hold_rem <= 0.5)
    if deterministic:
        z_cand = mz
        lp_cand = torch.zeros_like(hold_rem)
    else:
        assert ls is not None
        z_cand = mz + torch.exp(ls) * torch.randn_like(mz)
        lp_cand = diag_log_prob(mz, ls, z_cand)

    z_rec = torch.where(is_dec_rec.unsqueeze(-1), z_cand, held_z)
    z_use = torch.where(is_rec.unsqueeze(-1), z_rec, torch.zeros_like(mz))
    lp = torch.where(is_dec_rec, lp_cand, torch.zeros_like(lp_cand))

    rem_after_dec = torch.full_like(hold_rem, float(max(0, hold_ticks - 1)))
    rem_dec = (hold_rem - 1.0).clamp_min(0.0)
    next_hold_rem = torch.where(
        is_rec,
        torch.where(is_dec_rec, rem_after_dec, rem_dec),
        torch.zeros_like(hold_rem),
    )
    next_held_z = z_use.detach()
    return z_use, is_dec_rec, lp, next_hold_rem, next_held_z


def _calm_anchor_loss(
    teacher: Joint63Teacher,
    calm_feat: torch.Tensor,
    calm_ztarg: torch.Tensor,
    batch_size: int = 512,
) -> torch.Tensor:
    idx = torch.randint(0, len(calm_feat), (min(batch_size, len(calm_feat)),), device=calm_feat.device)
    fb = calm_feat[idx].float()
    zb = calm_ztarg[idx].float()
    mz = teacher.z_head(teacher.trunk(fb)).clamp(-12.0, 12.0)
    z_mse = 0.5 * (mz - zb).square().mean()
    c_pred = torch.sigmoid(5.0 * (torch.tanh(teacher.project_u(mz)) - 0.5))
    c_targ = torch.sigmoid(5.0 * (torch.tanh(teacher.project_u(zb)) - 0.5))
    c_mse = 1.5 * (c_pred - c_targ).square().mean()
    return z_mse + c_mse


def joint63_ppo_update(
    teacher: Joint63Teacher,
    popt: torch.optim.Optimizer,
    feat_409: torch.Tensor,
    z_33: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    is_dec_rec: torch.Tensor,
    *,
    calm_feat: torch.Tensor | None = None,
    calm_ztarg: torch.Tensor | None = None,
    calm_anchor_w: float = 0.0,
    calm_batch: int = 512,
    epochs: int = 4,
    minibatch: int = 512,
    clip: float = 0.20,
    target_kl: float = 0.06,
    lr_mult: float = 1.0,
    base_lr: float = 3.0e-4,
    z_reg: float = 1e-4,
    heartbeat=None,
) -> dict[str, float]:
    """33-D Diagonal Gaussian PPO strictly on the unfrozen recovery residual+brake policy."""
    dec_mask = is_dec_rec.reshape(-1)
    dec_frac = float(dec_mask.float().mean()) if len(dec_mask) else 0.0
    dec_idx = torch.nonzero(dec_mask).flatten()
    n_dec = int(len(dec_idx))
    if n_dec < 32:
        return dict(
            actor_steps=0, kl=0.0, pl=0.0, clipfrac=0.0, reverted=0,
            lr_mult=lr_mult, z_std=0.0, z_maxabs=0.0, dec_frac=dec_frac, calm_anc_loss=0.0,
            brake_leg_mean=0.0, brake_up_mean=0.0,
        )

    dev = feat_409.device
    feat_d = feat_409.detach()[dec_idx]
    z_d = z_33.detach()[dec_idx]
    old_lp_d = old_lp.detach()[dec_idx]
    adv_d = adv.detach()[dec_idx]
    nadv = (adv_d - adv_d.mean()) / (adv_d.std() + 1e-8)

    kl_n = min(4096, n_dec)
    kl_idx = torch.randperm(n_dec, device=dev)[:kl_n]
    with torch.no_grad():
        m_old, ls_old = teacher.rec_dist_params_from_feat(feat_d[kl_idx])
        ls_old = ls_old.detach()

    params = teacher.rec_parameters()
    for g_ in popt.param_groups:
        g_['lr'] = base_lr * lr_mult

    pl_sum, clip_sum, kl_sum, anc_sum = 0.0, 0.0, 0.0, 0.0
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
            mz, ls = teacher.rec_dist_params_from_feat(feat_d[idx])
            lp = diag_log_prob(mz, ls, z_d[idx])
            ratio = (lp - old_lp_d[idx]).clamp(-10.0, 10.0).exp()
            surr = torch.min(ratio * nadv[idx], ratio.clamp(1.0 - clip, 1.0 + clip) * nadv[idx]).mean()
            loss = -surr + z_reg * mz.square().mean()
            if calm_anchor_w > 0.0 and calm_feat is not None and calm_ztarg is not None and len(calm_feat) > 0:
                anc_l = _calm_anchor_loss(teacher, calm_feat, calm_ztarg, batch_size=calm_batch)
                loss = loss + calm_anchor_w * anc_l
                anc_sum += float(anc_l.detach())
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
            m_new, ls_new = teacher.rec_dist_params_from_feat(feat_d[kl_idx])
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
        mz_k, _ = teacher.rec_dist_params_from_feat(feat_d[kl_idx])
        z_std = float(mz_k.std())
        z_maxabs = float(mz_k.abs().max())
        brake_leg_mean = float(torch.sigmoid(mz_k[:, NUM_SYNERGIES] + BRAKE_BIAS).mean())
        brake_up_mean = float(torch.sigmoid(mz_k[:, NUM_SYNERGIES + 1] + BRAKE_BIAS).mean())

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
        calm_anc_loss=anc_sum / denom,
        brake_leg_mean=brake_leg_mean,
        brake_up_mean=brake_up_mean,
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

    best_j = load_graph_student(a.init, arithmetic=arith).to(dev).eval()
    for q in best_j.parameters():
        q.requires_grad_(False)
    if getattr(best_j, 'temporal_mode', None) != 'causal_delta_v1':
        raise ValueError('Joint63 teacher expects causal_delta_v1 best_j init')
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

    basis31_cpu = build_moment_arm_basis(model, gi, states_list=pose_states)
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
    sched_mode = ['basis']  # 'basis' -> 'dagger' -> 'calm_gate' -> 'ppo'

    def make_world_schedule(i: int, init_stagger: int | None = None):
        world_focus_mixed[i] = False
        mode = sched_mode[0]
        if mode == 'basis':
            cond = 'calm' if rng.random() < 0.50 else 'wind'
            tc = training_case(rng, cond)
            force, bodies = make_schedule(tc)
            off = 0
            hz = a.horizon
            staggered[i] = False
        elif mode == 'calm_gate':
            cond = 'calm'
            tc = training_case(rng, 'calm')
            force, bodies = make_schedule(tc)
            off = 0
            hz = a.horizon
            staggered[i] = False
        elif mode == 'dagger':
            cond = str(rng.choice(('calm', 'wind', 'back', 'lateral'), p=(0.35, 0.25, 0.20, 0.20)))
            tc = training_case(rng, cond)
            force, bodies = make_schedule(tc)
            if init_stagger is not None and init_stagger > 0:
                off = int(init_stagger)
                hz = max(64, a.horizon - off)
                staggered[i] = True
            else:
                off = 0
                hz = a.horizon
                staggered[i] = False
        else:
            sc = float(cur_mixed_scale[0])
            cond = str(rng.choice(V3_CONDITIONS, p=mix_ppo))
            if init_stagger is not None and init_stagger > 0:
                tc = training_case(rng, 'mixed' if cond == 'heavy' else cond)
                force, bodies = make_schedule(tc)
                off = int(init_stagger)
                hz = max(64, a.horizon - off)
                staggered[i] = True
            elif cond == 'heavy':
                heavy_sc = min(1.05, max(0.45, sc))
                lo_h = max(0.50, heavy_sc - 0.15)
                ep_sc = float(rng.uniform(lo_h, max(lo_h, min(1.05, heavy_sc + 0.10))))
                force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
                bodies = ['thoracic1'] * len(force)
                rh = rng.random()
                t_p = int(rng.integers(8, 18))
                if rh < 0.45:
                    n_p = 1 if sc < 0.70 else int(rng.choice((1, 2)))
                    hz = 160 if n_p == 1 else 280
                    for _ in range(n_p):
                        ang = float(rng.uniform(-np.pi, np.pi))
                        dur = int(rng.integers(3, 9))
                        strength = float(rng.uniform(120.0, 320.0)) * ep_sc
                        if t_p + dur <= a.horizon:
                            force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                            bodies[t_p:t_p + dur] = ['head_neck'] * dur
                        t_p += dur + int(rng.integers(80, 140))
                elif rh < 0.80:
                    n_p = 1 if sc < 0.75 else int(rng.choice((1, 2)))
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
                lo_m = max(0.35, sc - a.scale_spread)
                ep_sc = float(rng.uniform(lo_m, max(lo_m, min(1.15, sc + a.scale_spread))))
                force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
                bodies = ['thoracic1'] * len(force)
                if sc < 0.60:
                    n_p, hz = 1, a.focus_horizon
                elif sc < 0.85:
                    if rng.random() < 0.70:
                        n_p, hz = 1, a.focus_horizon
                    else:
                        n_p, hz = 2, min(a.horizon, a.focus_horizon + 120)
                else:
                    rm_np = rng.random()
                    if rm_np < 0.35:
                        n_p, hz = 1, a.focus_horizon
                    elif rm_np < 0.75:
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
                    lo_f = max(0.35, sc - 0.15)
                    ep_sc = float(rng.uniform(lo_f, max(lo_f, min(1.05, sc + 0.15))))
                    force = force * ep_sc
                    if tc['pulses']:
                        p0 = int(tc['pulses'][0]['start_tick'])
                        lead = int(rng.integers(8, 18))
                        off = max(0, p0 - lead)
                        hz = min(a.horizon - off, 560)
                        staggered[i] = True
                    else:
                        off = 0
                        hz = a.horizon
                        staggered[i] = False
                elif cond in ('lateral', 'back') and tc['pulses'] and rng.random() < 0.85:
                    p0 = int(tc['pulses'][0]['start_tick'])
                    lead = int(rng.integers(6, 16))
                    off = max(0, p0 - lead)
                    hz = min(a.horizon - off, 180)
                    staggered[i] = True
                else:
                    off = 0
                    if cond == 'calm':
                        hz = min(a.horizon, 200)
                    elif cond == 'wind':
                        hz = min(a.horizon, 450)
                    else:
                        hz = min(a.horizon, 400)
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

    def make_priv_obs(raw):
        t_clamp = backend.ticks.clamp_max(backend.force.shape[1] - 1)
        frc = backend.force[backend.rows, t_clamp]
        imp = recent_imp_sched[backend.rows, t_clamp]
        boh = body_oh_sched[backend.rows, t_clamp]
        return torch.cat((raw, frc, imp, boh), dim=1)

    all_idx = torch.arange(n, device=dev, dtype=torch.int64)

    # ------------------------------------------------------------------
    # Stage 0a: Build or load 63-D walk basis + 31-D unit synergy basis
    # ------------------------------------------------------------------
    basis_syn_cpu = build_unit_synergy_basis(basis31_cpu)
    if a.resume_ckpt is not None:
        ck = torch.load(a.resume_ckpt, map_location='cpu', weights_only=False)
        sd_res = dict(ck['teacher_state_dict'])
        has_res33 = ('basis_syn' in sd_res and 'rec_trunk.0.weight' in sd_res and sd_res['rec_log_std'].shape == (REC_DIM,))
        bsyn_load = sd_res['basis_syn'] if has_res33 else basis_syn_cpu
        teacher = Joint63Teacher(mean_buf, scale_buf, sd_res['u_mean'].to(dev), sd_res['basis_q'].to(dev), bsyn_load.to(dev)).to(dev)
        critic = Joint63Critic(mean_buf, scale_buf).to(dev)
        if has_res33:
            teacher.load_state_dict(sd_res)
        else:
            sd_walk = {k: v for k, v in sd_res.items() if k in ('mean', 'scale', 'u_mean', 'basis_q') or k.startswith('trunk.') or k.startswith('z_head.')}
            teacher.load_state_dict(sd_walk, strict=False)
            teacher.set_synergy_basis(basis_syn_cpu.to(dev))
            print(json.dumps(dict(
                stage='res33_init',
                arm_leg_norm=round(float(teacher.basis_syn[21:31, :44].norm()), 6),
                syn_row_norm=round(float(teacher.basis_syn.norm(dim=1).mean()), 4),
                wall=round(time.monotonic() - started, 1),
            )), flush=True)
        if 'critic_state_dict' in ck:
            critic.load_state_dict(ck['critic_state_dict'])
        if a.reset_std:
            with torch.no_grad():
                teacher.rec_log_std.data.copy_(initial_joint63_rec_std(dev).log())
    else:
        backend.needs_reset.fill_(True)
        raw = backend.reset(all_idx)
        mem_j = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)
        u_samples = []
        for _ in range(100):
            with torch.no_grad():
                d_feat, next_mem = causal_delta_step(best_j.normalize(raw), mem_j)
                u_base = pre_tanh(best_j, raw, temporal=d_feat)
            u_samples.append(u_base.cpu())
            obs_next, _, term, trunc = backend.step(torch.tanh(u_base)[:, gi])
            done_idx = torch.nonzero(term | trunc).flatten()
            if len(done_idx):
                next_mem[done_idx] = 0.0
                backend.reset(done_idx)
                raw = backend.observation
            else:
                raw = obs_next
            mem_j = next_mem
        u_cat = torch.cat(u_samples, dim=0)
        u_mean_cpu, basis_q_cpu = build_joint63_basis(u_cat, basis31_cpu)
        del u_samples, u_cat
        teacher = Joint63Teacher(mean_buf, scale_buf, u_mean_cpu.to(dev), basis_q_cpu.to(dev), basis_syn_cpu.to(dev)).to(dev)
        critic = Joint63Critic(mean_buf, scale_buf).to(dev)

    # ------------------------------------------------------------------
    # Stage 0b: On-Policy DAgger Warm-Start + Hard 30s Calm Gate
    # ------------------------------------------------------------------
    sched_mode[0] = 'dagger'
    dag_opt = torch.optim.AdamW(list(teacher.trunk.parameters()) + list(teacher.z_head.parameters()), lr=1e-3, weight_decay=1e-4)
    buf_feat, buf_ztarg, buf_rec = [], [], []
    q_dev = teacher.basis_q
    u_mean_dev = teacher.u_mean

    def run_dagger_round(beta: float, ticks: int, opt_steps: int, r_idx: int):
        backend.needs_reset.fill_(True)
        raw = backend.reset(all_idx)
        mj = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)
        ema_sk = torch.zeros((n, SKEL_DIM), device=dev, dtype=torch.float32)
        ema_vl = torch.zeros((n,), device=dev, dtype=torch.float32)

        teacher.eval()
        for _ in range(ticks):
            obs_2314 = make_priv_obs(raw)
            is_rec = is_recovery_state_v3(obs_2314)
            with torch.no_grad():
                df, nxt_mj = causal_delta_step(best_j.normalize(raw), mj)
                ub = pre_tanh(best_j, raw, temporal=df)
                z_targ = (ub.clamp(-1.6, 1.8) - u_mean_dev.unsqueeze(0)) @ q_dev
                f409, nxt_ema, nxt_vl = compute_skeletal_ema_step(
                    obs_2314, mean_buf, scale_buf, ema_sk, ema_vl,
                )
                mz = teacher.z_head(teacher.trunk(f409)).clamp(-12.0, 12.0)
                u_stu = teacher.project_u(mz)
                u_exec = beta * ub + (1.0 - beta) * u_stu
            buf_feat.append(f409.half().cpu())
            buf_ztarg.append(z_targ.half().cpu())
            buf_rec.append(is_rec.cpu())

            obs_next, _, term, trunc = backend.step(torch.tanh(u_exec)[:, gi])
            done_idx = torch.nonzero(term | trunc).flatten()
            if len(done_idx):
                nxt_mj[done_idx] = 0.0
                nxt_ema[done_idx] = 0.0
                nxt_vl[done_idx] = 0.0
                backend.reset(done_idx)
                raw = backend.observation
            else:
                raw = obs_next
            mj, ema_sk, ema_vl = nxt_mj, nxt_ema, nxt_vl
            if heartbeat is not None:
                heartbeat.beat()

        # Cap replay buffer to ~350k most-recent frames
        max_chunks = max(1, 350_000 // n)
        if len(buf_feat) > max_chunks:
            del buf_feat[:len(buf_feat) - max_chunks]
            del buf_ztarg[:len(buf_ztarg) - max_chunks]
            del buf_rec[:len(buf_rec) - max_chunks]

        if opt_steps > 0:
            all_f = torch.cat(buf_feat, dim=0).to(dev)
            all_z = torch.cat(buf_ztarg, dim=0).to(dev)
            teacher.train()
            last_l = 0.0
            for _ in range(opt_steps):
                b_idx = torch.randint(0, len(all_f), (min(1024, len(all_f)),), device=dev)
                fb = all_f[b_idx].float()
                zb = all_z[b_idx].float()
                mz = teacher.z_head(teacher.trunk(fb)).clamp(-12.0, 12.0)
                c_pred = torch.sigmoid(5.0 * (torch.tanh(teacher.project_u(mz)) - 0.5))
                c_targ = torch.sigmoid(5.0 * (torch.tanh(teacher.project_u(zb)) - 0.5))
                loss = 0.5 * (mz - zb).square().mean() + 2.0 * (c_pred - c_targ).square().mean()
                dag_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(teacher.trunk.parameters()) + list(teacher.z_head.parameters()), 1.0)
                dag_opt.step()
                last_l = float(loss.detach())
                if heartbeat is not None:
                    heartbeat.beat()
            del all_f, all_z
            print(json.dumps(dict(
                stage='dagger', round=r_idx, beta=beta, buf_rows=sum(len(x) for x in buf_feat),
                loss=round(last_l, 5), wall=round(time.monotonic() - started, 1),
            )), flush=True)
        else:
            print(json.dumps(dict(
                stage='calm_anchor_harvest', buf_rows=sum(len(x) for x in buf_feat),
                wall=round(time.monotonic() - started, 1),
            )), flush=True)

    def eval_calm_30s(deterministic: bool, n_check: int = 64) -> int:
        prev_mode = sched_mode[0]
        sched_mode[0] = 'calm_gate'
        backend.needs_reset.fill_(True)
        raw_c = backend.reset(all_idx)
        ema_sk = torch.zeros((n, SKEL_DIM), device=dev, dtype=torch.float32)
        ema_vl = torch.zeros((n,), device=dev, dtype=torch.float32)
        hold_rem = torch.zeros((n,), device=dev, dtype=torch.float32)
        held_z = torch.zeros((n, REC_DIM), device=dev, dtype=torch.float32)
        fell = torch.zeros((n,), dtype=torch.bool, device=dev)
        teacher.eval()
        with torch.no_grad():
            for _ in range(a.horizon):
                obs_2314 = make_priv_obs(raw_c)
                is_rec = is_recovery_state_v3(obs_2314)
                f409, nxt_ema, nxt_vl = compute_skeletal_ema_step(
                    obs_2314, mean_buf, scale_buf, ema_sk, ema_vl,
                )
                u_walk = teacher.walk_u_from_feat(f409)
                mz_r, ls_r = teacher.rec_dist_params_from_feat(f409)
                z_use, _, _, nxt_rem, nxt_hz = step_joint63_hold(
                    is_rec, hold_rem, held_z, mz_r, ls_r, hold_ticks=a.hold_ticks, deterministic=deterministic,
                )
                act_exec = torch.tanh(teacher.compose_u(u_walk, z_use, is_rec))[:, gi]
                obs_next, _, term, trunc = backend.step(act_exec)
                fell |= term
                done_idx = torch.nonzero(term | trunc).flatten()
                if len(done_idx):
                    nxt_ema[done_idx] = 0.0
                    nxt_vl[done_idx] = 0.0
                    nxt_rem[done_idx] = 0.0
                    nxt_hz[done_idx] = 0.0
                    backend.reset(done_idx)
                    raw_c = backend.observation
                else:
                    raw_c = obs_next
                ema_sk, ema_vl, hold_rem, held_z = nxt_ema, nxt_vl, nxt_rem, nxt_hz
                if heartbeat is not None:
                    heartbeat.beat()
        sched_mode[0] = prev_mode
        return int((~fell[:n_check]).sum())

    if a.resume_ckpt is None:
        for r_i, (beta, steps_opt) in enumerate(((1.0, 800), (0.5, 500), (0.2, 500), (0.0, 500))):
            run_dagger_round(beta, 180, steps_opt, r_i)
        det_30 = eval_calm_30s(deterministic=True, n_check=min(64, n))
        if det_30 < min(56, n):
            run_dagger_round(0.0, 180, 800, 4)
            det_30 = eval_calm_30s(deterministic=True, n_check=min(64, n))
        stoch_30 = eval_calm_30s(deterministic=False, n_check=min(64, n))
        print(json.dumps(dict(
            stage='calm_gate', stage0_det_calm_30s=det_30, stage0_stoch_calm_30s=stoch_30,
            out_of=min(64, n), wall=round(time.monotonic() - started, 1),
        )), flush=True)

    if a.calm_anchor_w > 0.0:
        if a.resume_ckpt is not None:
            sched_mode[0] = 'basis'
            run_dagger_round(1.0, 120, 0, 0)
        all_f_cpu = torch.cat(buf_feat, dim=0)
        all_z_cpu = torch.cat(buf_ztarg, dim=0)
        all_r_cpu = torch.cat(buf_rec, dim=0)
        calm_idx = torch.nonzero(~all_r_cpu, as_tuple=False).flatten()
        if len(calm_idx) > 32768:
            calm_idx = calm_idx[torch.randperm(len(calm_idx))[:32768]]
        calm_feat = all_f_cpu[calm_idx].to(dev)
        calm_ztarg = all_z_cpu[calm_idx].to(dev)
        del all_f_cpu, all_z_cpu, all_r_cpu
    else:
        calm_feat = calm_ztarg = None
    del buf_feat, buf_ztarg, buf_rec, dag_opt

    # Save Stage 0 / init checkpoint & free best_j completely from GPU!
    init_tag = 'teacher-init.pt' if a.resume_ckpt is not None else 'teacher-dagger.pt'
    torch.save(dict(
        teacher_state_dict={k: v.detach().cpu() for k, v in teacher.state_dict().items()},
        critic_state_dict={k: v.detach().cpu() for k, v in critic.state_dict().items()},
        group_index=gi.detach().cpu(),
        hold_ticks=int(a.hold_ticks),
        iteration=0,
        steps=0,
        mixed_scale=round(float(cur_mixed_scale[0]), 4),
        config={k: str(v) for k, v in vars(a).items()},
    ), a.out / init_tag, _use_new_zipfile_serialization=False)

    del best_j
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 1: Unfrozen 63-D Whole-Body PPO
    # ------------------------------------------------------------------
    sched_mode[0] = 'ppo'
    finished = []
    extra_fall_pen = float(a.fall_penalty - 10.0)
    floor_z = float(first.geom_xpos[model.geom('floor').id, 2])
    toes_r_id, calcn_r_id = body_id['toes_r'], body_id['calcn_r']
    toes_l_id, calcn_l_id = body_id['toes_l'], body_id['calcn_l']
    hand_r_id, hand_l_id = body_id['proximal_row_r'], body_id['proximal_row_l']
    pelv_id = body_id['pelvis']
    xpos_live = wp.to_torch(wd.xpos)

    prev_speed_err = torch.zeros((n,), device=dev, dtype=torch.float32)
    prev_yaw_err = torch.zeros((n,), device=dev, dtype=torch.float32)
    prev_tilt_err = torch.zeros((n,), device=dev, dtype=torch.float32)
    prev_dist_cap = torch.zeros((n,), device=dev, dtype=torch.float32)
    prev_toes_r = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_toes_l = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_hand_r = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_hand_l = torch.zeros((n, 3), device=dev, dtype=torch.float32)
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
            act_exec = torch.tanh(u)[:, gi]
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
            if done:
                for i in done:
                    finished.append((world_kind[i], bool(term[i]), staggered[i], world_focus_mixed[i]))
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

    for p in teacher.trunk.parameters():
        p.requires_grad_(False)
    for p in teacher.z_head.parameters():
        p.requires_grad_(False)
    popt = torch.optim.Adam(teacher.rec_parameters(), lr=a.lr)
    copt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    (a.out / 'config.json').write_text(json.dumps(
        dict({k: str(v) for k, v in vars(a).items()}, versions=versions),
        indent=2,
    ))

    rollout_feat, rollout_z, rollout_is_dec, rollout_is_rec = [], [], [], []
    # Memory layout: [ema_skel(171), ema_valid(1), hold_rem(1), held_z(33)]
    MEM_WIDTH = SKEL_DIM + 2 + REC_DIM

    def act(obs, memory=None):
        with torch.no_grad():
            ema_sk = memory[:, :SKEL_DIM]
            ema_vl = memory[:, SKEL_DIM]
            hold_rem = memory[:, SKEL_DIM + 1]
            held_z = memory[:, SKEL_DIM + 2:]

            is_rec = is_recovery_state_v3(obs)
            f409, nxt_ema, nxt_vl = compute_skeletal_ema_step(
                obs, mean_buf, scale_buf, ema_sk, ema_vl,
            )
            u_walk = teacher.walk_u_from_feat(f409)
            mz_r, ls_r = teacher.rec_dist_params_from_feat(f409)
            z_use, is_dec_rec, lp, nxt_rem, nxt_hz = step_joint63_hold(
                is_rec, hold_rem, held_z, mz_r, ls_r, hold_ticks=a.hold_ticks, deterministic=False,
            )
            u_out = teacher.compose_u(u_walk, z_use, is_rec)
            v = critic(obs)
            nxt_mem = torch.cat((nxt_ema, nxt_vl.unsqueeze(-1), nxt_rem.unsqueeze(-1), nxt_hz), dim=1)
            rollout_feat.append(f409.detach())
            rollout_z.append(z_use.detach())
            rollout_is_dec.append(is_dec_rec.detach())
            rollout_is_rec.append(is_rec.detach())
        return PolicyOutput(u_out, lp, v, memory=nxt_mem)

    def value_fn(obs):
        with torch.no_grad():
            return critic(obs)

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
    calm_win_n, calm_win_surv = 0, 0
    wind_win_n, wind_win_surv = 0, 0
    last_mf_rate = None
    last_heavy_rate = None
    last_calm_rate = 1.0
    last_wind_rate = None
    cur_calm_w = float(a.calm_anchor_w)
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
            rollout_feat.clear()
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
            feat_flat = torch.stack(rollout_feat, dim=0).reshape(-1, COMPACT_TEMP_DIM)
            z_flat = torch.stack(rollout_z, dim=0).reshape(-1, REC_DIM)
            dec_flat = torch.stack(rollout_is_dec, dim=0).reshape(-1)
            rec_flat = torch.stack(rollout_is_rec, dim=0).reshape(-1)
            rollout_feat.clear()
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
                dec_frac=float(dec_flat.float().mean()), calm_anc_loss=0.0,
                brake_leg_mean=0.0, brake_up_mean=0.0,
            )
            if it >= a.critic_warmup:
                act_stats = joint63_ppo_update(
                    teacher, popt, feat_flat, z_flat, old_lp, adv, dec_flat,
                    calm_feat=calm_feat, calm_ztarg=calm_ztarg, calm_anchor_w=cur_calm_w,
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

            calm_win_n += by['calm']['n']
            calm_win_surv += by['calm']['survived']
            if calm_win_n >= 8:
                last_calm_rate = round(calm_win_surv / calm_win_n, 4)
                if a.calm_anchor_w > 0.0:
                    cur_calm_w = 1.50 if last_calm_rate < 0.90 else float(a.calm_anchor_w)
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
                std_vec = torch.exp(teacher.rec_log_std.clamp(REC_LOG_STD_MIN, REC_LOG_STD_MAX))
                std_leg = round(float(std_vec[0:12].mean()), 4)
                std_trunk = round(float(std_vec[12:18].mean()), 4)
                std_arm = round(float(std_vec[21:31].mean()), 4)
                std_brake = round(float(std_vec[31:33].mean()), 4)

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
                calm_rate=last_calm_rate,
                wind_rate=last_wind_rate,
                calm_w=cur_calm_w,
                z_std=round(act_stats['z_std'], 4),
                z_maxabs=round(act_stats['z_maxabs'], 4),
                std_leg=std_leg,
                std_trunk=std_trunk,
                std_arm=std_arm,
                std_brake=std_brake,
                brake_leg_mean=round(act_stats['brake_leg_mean'], 4),
                brake_up_mean=round(act_stats['brake_up_mean'], 4),
                hand_span_mean=(None if not rollout_span_vals else round(float(np.mean(rollout_span_vals)), 3)),
                back_foot_x_mean=(None if not rollout_footx_vals else round(float(np.mean(rollout_footx_vals)), 3)),
                vl=round(vl_sum / max(1, c_cnt), 5),
                pl=round(act_stats['pl'], 5),
                kl=round(act_stats['kl'], 5),
                clipfrac=round(act_stats['clipfrac'], 5),
                calm_anc_loss=round(act_stats['calm_anc_loss'], 5),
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


def _run_batched_joint63_eval(
    teacher: Joint63Teacher,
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
):
    from human_fly.common_evaluation import DT, HORIZON, failure_outcome, should_continue

    sims = [StandaloneCaseSim(model, key_ids, states, command, body_id, c) for c in cases_list]
    n = len(sims)
    rec_ticks = [0] * n
    ema_sk = torch.zeros((n, SKEL_DIM), device=dev, dtype=torch.float32)
    ema_vl = torch.zeros((n,), device=dev, dtype=torch.float32)
    hold_rem = torch.zeros((n,), device=dev, dtype=torch.float32)
    held_z = torch.zeros((n, REC_DIM), device=dev, dtype=torch.float32)
    mean_b = teacher.mean
    scale_b = teacher.scale
    active = list(range(n))

    with torch.inference_mode():
        while active:
            obs_batch = np.stack(list(pool.map(lambda s: s.priv_obs_2314(), [sims[i] for i in active])))
            obs_t = torch.from_numpy(obs_batch).to(dev)
            is_rec = is_recovery_state_v3(obs_t)
            f409, nxt_ema, nxt_vl = compute_skeletal_ema_step(
                obs_t, mean_b, scale_b, ema_sk[active], ema_vl[active],
            )
            ema_sk[active] = nxt_ema
            ema_vl[active] = nxt_vl
            u_walk = teacher.walk_u_from_feat(f409)
            mz_r, _ = teacher.rec_dist_params_from_feat(f409)
            z_use, _, _, nxt_rem, nxt_hz = step_joint63_hold(
                is_rec, hold_rem[active], held_z[active], mz_r, hold_ticks=hold_ticks, deterministic=True,
            )
            hold_rem[active] = nxt_rem
            held_z[active] = nxt_hz
            act_all = torch.tanh(teacher.compose_u(u_walk, z_use, is_rec))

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


def _load_joint63_teacher_ckpt(ck_path: Path, dev: torch.device, default_hold: int):
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    sd = ck['teacher_state_dict']
    ht = int(ck.get('hold_ticks', default_hold))
    gi = ck['group_index'].to(dev)
    bsyn = sd.get('basis_syn')
    teacher = Joint63Teacher(sd['mean'], sd['scale'], sd['u_mean'], sd['basis_q'], bsyn).to(dev).eval()
    if 'basis_syn' in sd and 'rec_trunk.0.weight' in sd and sd['rec_log_std'].shape == (REC_DIM,):
        teacher.load_state_dict(sd)
    else:
        sd_walk = {k: v for k, v in sd.items() if k in ('mean', 'scale', 'u_mean', 'basis_q') or k.startswith('trunk.') or k.startswith('z_head.')}
        teacher.load_state_dict(sd_walk, strict=False)
    return ck, teacher, gi, ht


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
            ck, teacher, gi, ht = _load_joint63_teacher_ckpt(ck_path, dev, a.hold_ticks)

            t0 = time.monotonic()
            rows = _run_batched_joint63_eval(
                teacher, gi, model, key_ids, states, command, body_id, cases, pool, dev, ht,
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
            _, teacher, gi, ht = _load_joint63_teacher_ckpt(best_ckpt_for_showcase, dev, a.hold_ticks)
            sh_cases = _build_heavy_showcase_cases(calm_cases)
            sh_rows = _run_batched_joint63_eval(
                teacher, gi, model, key_ids, states, command, body_id, sh_cases, pool, dev, ht,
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
    p.add_argument('--reset-std', action='store_true')
    p.add_argument('--templates-npz', type=Path, default=None)
    p.add_argument('--templates', type=int, default=64)
    p.add_argument('--out', type=Path)
    p.add_argument('--worlds', type=int, default=512)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--horizon', type=int, default=1500)
    p.add_argument('--hold-ticks', type=int, default=2)
    p.add_argument('--z-reg', type=float, default=1e-4)
    p.add_argument('--calm-anchor-w', type=float, default=0.0)
    p.add_argument('--focus-horizon', type=int, default=160)
    p.add_argument('--mix-v3', default='calm:0.02,wind:0.08,lateral:0.10,back:0.12,mixed:0.50,heavy:0.18')
    p.add_argument('--iterations', type=int, default=240)
    p.add_argument('--seconds', type=float, default=2400.0)
    p.add_argument('--deadline', type=float, default=float('inf'))
    p.add_argument('--critic-warmup', type=int, default=6)
    p.add_argument('--lr', type=float, default=3.0e-4)
    p.add_argument('--critic-lr', type=float, default=5e-4)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=512)
    p.add_argument('--target-kl', type=float, default=0.06)
    p.add_argument('--clip', type=float, default=0.20)
    p.add_argument('--gamma', type=float, default=0.995)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--mixed-scale-start', type=float, default=0.35)
    p.add_argument('--mixed-scale-end', type=float, default=1.15)
    p.add_argument('--scale-spread', type=float, default=0.20)
    p.add_argument('--curriculum-up', type=float, default=0.65)
    p.add_argument('--curriculum-down', type=float, default=0.25)
    p.add_argument('--curriculum-step', type=float, default=0.10)
    p.add_argument('--alive-bonus', type=float, default=0.50)
    p.add_argument('--fall-penalty', type=float, default=60.0)
    p.add_argument('--brake-bonus', type=float, default=0.35)
    p.add_argument('--cap-step-bonus', type=float, default=0.80)
    p.add_argument('--back-step-bonus', type=float, default=1.10)
    p.add_argument('--crossover-bonus', type=float, default=0.90)
    p.add_argument('--yaw-bonus', type=float, default=0.60)
    p.add_argument('--tilt-arrest-bonus', type=float, default=0.40)
    p.add_argument('--arm-react-bonus', type=float, default=1.00)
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
        if any(x is None for x in (a.teacher_ckpt, a.cases_json, a.selection_report, a.init_states_npz, a.out_json)):
            raise ValueError('eval-v2 requires --teacher-ckpt, --cases-json, --selection-report, --init-states-npz, --out-json')
        _eval_v2_main(a)


if __name__ == '__main__':
    main()
