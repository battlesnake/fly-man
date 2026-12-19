"""Standalone Unconstrained Privileged MLP Teacher (Per-Tick Diagonal PPO + Heavy/Head Impacts).

Eliminates frozen best_j interference and 552-D block-KL friction:
- Warm-started on the fly (~20 s on L4) via GPU BC from best_j, then 100% unconstrained.
- Zero-lag privileged inputs: 2304 raw + 3 force + 3 rolling 0.5 s impulse
  + 4 body one-hot ([thoracic1, humerus_l, humerus_r, head_neck]) + 24 biomech features = 2338-D.
- Standard per-tick Diagonal Gaussian PPO with learnable per-group log_std and exact analytical KL.
- Heavy-impact & head-punch training condition (`heavy`) alongside v2 `mixed`/`back`/`lateral`/`calm`/`wind`.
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.train_standalone_teacher', *sys.argv[1:]], _env)

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch
from torch import nn

TWO_PI_LOG = math.log(2.0 * math.pi)
CALM_LOG_STD = math.log(0.08)
PRIV_OBS_RAW_DIM = 2314
PRIV_FEAT_DIM = 2338
V3_CONDITIONS = ('calm', 'wind', 'lateral', 'back', 'mixed', 'heavy')

SHOULDER_ARM_SCAP_IDX = (
    list(range(44, 59))
    + list(range(67, 82))
    + [102, 103, 104, 107, 110, 126, 127, 128, 131, 134]
)
TRUNK_CORE_IDX = list(range(90, 99)) + list(range(114, 123))
NECK_IDX = [99, 100, 101, 105, 106, 108, 109, 111, 123, 124, 125, 129, 130, 132, 133, 135]


def is_recovery_state_v3(obs_2314: torch.Tensor) -> torch.Tensor:
    """Tightened recovery gate yielding ~0 false triggers on calm walking."""
    raw = obs_2314[..., :2304]
    frc = obs_2314[..., 2304:2307]
    imp = obs_2314[..., 2307:2310]

    f_mag = torch.linalg.vector_norm(frc[..., :2], dim=-1)
    imp_mag = torch.linalg.vector_norm(imp[..., :2], dim=-1)

    hn = torch.hypot(raw[..., 1], raw[..., 3]).clamp_min(1e-6)
    c = raw[..., 1] / hn
    s = raw[..., 3] / hn

    vx = raw[..., 86]
    vy_w = raw[..., 87]
    v_fwd = c * vx + s * vy_w
    vy = -s * vx + c * vy_w
    v_err = torch.hypot(vx - raw[..., 2301], vy_w - raw[..., 2302])

    return (
        (f_mag >= 12.0)
        | (imp_mag >= 3.5)
        | (v_fwd < 0.56)
        | (vy.abs() > 0.68)
        | (raw[..., 6] < 0.92)
        | (s.abs() > 0.28)
        | (raw[..., 91].abs() > 2.00)
        | (v_err > 0.72)
    )


def parse_mix_v3(spec: str) -> list[float]:
    weights = {c: 0.0 for c in V3_CONDITIONS}
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(':', 1)
        k = k.strip()
        if k not in weights:
            raise ValueError(f'Unknown condition {k!r} in --mix-v3 (expected subset of {V3_CONDITIONS})')
        weights[k] = float(v)
    probs = [weights[c] for c in V3_CONDITIONS]
    tot = sum(probs)
    if tot <= 0.0:
        raise ValueError('--mix-v3 total weight must be > 0')
    return [w / tot for w in probs]


def compute_priv_features_v3(obs_2314: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Extract normalized 2338-D privileged feature vector from 2314-D raw obs + force + impulse + 4-body one-hot."""
    raw = obs_2314[..., :2304]
    frc = obs_2314[..., 2304:2307]
    imp = obs_2314[..., 2307:2310]
    body_oh = obs_2314[..., 2310:2314]

    norm_phys = torch.clamp((raw[..., :2289] - mean) / scale, -10.0, 10.0)
    norm_raw = torch.cat((norm_phys, raw[..., 2289:2304]), dim=-1)

    hx = raw[..., 1]
    hy = raw[..., 3]
    hn = torch.hypot(hx, hy).clamp_min(1e-6)
    c = hx / hn
    s = hy / hn
    pitch_z = raw[..., 5]
    up_z = raw[..., 6]

    vel6 = raw[..., 86:92]
    dvx = vel6[..., 0] - raw[..., 2301]
    dvy = vel6[..., 1] - raw[..., 2302]
    v_err_fwd = c * dvx + s * dvy
    v_err_lat = -s * dvx + c * dvy
    w_roll = c * vel6[..., 3] + s * vel6[..., 4]
    w_pitch = -s * vel6[..., 3] + c * vel6[..., 4]

    r_rel = raw[..., 2277:2280]
    l_rel = raw[..., 2280:2283]
    w_r = torch.sigmoid((l_rel[..., 2] - r_rel[..., 2]) / 0.018)
    sup_rel_xy = w_r.unsqueeze(-1) * r_rel[..., :2] + (1.0 - w_r).unsqueeze(-1) * l_rel[..., :2]

    xcom_over_sup = -sup_rel_xy + vel6[..., :2] / 3.132
    xcom_fwd = c * xcom_over_sup[..., 0] + s * xcom_over_sup[..., 1]
    xcom_lat = -s * xcom_over_sup[..., 0] + c * xcom_over_sup[..., 1]

    r_fwd = c * r_rel[..., 0] + s * r_rel[..., 1]
    r_lat = -s * r_rel[..., 0] + c * r_rel[..., 1]
    l_fwd = c * l_rel[..., 0] + s * l_rel[..., 1]
    l_lat = -s * l_rel[..., 0] + c * l_rel[..., 1]

    f_fwd = (c * frc[..., 0] + s * frc[..., 1]) / 100.0
    f_lat = (-s * frc[..., 0] + c * frc[..., 1]) / 100.0
    i_fwd = (c * imp[..., 0] + s * imp[..., 1]) / 50.0
    i_lat = (-s * imp[..., 0] + c * imp[..., 1]) / 50.0

    biomech = torch.stack((
        v_err_fwd, v_err_lat, vel6[..., 0], vel6[..., 2],
        w_roll, w_pitch, vel6[..., 5], pitch_z,
        1.0 - up_z, s, 1.0 - c, xcom_fwd,
        xcom_lat, r_fwd, r_lat, r_rel[..., 2],
        l_fwd, l_lat, l_rel[..., 2], 2.0 * w_r - 1.0,
        f_fwd, f_lat, i_fwd, i_lat,
    ), dim=-1)
    return torch.cat((norm_raw, frc / 100.0, imp / 50.0, body_oh, biomech), dim=-1)


def _schedule_aux_v3(force: np.ndarray, bodies: list[str], dt: float = 0.02):
    """Compute 25-tick rolling impulse (N*s), 100-tick arrest mask, and 4-way body one-hot."""
    length = len(force)
    csum = np.vstack((np.zeros((1, 3), dtype=np.float64), np.cumsum(force * dt, axis=0)))
    idx_hi = np.arange(1, length + 1)
    idx_lo = np.maximum(0, idx_hi - 25)
    rimp = (csum[idx_hi] - csum[idx_lo]).astype(np.float32)

    f_xy_mag = np.linalg.norm(force[:, :2], axis=1)
    f_active = f_xy_mag > 1.0
    body_oh = np.zeros((length, 4), dtype=np.float32)
    b_arr = np.asarray(bodies)
    body_oh[f_active & (b_arr == 'thoracic1'), 0] = 1.0
    body_oh[f_active & (b_arr == 'humerus_l'), 1] = 1.0
    body_oh[f_active & (b_arr == 'humerus_r'), 2] = 1.0
    body_oh[f_active & (b_arr == 'head_neck'), 3] = 1.0

    fmag18 = f_xy_mag > 18.0
    conv = (np.convolve(fmag18.astype(np.int32), np.ones(101, dtype=np.int32), mode='full')[:length] > 0).astype(np.float32)
    return rimp, conv, body_oh


def initial_group_std(device=None) -> torch.Tensor:
    """Anatomically scaled initial exploration std (138-D)."""
    std = torch.full((138,), 0.10, dtype=torch.float32, device=device)
    std[:44] = 0.16
    std[SHOULDER_ARM_SCAP_IDX] = 0.30
    std[TRUNK_CORE_IDX] = 0.16
    std[NECK_IDX] = 0.24
    return std


class StandalonePrivTeacher(nn.Module):
    """Unconstrained standalone privileged MLP actor over all 138 muscle groups."""

    def __init__(self, mean: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer('mean', mean.detach().clone().float())
        self.register_buffer('scale', scale.detach().clone().float())
        self.net = nn.Sequential(
            nn.Linear(PRIV_FEAT_DIM, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 138),
        )
        self.log_std = nn.Parameter(initial_group_std().log())

    def mean_u(self, obs_2314: torch.Tensor) -> torch.Tensor:
        feat = compute_priv_features_v3(obs_2314, self.mean, self.scale)
        return 3.5 * torch.tanh(self.net(feat) / 3.5)

    def dist_params(self, obs_2314: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.mean_u(obs_2314)
        ls_rec = self.log_std.clamp(-2.5, -0.35).expand_as(m)
        is_rec = is_recovery_state_v3(obs_2314).unsqueeze(-1)
        ls = torch.where(is_rec, ls_rec, m.new_full(m.shape, CALM_LOG_STD))
        return m, ls


class StandalonePrivCritic(nn.Module):
    """Privileged value network over normalized 2338-D biomechanical features."""

    def __init__(self, mean: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer('mean', mean.detach().clone().float())
        self.register_buffer('scale', scale.detach().clone().float())
        self.net = nn.Sequential(
            nn.Linear(PRIV_FEAT_DIM, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(self, obs_2314: torch.Tensor) -> torch.Tensor:
        feat = compute_priv_features_v3(obs_2314, self.mean, self.scale)
        return 100.0 * self.net(feat)[..., 0]


def diag_log_prob(mean: torch.Tensor, log_std: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return -0.5 * (((u - mean) * torch.exp(-log_std)).square() + 2.0 * log_std + TWO_PI_LOG).sum(dim=-1)


def diag_kl(m0: torch.Tensor, ls0: torch.Tensor, m1: torch.Tensor, ls1: torch.Tensor) -> torch.Tensor:
    return (ls1 - ls0 + (torch.exp(2.0 * ls0) + (m0 - m1).square()) / (2.0 * torch.exp(2.0 * ls1)) - 0.5).sum(dim=-1)


def standalone_ppo_update(
    teacher: StandalonePrivTeacher,
    popt: torch.optim.Optimizer,
    obs: torch.Tensor,
    u: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    *,
    epochs: int,
    minibatch: int,
    clip: float,
    target_kl: float,
    lr_mult: float,
    base_lr: float,
    calm_obs: torch.Tensor | None = None,
    calm_u: torch.Tensor | None = None,
    calm_anchor: float = 0.0,
    calm_batch: int = 256,
    heartbeat=None,
):
    """Standard per-tick Diagonal Gaussian PPO with exact analytical KL safeguard and calm anchor."""
    dev = obs.device
    obs = obs.detach()
    u = u.detach()
    old_lp = old_lp.detach()
    adv = adv.detach()
    is_rec = is_recovery_state_v3(obs)
    if int(is_rec.sum()) >= 32:
        obs = obs[is_rec]
        u = u[is_rec]
        old_lp = old_lp[is_rec]
        adv = adv[is_rec]
    params = list(teacher.parameters())
    m_total = len(obs)
    nadv = (adv - adv.mean()) / (adv.std() + 1e-8)

    kl_n = min(4096, m_total)
    kl_idx = torch.randperm(m_total, device=dev)[:kl_n]
    with torch.no_grad():
        m_old, ls_old = teacher.dist_params(obs[kl_idx])
        ls_old = ls_old.detach()

    pl_sum, clip_sum, kl_sum = 0.0, 0.0, 0.0
    actor_steps, reverted = 0, 0
    stop = False
    n_mb = max(1, (m_total + minibatch - 1) // minibatch)

    for _ in range(epochs):
        if stop:
            break
        backup = [q.detach().clone() for q in params]
        order = torch.randperm(m_total, device=dev)
        for s0 in range(0, m_total, minibatch):
            idx = order[s0:s0 + minibatch]
            m, ls = teacher.dist_params(obs[idx])
            lp = diag_log_prob(m, ls, u[idx])
            ratio = (lp - old_lp[idx]).clamp(-10.0, 10.0).exp()
            surr = torch.min(ratio * nadv[idx], ratio.clamp(1.0 - clip, 1.0 + clip) * nadv[idx]).mean()
            reg = 1e-4 * m.square().mean()
            anc = 0.0
            if calm_anchor > 0.0 and calm_obs is not None and len(calm_obs) > 0:
                c_idx = torch.randint(0, len(calm_obs), (min(calm_batch, len(calm_obs)),), device=dev)
                anc = calm_anchor * (teacher.mean_u(calm_obs[c_idx].float()) - calm_u[c_idx].float()).square().mean()
            loss = -surr + reg + anc
            popt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 0.5)
            popt.step()
            with torch.no_grad():
                pl_sum += float(-surr.detach())
                clip_sum += float(((ratio - 1.0).abs() > clip).float().mean())
        actor_steps += 1
        if heartbeat is not None:
            heartbeat.beat()

        with torch.no_grad():
            m_new, ls_new = teacher.dist_params(obs[kl_idx])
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

    denom = max(1, actor_steps * n_mb)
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
        raise ValueError('Standalone teacher warm-start expects causal_delta_v1 best_j init')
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
    warmstart_mode = ['mix']  # 'mix' during BC collection, 'calm' during sanity rollout, None during PPO

    def make_world_schedule(i: int, init_stagger: int | None = None):
        sc = float(cur_mixed_scale[0])
        world_focus_mixed[i] = False
        wm_flag = warmstart_mode[0]
        if wm_flag == 'calm':
            cond = 'calm'
            tc = training_case(rng, 'calm')
            force, bodies = make_schedule(tc)
            off = 0
            hz = a.horizon
            staggered[i] = False
        elif wm_flag == 'mix':
            cond = 'calm' if i < n // 2 else ('wind' if i < (3 * n) // 4 else ('lateral' if i < (7 * n) // 8 else 'back'))
            tc = training_case(rng, cond)
            force, bodies = make_schedule(tc)
            off = int(rng.integers(0, a.horizon // 2))
            hz = a.horizon
            staggered[i] = False
        else:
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
                heavy_sc = min(1.0, sc * 0.85)
                force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
                bodies = ['thoracic1'] * len(force)
                t_p = int(rng.integers(12, 26))
                rh = rng.random()
                if rh < 0.45:
                    n_p = 1 if sc < 0.75 else int(rng.choice((1, 2)))
                    hz = 220 if n_p == 1 else 380
                    for _ in range(n_p):
                        ang = float(rng.uniform(-np.pi, np.pi))
                        dur = int(rng.integers(3, 9))
                        strength = float(rng.uniform(120.0, 320.0)) * heavy_sc
                        if t_p + dur <= a.horizon:
                            force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                            bodies[t_p:t_p + dur] = ['head_neck'] * dur
                        t_p += dur + int(rng.integers(90, 170))
                elif rh < 0.80:
                    n_p = 1 if sc < 0.80 else int(rng.choice((1, 2)))
                    hz = 240 if n_p == 1 else 400
                    for _ in range(n_p):
                        ang = float(rng.uniform(np.pi - 0.7, np.pi + 0.7)) if rng.random() < 0.50 else float(rng.uniform(-np.pi, np.pi))
                        body = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r')))
                        dur = int(rng.integers(8, 21))
                        strength = float(rng.uniform(180.0, 340.0)) * heavy_sc
                        if t_p + dur <= a.horizon:
                            force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                            bodies[t_p:t_p + dur] = [body] * dur
                        t_p += dur + int(rng.integers(100, 180))
                else:
                    hz = 280
                    ang = float(rng.uniform(-np.pi, np.pi))
                    dur = int(rng.integers(30, 61))
                    strength = float(rng.uniform(100.0, 200.0)) * heavy_sc
                    if t_p + dur <= a.horizon:
                        force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                        bodies[t_p:t_p + dur] = ['thoracic1'] * dur
                off = 0
                hz = min(a.horizon, hz)
                staggered[i] = True
            elif cond == 'mixed' and rng.random() < 0.90:
                force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
                bodies = ['thoracic1'] * len(force)
                if sc < 0.60:
                    n_p, hz = 1, 190
                elif sc < 0.85:
                    n_p, hz = 2, 340
                elif sc < 1.00:
                    n_p, hz = 3, 480
                else:
                    n_p, hz = (3, 480) if rng.random() < 0.50 else (4, 640)
                t_p = int(rng.integers(10, 23))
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
                    strength = float(rng.uniform(30.0, 180.0)) * sc
                    if t_p + dur <= a.horizon:
                        force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                        bodies[t_p:t_p + dur] = [body] * dur
                    t_p += dur + int(rng.integers(100, 201))
                off = 0
                hz = min(a.horizon, hz)
                staggered[i] = True
                world_focus_mixed[i] = True
            else:
                assert cond in CONDITIONS
                tc = training_case(rng, cond)
                force, bodies = make_schedule(tc)
                if cond == 'mixed' and sc != 1.0:
                    force = force * sc
                if cond in ('lateral', 'back') and tc['pulses'] and rng.random() < 0.80:
                    p0 = int(tc['pulses'][0]['start_tick'])
                    lead = int(rng.integers(10, 26))
                    off = max(0, p0 - lead)
                    hz = min(a.horizon - off, 280)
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

    teacher = StandalonePrivTeacher(mean_buf, scale_buf).to(dev)
    critic = StandalonePrivCritic(mean_buf, scale_buf).to(dev)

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
            obs, r, term, trunc = backend.step(torch.tanh(u)[:, gi])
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

    calm_anchor_obs, calm_anchor_u = None, None
    if a.resume_ckpt is not None:
        ck = torch.load(a.resume_ckpt, map_location='cpu', weights_only=False)
        teacher.load_state_dict(ck['teacher_state_dict'])
        if 'critic_state_dict' in ck:
            critic.load_state_dict(ck['critic_state_dict'])
        warmstart_info = dict(resumed=str(a.resume_ckpt))
    else:
        # Step 1.3: Fast On-the-Fly GPU BC Warm-Start from best_j (~25 s on L4)
        t_ws = time.monotonic()
        warmstart_mode[0] = 'mix'
        cur_obs = force_reset_all()
        mem = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)
        bc_obs_parts, bc_u_parts = [], []
        for _ in range(200):
            with torch.no_grad():
                raw = cur_obs[:, :2304]
                d_feat, next_mem = causal_delta_step(best_j.normalize(raw), mem)
                u_base = pre_tanh(best_j, raw, temporal=d_feat)
            bc_obs_parts.append(cur_obs.detach())
            bc_u_parts.append(u_base.detach())
            obs_next, _, term, trunc = env.step(u_base)
            done_idx = torch.nonzero(term | trunc).flatten()
            if len(done_idx):
                next_mem[done_idx] = 0.0
                obs_next = obs_next.clone()
                obs_next[done_idx] = env.reset(done_idx)
            cur_obs = obs_next
            mem = next_mem

        bc_obs = torch.cat(bc_obs_parts, dim=0)
        bc_u = torch.cat(bc_u_parts, dim=0)
        del bc_obs_parts, bc_u_parts, mem

        calm_idx = torch.nonzero(~is_recovery_state_v3(bc_obs), as_tuple=False).flatten()
        if len(calm_idx) > 32768:
            calm_idx = calm_idx[torch.randperm(len(calm_idx), device=dev)[:32768]]
        calm_anchor_obs = bc_obs[calm_idx].detach().half()
        calm_anchor_u = bc_u[calm_idx].detach().float()

        def _run_bc_steps(n_steps: int, lr_start: float, lr_end: float):
            bc_opt = torch.optim.AdamW(teacher.net.parameters(), lr=lr_start, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(bc_opt, T_max=n_steps, eta_min=lr_end)
            teacher.train()
            last_mse = 0.0
            for _ in range(n_steps):
                idx = torch.randint(0, len(bc_obs), (1024,), device=dev)
                u_pred = teacher.mean_u(bc_obs[idx])
                u_targ = bc_u[idx]
                c_pred = torch.sigmoid(5.0 * (torch.tanh(u_pred) - 0.5))
                c_targ = torch.sigmoid(5.0 * (torch.tanh(u_targ) - 0.5))
                u_mse = (u_pred - u_targ).square().mean()
                loss = (c_pred - c_targ).square().mean() + 0.15 * u_mse
                bc_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(teacher.net.parameters(), 1.0)
                bc_opt.step()
                sched.step()
                last_mse = float(u_mse.detach())
            return last_mse

        def _calm_sanity_check(stochastic: bool = False):
            warmstart_mode[0] = 'calm'
            c_obs = force_reset_all()
            ever_fell = torch.zeros(64, dtype=torch.bool, device=dev)
            teacher.eval()
            for _ in range(250):
                with torch.no_grad():
                    if stochastic:
                        m_c, ls_c = teacher.dist_params(c_obs)
                        u_act = m_c + torch.exp(ls_c) * torch.randn_like(m_c)
                    else:
                        u_act = teacher.mean_u(c_obs)
                c_next, _, c_term, c_trunc = env.step(u_act)
                ever_fell |= c_term[:64]
                done_idx = torch.nonzero(c_term | c_trunc).flatten()
                if len(done_idx):
                    c_next = c_next.clone()
                    c_next[done_idx] = env.reset(done_idx)
                c_obs = c_next
            return int((~ever_fell).sum())

        ws_mse = _run_bc_steps(1500, 1e-3, 1e-4)
        det_calm_surv = _calm_sanity_check(stochastic=False)
        stoch_calm_surv = _calm_sanity_check(stochastic=True)
        if det_calm_surv < 58 or stoch_calm_surv < 54:
            ws_mse = _run_bc_steps(800, 3e-4, 5e-5)
            det_calm_surv = _calm_sanity_check(stochastic=False)
            stoch_calm_surv = _calm_sanity_check(stochastic=True)

        warmstart_info = dict(
            bc_rows=int(len(bc_obs)),
            calm_anchor_rows=int(len(calm_anchor_obs)),
            warmstart_det_calm=det_calm_surv,
            warmstart_stoch_calm=stoch_calm_surv,
            warmstart_calm_surv=det_calm_surv,
            warmstart_u_mse=round(ws_mse, 5),
            warmstart_s=round(time.monotonic() - t_ws, 2),
        )
        print(json.dumps(warmstart_info), flush=True)
        del bc_obs, bc_u

    # Free best_j completely before PPO rollouts!
    del best_j
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()

    # Reset all worlds cleanly onto the full PPO training mix
    warmstart_mode[0] = None
    finished.clear()
    rollout_span_vals.clear()
    rollout_footx_vals.clear()
    init_obs_ppo = force_reset_all()

    popt = torch.optim.Adam(teacher.parameters(), lr=a.lr)
    copt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    (a.out / 'config.json').write_text(json.dumps(
        dict({k: str(v) for k, v in vars(a).items()}, versions=versions, warmstart=warmstart_info),
        indent=2,
    ))

    def act(obs, memory=None):
        with torch.no_grad():
            m, ls = teacher.dist_params(obs)
            u = m + torch.exp(ls) * torch.randn_like(m)
            lp = diag_log_prob(m, ls, u)
            v = critic(obs)
        return PolicyOutput(u, lp, v)

    def value_fn(obs):
        with torch.no_grad():
            return critic(obs)

    frontier = Frontier(init_obs_ppo, backend.ticks.clone(), torch.zeros(n, device=dev, dtype=torch.int64))
    log = (a.out / 'metrics.jsonl').open('a')
    last_save = time.monotonic()
    lr_mult, reverted = 1.0, 0
    it, total = 0, 0
    mf_n, mf_surv = 0, 0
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
            u = d['action'].reshape(-1, 138)
            old_lp = d['log_prob'].reshape(-1)
            adv, ret = d['advantage'].reshape(-1), d['return'].reshape(-1)
            m_total = len(obs)
            total += m_total

            t1 = time.monotonic()
            teacher.train()
            critic.train()
            c_epochs = 6 if it < a.critic_warmup else a.epochs
            vl_sum, c_cnt = 0.0, 0
            for _ in range(c_epochs):
                order = torch.randperm(m_total, device=dev)
                n_chunks = -(-m_total // a.minibatch)
                for ci, s0 in enumerate(range(0, m_total, a.minibatch), 1):
                    if (ci - 1) % 4 == 0:
                        pacer.mark_start()
                    idx = order[s0:s0 + a.minibatch]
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

            act_stats = dict(actor_steps=0, kl=0.0, pl=0.0, clipfrac=0.0, reverted=0, lr_mult=lr_mult)
            if it >= a.critic_warmup:
                act_stats = standalone_ppo_update(
                    teacher, popt, obs, u, old_lp, adv,
                    epochs=a.epochs, minibatch=a.minibatch, clip=a.clip,
                    target_kl=a.target_kl, lr_mult=lr_mult, base_lr=a.lr,
                    calm_obs=calm_anchor_obs, calm_u=calm_anchor_u, calm_anchor=a.calm_anchor,
                    heartbeat=heartbeat,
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
            if cur_heavy_rate is not None:
                last_heavy_rate = cur_heavy_rate

            window_mf_rate = None
            if it > a.critic_warmup:
                mf_n += by['mixed_focus']['n']
                mf_surv += by['mixed_focus']['survived']
                if mf_n > 0:
                    last_mf_rate = round(mf_surv / mf_n, 4)
                    if mf_n >= 16:
                        window_mf_rate = last_mf_rate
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
                std_vec = torch.exp(teacher.log_std.clamp(-2.5, -0.35))
                mean_std_leg = round(float(std_vec[:44].mean()), 4)
                mean_std_arm = round(float(std_vec[SHOULDER_ARM_SCAP_IDX].mean()), 4)
                mean_std_neck = round(float(std_vec[NECK_IDX].mean()), 4)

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
                mixed_scale=round(float(cur_mixed_scale[0]), 3),
                mixed_focus_rate=(cur_mf_rate if cur_mf_rate is not None else last_mf_rate),
                heavy_rate=(cur_heavy_rate if cur_heavy_rate is not None else last_heavy_rate),
                mean_std_leg=mean_std_leg,
                mean_std_arm=mean_std_arm,
                mean_std_neck=mean_std_neck,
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
                save('best_scale')
            if it >= 25 and window_mf_rate is not None and window_mf_rate > best_mf_rate + 1e-4:
                best_mf_rate = window_mf_rate
                save('best_rate')
            if (a.save_every > 0 and it >= a.critic_warmup and it % a.save_every == 0) or (time.monotonic() - last_save > 60 * a.save_minutes):
                save(f'{it:05d}')
                last_save = time.monotonic()
    finally:
        if saved_last[0] != it:
            save(f'{it:05d}')
        if heartbeat is not None:
            heartbeat.close()


class StandaloneCaseSim:
    """Fast MuJoCo evaluation world with 4-body one-hot and nstep=10 C stepping."""

    def __init__(self, model, key_ids, states, command, body_id, case):
        import mujoco
        from human_fly.common_evaluation import DT, schedule
        from human_fly.disturbances import FallMonitor

        self.model = model
        self.data = mujoco.MjData(model)
        self.view = mujoco.MjData(model)
        self.key_ids = key_ids
        self.command = command
        self.body_id = body_id
        self.pelvis_id = body_id['pelvis']
        self.thoracic_id = body_id['thoracic1']
        self.tr_id, self.tl_id = body_id['toes_r'], body_id['toes_l']
        self.cr_id, self.cl_id = body_id['calcn_r'], body_id['calcn_l']
        self.hr_id, self.hl_id = body_id['proximal_row_r'], body_id['proximal_row_l']
        self.case = case
        self.dt = DT
        self.scheduled_force, self.scheduled_bodies = schedule(case)
        self.rimp, _, self.body_oh = _schedule_aux_v3(self.scheduled_force, self.scheduled_bodies, dt=DT)

        st = states[f"{case['source_seed']}_{case['source_index']}"]
        mujoco.mj_resetData(model, self.data)
        mujoco.mj_setState(model, self.data, st, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(model, self.data)
        self.rollout_start = float(self.data.time)
        self._buf = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
        self.refresh()
        self.monitor = FallMonitor(SimpleNamespace(model=model, data=self.view, pelvis_id=self.pelvis_id))
        self.monitor.sample()
        self.first_failure = None
        self.first_fall_tick = None
        self.tick = 0
        self.min_foot_rel_x = 999.0
        self.max_hand_span = 0.0
        self.max_crossover = -999.0
        self.max_yaw_deg = 0.0

    def refresh(self):
        import mujoco
        mujoco.mj_getState(self.model, self.data, self._buf, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_setState(self.model, self.view, self._buf, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_fwdPosition(self.model, self.view)
        mujoco.mj_fwdVelocity(self.model, self.view)

    def priv_obs_2314(self):
        from human_fly.free_mocap import physical_state
        raw = np.r_[physical_state(self.model, self.view, self.key_ids), self.command].astype(np.float32)
        t_cur = round((self.data.time - self.rollout_start) / self.dt)
        if 0 <= t_cur < len(self.scheduled_force):
            frc = self.scheduled_force[t_cur].astype(np.float32)
            imp = self.rimp[t_cur]
            boh = self.body_oh[t_cur]
        else:
            frc = np.zeros(3, dtype=np.float32)
            imp = np.zeros(3, dtype=np.float32)
            boh = np.zeros(4, dtype=np.float32)
        return np.r_[raw, frc, imp, boh].astype(np.float32)

    def step_one(self, action_700: np.ndarray):
        import mujoco
        t_cur = round((self.data.time - self.rollout_start) / self.dt)
        if self.first_failure is not None or not (0 <= t_cur < len(self.scheduled_force)):
            bid, frc = self.thoracic_id, np.zeros(3)
        else:
            bid, frc = self.body_id[self.scheduled_bodies[t_cur]], self.scheduled_force[t_cur]
        self.data.xfrc_applied[:] = 0.0
        self.data.xfrc_applied[bid, :3] = frc
        self.data.ctrl[:] = 1.0 / (1.0 + np.exp(-5.0 * (np.clip(action_700, -1.0, 1.0) - 0.5)))
        mujoco.mj_step(self.model, self.data, nstep=10)
        self.refresh()
        self.monitor.sample()
        self.tick += 1
        if self.first_failure is None and (self.monitor.first is not None or self.view.xpos[self.pelvis_id, 2] < 0.4):
            self.first_failure = float(self.data.time - self.rollout_start)
            self.first_fall_tick = self.tick
        if self.first_fall_tick is None:
            xp = self.view.xpos
            pv = xp[self.pelvis_id]
            tr, tl, cr, cl = xp[self.tr_id], xp[self.tl_id], xp[self.cr_id], xp[self.cl_id]
            hr, hl = xp[self.hr_id], xp[self.hl_id]
            rot = self.view.xmat[self.pelvis_id].reshape(3, 3)
            c_h, s_h = float(rot[0, 0]), float(rot[1, 0])
            hn = max(1e-6, (c_h * c_h + s_h * s_h) ** 0.5)
            c_h, s_h = c_h / hn, s_h / hn
            self.max_yaw_deg = max(self.max_yaw_deg, abs(float(np.degrees(np.arctan2(s_h, c_h)))))
            for ft in (tr, tl, cr, cl):
                dx, dy = float(ft[0] - pv[0]), float(ft[1] - pv[1])
                self.min_foot_rel_x = min(self.min_foot_rel_x, c_h * dx + s_h * dy)
            lat_r = -(-s_h * float(hr[0] - pv[0]) + c_h * float(hr[1] - pv[1]))
            lat_l = (-s_h * float(hl[0] - pv[0]) + c_h * float(hl[1] - pv[1]))
            self.max_hand_span = max(self.max_hand_span, lat_r + lat_l)
            lat_fr = -s_h * float(cr[0] - pv[0]) + c_h * float(cr[1] - pv[1])
            lat_fl = -s_h * float(cl[0] - pv[0]) + c_h * float(cl[1] - pv[1])
            self.max_crossover = max(self.max_crossover, lat_fr - lat_fl)


def _build_heavy_showcase_cases(calm_cases: list[dict]) -> list[dict]:
    """10 scripted heavy-impact / head-punch showcase cases anchored on calm starts."""
    specs = [
        ('head_jab_240N', [dict(start_tick=110, duration_ticks=5, body='head_neck', force=[-240.0, 0.0, 0.0])]),
        ('head_hook_left_260N', [dict(start_tick=115, duration_ticks=6, body='head_neck', force=[0.0, -260.0, 0.0])]),
        ('head_hook_right_260N', [dict(start_tick=115, duration_ticks=6, body='head_neck', force=[0.0, 260.0, 0.0])]),
        ('head_back_220N', [dict(start_tick=110, duration_ticks=6, body='head_neck', force=[220.0, 0.0, 0.0])]),
        ('chest_shove_280N', [dict(start_tick=120, duration_ticks=12, body='thoracic1', force=[-280.0, 40.0, 0.0])]),
        ('chest_shove_340N', [dict(start_tick=120, duration_ticks=14, body='thoracic1', force=[-320.0, -110.0, 0.0])]),
        ('shoulder_spin_260N', [dict(start_tick=115, duration_ticks=14, body='humerus_l', force=[160.0, -205.0, 0.0])]),
        ('sustained_push_180N', [dict(start_tick=110, duration_ticks=45, body='thoracic1', force=[-165.0, 72.0, 0.0])]),
        ('double_head_combo', [
            dict(start_tick=105, duration_ticks=6, body='head_neck', force=[-220.0, 120.0, 0.0]),
            dict(start_tick=235, duration_ticks=6, body='head_neck', force=[80.0, -230.0, 0.0]),
        ]),
        ('shove_plus_head_hook', [
            dict(start_tick=105, duration_ticks=12, body='thoracic1', force=[-240.0, 0.0, 0.0]),
            dict(start_tick=230, duration_ticks=6, body='head_neck', force=[-120.0, 240.0, 0.0]),
        ]),
    ]
    out = []
    for i, (nm, pulses) in enumerate(specs):
        base = calm_cases[i % len(calm_cases)]
        out.append(dict(
            id=f'heavy-{i:03d}-{nm}',
            pair=i,
            condition='heavy',
            source_seed=base['source_seed'],
            source_index=base['source_index'],
            rng_seed=910000 + i,
            pulses=pulses,
        ))
    return out


def _build_multi_hit_gauntlet_cases(calm_cases: list[dict]) -> list[dict]:
    """8 scripted multi-hit 30 s gauntlet cases (varied intervals/directions & same-spot repeats)."""
    specs = [
        ('varied_4hit_head_combo', [
            dict(start_tick=110, duration_ticks=5, body='head_neck', force=[-210.0, 0.0, 0.0]),
            dict(start_tick=300, duration_ticks=6, body='head_neck', force=[0.0, 230.0, 0.0]),
            dict(start_tick=475, duration_ticks=6, body='head_neck', force=[200.0, 0.0, 0.0]),
            dict(start_tick=750, duration_ticks=6, body='head_neck', force=[0.0, -230.0, 0.0]),
        ]),
        ('varied_5hit_mixed_body', [
            dict(start_tick=110, duration_ticks=5, body='head_neck', force=[-210.0, 0.0, 0.0]),
            dict(start_tick=290, duration_ticks=10, body='humerus_r', force=[-40.0, 145.0, 0.0]),
            dict(start_tick=480, duration_ticks=10, body='thoracic1', force=[-150.0, -60.0, 0.0]),
            dict(start_tick=710, duration_ticks=6, body='head_neck', force=[210.0, 0.0, 0.0]),
            dict(start_tick=975, duration_ticks=10, body='humerus_l', force=[50.0, -145.0, 0.0]),
        ]),
        ('rapid_3hit_flurry', [
            dict(start_tick=110, duration_ticks=5, body='head_neck', force=[-210.0, 0.0, 0.0]),
            dict(start_tick=205, duration_ticks=10, body='thoracic1', force=[0.0, 135.0, 0.0]),
            dict(start_tick=320, duration_ticks=6, body='head_neck', force=[200.0, -50.0, 0.0]),
        ]),
        ('wide_4hit_marathon', [
            dict(start_tick=110, duration_ticks=5, body='head_neck', force=[-220.0, 0.0, 0.0]),
            dict(start_tick=400, duration_ticks=6, body='head_neck', force=[0.0, 235.0, 0.0]),
            dict(start_tick=700, duration_ticks=6, body='head_neck', force=[210.0, 0.0, 0.0]),
            dict(start_tick=1025, duration_ticks=10, body='thoracic1', force=[-120.0, -140.0, 0.0]),
        ]),
        ('same_head_jab_4x', [
            dict(start_tick=110, duration_ticks=5, body='head_neck', force=[-220.0, 0.0, 0.0]),
            dict(start_tick=340, duration_ticks=5, body='head_neck', force=[-220.0, 0.0, 0.0]),
            dict(start_tick=600, duration_ticks=5, body='head_neck', force=[-220.0, 0.0, 0.0]),
            dict(start_tick=890, duration_ticks=5, body='head_neck', force=[-220.0, 0.0, 0.0]),
        ]),
        ('same_head_right_hook_4x', [
            dict(start_tick=110, duration_ticks=6, body='head_neck', force=[0.0, 235.0, 0.0]),
            dict(start_tick=360, duration_ticks=6, body='head_neck', force=[0.0, 235.0, 0.0]),
            dict(start_tick=640, duration_ticks=6, body='head_neck', force=[0.0, 235.0, 0.0]),
            dict(start_tick=925, duration_ticks=6, body='head_neck', force=[0.0, 235.0, 0.0]),
        ]),
        ('same_head_back_4x', [
            dict(start_tick=110, duration_ticks=6, body='head_neck', force=[210.0, 0.0, 0.0]),
            dict(start_tick=340, duration_ticks=6, body='head_neck', force=[210.0, 0.0, 0.0]),
            dict(start_tick=590, duration_ticks=6, body='head_neck', force=[210.0, 0.0, 0.0]),
            dict(start_tick=860, duration_ticks=6, body='head_neck', force=[210.0, 0.0, 0.0]),
        ]),
        ('same_lateral_torso_5x', [
            dict(start_tick=110, duration_ticks=10, body='thoracic1', force=[0.0, 110.0, 0.0]),
            dict(start_tick=260, duration_ticks=10, body='thoracic1', force=[0.0, 110.0, 0.0]),
            dict(start_tick=470, duration_ticks=10, body='thoracic1', force=[0.0, 110.0, 0.0]),
            dict(start_tick=725, duration_ticks=10, body='thoracic1', force=[0.0, 110.0, 0.0]),
            dict(start_tick=1025, duration_ticks=10, body='thoracic1', force=[0.0, 110.0, 0.0]),
        ]),
    ]
    out = []
    for i, (nm, pulses) in enumerate(specs):
        base = calm_cases[i % len(calm_cases)]
        out.append(dict(
            id=f'gauntlet-{i:03d}-{nm}',
            pair=i,
            condition='gauntlet',
            source_seed=base['source_seed'],
            source_index=base['source_index'],
            rng_seed=920000 + i,
            pulses=pulses,
        ))
    return out


def _run_batched_eval(teacher, gi, model, key_ids, states, command, body_id, cases_list, pool, dev):
    from human_fly.common_evaluation import DT, HORIZON, failure_outcome, should_continue
    sims = [StandaloneCaseSim(model, key_ids, states, command, body_id, c) for c in cases_list]
    active = list(range(len(sims)))
    with torch.inference_mode():
        while active:
            obs_batch = np.stack(list(pool.map(lambda s: s.priv_obs_2314(), [sims[i] for i in active])))
            obs_t = torch.from_numpy(obs_batch).to(dev)
            act_np = torch.tanh(teacher.mean_u(obs_t))[:, gi].cpu().numpy()
            list(pool.map(lambda item: item[0].step_one(item[1]), zip([sims[i] for i in active], act_np)))
            active = [i for i in active if should_continue(sims[i].tick, sims[i].first_fall_tick, HORIZON)]
    rows = []
    for s in sims:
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
        ))
    return rows


def _eval_v2_main(a):
    import mujoco
    from human_fly.free_mocap import BODY
    from human_fly.mocap_learning import rate_command

    torch.set_num_threads(1)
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

    # Deduplicate checkpoints by resolved path while preserving order
    seen_paths = set()
    ckpts = []
    for p in a.teacher_ckpt:
        rp = str(Path(p).resolve())
        if rp not in seen_paths and Path(p).exists():
            seen_paths.add(rp)
            ckpts.append(Path(p))

    gi_fallback = None
    if a.best_j is not None and a.best_j.exists():
        bj = torch.load(a.best_j, map_location='cpu', weights_only=False)
        gi_fallback = bj.get('learner', bj)['state_dict']['group_index'].to(dev)

    results = {}
    best_ckpt_for_showcase = None
    best_score = (-1, -1.0)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for ck_path in ckpts:
            ck = torch.load(ck_path, map_location='cpu', weights_only=False)
            sd = ck['teacher_state_dict']
            teacher = StandalonePrivTeacher(sd['mean'], sd['scale']).to(dev).eval()
            teacher.load_state_dict(sd)
            gi = ck['group_index'].to(dev) if 'group_index' in ck else gi_fallback
            if gi is None:
                raise ValueError('group_index not found in checkpoint and --best-j not provided')

            t0 = time.monotonic()
            rows = _run_batched_eval(teacher, gi, model, key_ids, states, command, body_id, cases, pool, dev)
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
                eval_s=round(dt_s, 1),
                total_survived=tot_surv,
                total_cases=len(rows),
                summary=summary,
                rows=rows,
            )

            print(f"\n=== {name} (it={ck.get('iteration')} scale={ck.get('mixed_scale')} | {dt_s:.1f}s) | TOTAL {tot_surv}/{len(rows)} ===", flush=True)
            for c_nm, st_c in summary.items():
                print(
                    f"  {c_nm:8s}: {st_c['survived']:2d}/{st_c['total']:2d} | mean_t={st_c['mean_t']:5.2f}s "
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
            teacher = StandalonePrivTeacher(sd['mean'], sd['scale']).to(dev).eval()
            teacher.load_state_dict(sd)
            gi = ck['group_index'].to(dev) if 'group_index' in ck else gi_fallback
            sh_cases = _build_heavy_showcase_cases(calm_cases)
            sh_rows = _run_batched_eval(teacher, gi, model, key_ids, states, command, body_id, sh_cases, pool, dev)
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
    p.add_argument('--mix-v3', default='calm:0.06,wind:0.06,lateral:0.08,back:0.10,mixed:0.55,heavy:0.15')
    p.add_argument('--iterations', type=int, default=380)
    p.add_argument('--seconds', type=float, default=3000.0)
    p.add_argument('--deadline', type=float, default=float('inf'))
    p.add_argument('--critic-warmup', type=int, default=8)
    p.add_argument('--lr', type=float, default=1.5e-5)
    p.add_argument('--critic-lr', type=float, default=5e-4)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=4096)
    p.add_argument('--target-kl', type=float, default=0.10)
    p.add_argument('--clip', type=float, default=0.20)
    p.add_argument('--calm-anchor', type=float, default=0.10)
    p.add_argument('--gamma', type=float, default=0.995)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--mixed-scale-start', type=float, default=0.40)
    p.add_argument('--mixed-scale-end', type=float, default=1.15)
    p.add_argument('--curriculum-up', type=float, default=0.60)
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
    p.add_argument('--save-every', type=int, default=50)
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
        if any(x is None for x in (a.teacher_ckpt, a.cases_json, a.selection_report, a.init_states_npz, a.out_json)):
            raise ValueError('eval-v2 requires --teacher-ckpt, --cases-json, --selection-report, --init-states-npz, --out-json')
        _eval_v2_main(a)


if __name__ == '__main__':
    main()
