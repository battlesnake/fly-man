"""Gentle-GPU Synergy & Hard-State Curriculum DAPG for FlyWire CommonStudent.

Advances over scripts/gpu_dapg.py:
1. Supports both stateless ConnectomePolicy and causal_delta_v1 temporal FlyWire
   students (carrying per-world 379-D causal memory across chunks and zeroing
   only reset worlds via batched_transition.finish_step).
2. Focused Shove-Onset Curriculum: 70% of lateral/back/mixed resets jump to
   12-35 ticks (0.24-0.70 s) before pulse 1 with a focused 340-tick recovery
   window, multiplying shove-recovery sample density ~4.5x while preserving full
   1,500-tick calm/wind episodes for Tripwire verification.
3. Woodbury Low-Rank + Diagonal Biomechanical Synergy Exploration: extracts the
   top-K (default 16) PCA recovery-synergy directions in 138-group pre-tanh space
   from pushed DAgger residuals (u_teacher - u_anchor) and samples correlated
   synergy + isotropic noise with exact O(K^2) Woodbury log-likelihoods.
4. Recovery-Compatible Braking Shaping & Impulse-Aware CriticV2: refunds soft
   velocity/angmom penalties during the 0.8 s arrest window after an external
   shove, rewards active kinetic-energy braking toward commanded velocity, and
   provides recent 0.5 s applied impulse to the privileged critic.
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.gpu_synergy_dapg', *sys.argv[1:]], _env)

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

TWO_PI_LOG = math.log(2.0 * math.pi)


class SynergyDistribution:
    """Exact Multivariate Normal N(mean, diag(iso_std^2) + syn_std^2 * V^T V) via Woodbury."""

    def __init__(self, iso_std, basis, syn_std: float = 0.0):
        import torch
        self._torch = torch
        self.iso_std = iso_std
        self.iso_var = iso_std.square()
        self.inv_iso_var = 1.0 / self.iso_var
        self.dim = int(iso_std.numel())
        self.use_synergy = basis is not None and syn_std > 0.0 and len(basis) > 0
        if self.use_synergy:
            # basis: (K, D) row-orthonormal or arbitrary low-rank factors
            self.basis = basis
            self.k = int(basis.shape[0])
            self.syn_std = float(syn_std)
            self.syn_var = float(syn_std * syn_std)
            # A = syn_var^-1 I_K + V D^-1 V^T  (K x K SPD matrix)
            vdv = (basis * self.inv_iso_var[None, :]) @ basis.T
            eye = self._torch.eye(self.k, device=iso_std.device, dtype=iso_std.dtype)
            self.a_mat = eye / self.syn_var + vdv
            self.chol_a = self._torch.linalg.cholesky(self.a_mat)
            logdet_a = 2.0 * self._torch.diagonal(self.chol_a).log().sum()
            self.log_det = self.iso_var.log().sum() + self.k * math.log(self.syn_var) + logdet_a
        else:
            self.basis = None
            self.k = 0
            self.syn_std = 0.0
            self.log_det = self.iso_var.log().sum()

    def sample(self, mean, raw=None):
        torch = self._torch
        eps = torch.randn_like(mean) * self.iso_std
        if self.use_synergy:
            z = torch.randn((len(mean), self.k), device=mean.device, dtype=mean.dtype)
            eps = eps + (self.syn_std * z) @ self.basis
        return mean + eps

    def log_prob(self, mean, value, raw=None):
        torch = self._torch
        delta = value - mean
        quad = (delta.square() * self.inv_iso_var).sum(dim=-1)
        if self.use_synergy:
            # w = (delta * D^-1) @ V^T  -> shape (B, K)
            w = (delta * self.inv_iso_var) @ self.basis.T
            # w A^-1 w^T = || L^-1 w^T ||^2
            sol = torch.linalg.solve_triangular(self.chol_a, w.T, upper=False)
            quad = quad - sol.square().sum(dim=0)
        return -0.5 * (self.dim * TWO_PI_LOG + self.log_det + quad)


def _is_calm_obs(obs):
    raw = obs[..., :2304]
    hn = raw[..., 1].hypot(raw[..., 3]).clamp_min(1e-6)
    yaw_sin = (raw[..., 3] / hn).abs()
    calm = (
        (raw[..., 86] > 0.62)
        & (raw[..., 87].abs() < 0.58)
        & (raw[..., 6] > 0.94)
        & (yaw_sin < 0.26)
        & (raw[..., 91].abs() < 2.15)
    )
    if obs.shape[-1] >= 2310:
        f_mag = obs[..., 2304:2306].square().sum(dim=-1).sqrt()
        imp_mag = obs[..., 2307:2309].square().sum(dim=-1).sqrt()
        calm = calm & (f_mag < 20.0) & (imp_mag < 8.5)
    return calm


class StateGatedSynergyDistribution:
    """State-dependent 2-regime Woodbury Gaussian: quiet during calm forward walking, bold during balance loss."""

    def __init__(self, iso_std, basis, syn_std: float, calm_syn_std: float, calm_iso_scale: float = 0.78):
        import torch
        self._t = torch
        self.active = SynergyDistribution(iso_std, basis, syn_std=syn_std)
        self.calm = SynergyDistribution(iso_std * float(calm_iso_scale), basis, syn_std=calm_syn_std)

    def is_calm(self, raw):
        return _is_calm_obs(raw)

    def sample(self, mean, raw=None):
        if raw is None:
            return self.active.sample(mean)
        cm = self.is_calm(raw)
        return self._t.where(cm[:, None], self.calm.sample(mean), self.active.sample(mean))

    def log_prob(self, mean, value, raw=None):
        if raw is None:
            return self.active.log_prob(mean, value)
        cm = self.is_calm(raw)
        return self._t.where(cm, self.calm.log_prob(mean, value), self.active.log_prob(mean, value))


class BlockSynergyDistribution:
    """Temporally coherent H-tick macro-synergy Gaussian with exact KxK Woodbury block log-likelihood."""

    def __init__(self, iso_std, basis, syn_std: float, calm_syn_std: float, block_len: int = 8, calm_iso_scale: float = 0.78):
        import torch
        self._t = torch
        self.basis = basis
        self.k = int(basis.shape[0])
        self.dim = int(iso_std.numel())
        self.block_len = int(block_len)
        self.syn_std = float(syn_std)
        self.calm_syn_std = float(calm_syn_std)
        self.active_iso_std = iso_std
        self.calm_iso_std = iso_std * float(calm_iso_scale)
        self.inv_var_active = 1.0 / self.active_iso_std.square()
        self.inv_var_calm = 1.0 / self.calm_iso_std.square()
        self.logdet_iso_active = self.active_iso_std.square().log().sum()
        self.logdet_iso_calm = self.calm_iso_std.square().log().sum()
        self.s_active = (basis * self.inv_var_active[None, :]) @ basis.T
        self.s_calm = (basis * self.inv_var_calm[None, :]) @ basis.T
        self.eye_k = torch.eye(self.k, device=iso_std.device, dtype=iso_std.dtype)
        self._z = None
        self._rem = None
        self._uid = None
        self._next_uid = 0

    def is_calm(self, raw):
        return _is_calm_obs(raw)

    def start_rollout(self, n: int, device, dtype):
        torch = self._t
        self._z = torch.zeros((n, self.k), device=device, dtype=dtype)
        self._rem = torch.zeros((n,), device=device, dtype=torch.int64)
        self._uid = torch.zeros((n,), device=device, dtype=torch.int64)
        self._next_uid = 0

    def reset_worlds(self, indices):
        if self._rem is not None:
            self._rem[indices] = 0

    def sample_step(self, mean, raw, force_active=None):
        torch = self._t
        n = len(mean)
        if self._rem is None or len(self._rem) != n:
            self.start_rollout(n, mean.device, mean.dtype)
        need = self._rem <= 0
        if bool(need.any()):
            idx = torch.nonzero(need).flatten()
            self._z[idx] = torch.randn((len(idx), self.k), device=mean.device, dtype=mean.dtype)
            self._rem[idx] = self.block_len
            self._uid[idx] = torch.arange(self._next_uid, self._next_uid + len(idx), device=mean.device, dtype=torch.int64)
            self._next_uid += len(idx)
        cm = self.is_calm(raw)
        if force_active is not None:
            cm = cm & (~force_active)
        g = torch.where(cm, mean.new_tensor(self.calm_syn_std), mean.new_tensor(self.syn_std))
        d = torch.where(cm[:, None], self.calm_iso_std, self.active_iso_std)
        u = mean + g[:, None] * (self._z @ self.basis) + torch.randn_like(mean) * d
        uid = self._uid.clone()
        self._rem -= 1
        return u, uid

    @staticmethod
    def pack_blocks(block_uids, max_len: int):
        import torch
        flat_uid = block_uids.reshape(-1)
        order = torch.argsort(flat_uid, stable=True)
        _, counts = torch.unique_consecutive(flat_uid[order], return_counts=True)
        starts = torch.cumsum(counts, dim=0) - counts
        ar = torch.arange(max_len, device=flat_uid.device, dtype=torch.int64)[None, :]
        valid = ar < counts[:, None]
        pos = (starts[:, None] + ar).clamp_max(len(flat_uid) - 1)
        flat_idx = torch.where(valid, order[pos], 0)
        return flat_idx, valid, counts

    def _block_quad_and_chol(self, r, cm_b, valid_b):
        torch = self._t
        v3 = valid_b[:, :, None]
        cm3 = cm_b[:, :, None]
        inv_var = torch.where(cm3, self.inv_var_calm, self.inv_var_active) * v3.to(r.dtype)
        g = torch.where(cm_b, r.new_tensor(self.calm_syn_std), r.new_tensor(self.syn_std)) * valid_b.to(r.dtype)
        sum_gc2 = (g.square() * cm_b.to(r.dtype)).sum(dim=1)
        sum_ga2 = (g.square() * (~cm_b).to(r.dtype)).sum(dim=1)
        m_mat = self.eye_k[None] + sum_gc2[:, None, None] * self.s_calm[None] + sum_ga2[:, None, None] * self.s_active[None]
        chol = torch.linalg.cholesky(m_mat)
        w = ((g[:, :, None] * r * inv_var) @ self.basis.T).sum(dim=1)
        sol = torch.linalg.solve_triangular(chol, w.unsqueeze(-1), upper=False).squeeze(-1)
        quad = (r.square() * inv_var).sum(dim=(1, 2)) - sol.square().sum(dim=1)
        return quad, chol

    def block_log_prob(self, m_b, u_b, cm_b, valid_b):
        torch = self._t
        v3 = valid_b[:, :, None]
        r = torch.where(v3, u_b - m_b, 0.0)
        quad, chol = self._block_quad_and_chol(r, cm_b, valid_b)
        logdet = (
            (torch.where(cm_b, self.logdet_iso_calm, self.logdet_iso_active) * valid_b.to(m_b.dtype)).sum(dim=1)
            + 2.0 * torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(dim=1)
        )
        n_valid = valid_b.to(m_b.dtype).sum(dim=1)
        return -0.5 * (n_valid * self.dim * TWO_PI_LOG + logdet + quad)

    def block_kl(self, m_old_b, m_new_b, cm_b, valid_b):
        """Exact analytical KL(N(m_old, Sigma) || N(m_new, Sigma)) per macro-block."""
        v3 = valid_b[:, :, None]
        r = self._t.where(v3, m_new_b - m_old_b, 0.0)
        quad, _ = self._block_quad_and_chol(r, cm_b, valid_b)
        return 0.5 * quad.clamp_min(0.0)


def _chunked_pre_tanh(anchor, xb, temporal=None, chunk: int = 256):
    import torch
    from scripts.ppo_finetune import pre_tanh
    dev = next(anchor.parameters()).device
    outs = []
    with torch.no_grad():
        for s in range(0, len(xb), chunk):
            xc = xb[s:s + chunk].to(dev)
            tc = temporal[s:s + chunk].to(dev) if temporal is not None else None
            outs.append(pre_tanh(anchor, xc, temporal=tc))
    return torch.cat(outs, dim=0)


def extract_synergy_basis(anchor, xb, yb, k_modes: int = 16, temporal=None):
    """Top-K right singular vectors of (atanh(y_teacher) - pre_tanh(anchor, x)) in 138-group space."""
    import torch
    with torch.no_grad():
        m0 = _chunked_pre_tanh(anchor, xb, temporal=temporal)
        u_targ = torch.atanh(yb.to(m0.device).clamp(-0.992, 0.992))
        diff = u_targ - m0
        mag = diff.norm(dim=1)
        # Focus on active recovery frames where teacher significantly diverges from calm baseline
        thresh = torch.quantile(mag, 0.35)
        active = diff[mag >= thresh]
        if len(active) < k_modes * 2:
            active = diff
        active = active - active.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(active, full_matrices=False)
        return vh[:k_modes].contiguous()


def extract_combined_synergy_basis(anchor, xb, yb, k_modes: int = 12, temporal=None,
                                   mocap_dir: Path | None = None, mocap_modes: int = 12):
    """Orthonormal basis combining pushed-walk DAgger synergies with martial-arts/dance/run mocap synergies."""
    import torch
    from human_fly.common_students import causal_delta_episode_np
    parts = []
    if k_modes > 0:
        parts.append(extract_synergy_basis(anchor, xb, yb, k_modes=k_modes, temporal=temporal))
    if mocap_dir is not None and mocap_modes > 0 and Path(mocap_dir).exists():
        files = sorted(Path(mocap_dir).glob('*.npz'))
        use_temp = getattr(anchor, 'temporal_mode', None) == 'causal_delta_v1'
        mean_np = anchor.mean.detach().cpu().numpy()
        scale_np = anchor.scale.detach().cpu().numpy()
        xs, ys, tds = [], [], []
        for f in files:
            with np.load(f) as d:
                if len(d['raw']) == 0:
                    continue
                raw = d['raw'].astype(np.float32)
                xs.append(raw)
                ys.append(d['label'].astype(np.float32))
                if use_temp:
                    norm_x = raw.copy()
                    norm_x[:, :2289] = np.clip((norm_x[:, :2289] - mean_np) / scale_np, -10.0, 10.0)
                    tds.append(causal_delta_episode_np(norm_x.astype(np.float16)))
        if xs:
            dev = next(anchor.parameters()).device
            xm_cpu = torch.from_numpy(np.concatenate(xs))
            ym = torch.from_numpy(np.concatenate(ys)).to(dev)
            tdm_cpu = torch.from_numpy(np.concatenate(tds)).float() if (use_temp and tds) else None
            with torch.no_grad():
                m0 = _chunked_pre_tanh(anchor, xm_cpu, temporal=tdm_cpu)
                diff = torch.atanh(ym.clamp(-0.992, 0.992)) - m0
                diff = diff - diff.mean(dim=0, keepdim=True)
                _, _, vh_m = torch.linalg.svd(diff, full_matrices=False)
                parts.append(vh_m[:min(mocap_modes, len(vh_m))].contiguous())
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    stacked = torch.cat(parts, dim=0)
    q_ortho, _ = torch.linalg.qr(stacked.T, mode='reduced')
    return q_ortho.T.contiguous()


class TemporalBCBank:
    """Memory-lean stratified float16 expert+DAgger bank with optional causal_delta_v1 features."""

    @staticmethod
    def _drop_cache(path: Path):
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass

    def __init__(self, cache_dir: Path, extra_dirs: list[str], total_rows: int,
                 mean: np.ndarray, scale: np.ndarray, seed: int, use_temporal: bool = False):
        import torch
        from human_fly.common_students import causal_delta_episode_np
        self.rng = np.random.default_rng(seed)
        self.mean = torch.from_numpy(mean.astype(np.float32))
        self.scale = torch.from_numpy(scale.astype(np.float32))
        self.use_temporal = use_temporal

        base_rows = total_rows // 4 if extra_dirs else total_rows
        extra_target = total_rows - base_rows

        px, py = cache_dir / 'train_x.npy', cache_dir / 'train_y.npy'
        src_x = np.load(px, mmap_mode='r')
        src_y = np.load(py, mmap_mode='r')
        n_src = len(src_x)
        n_blocks = 16
        per_block = max(1, min(base_rows, n_src) // n_blocks)
        bx, by, btd = [], [], []
        for _ in range(n_blocks):
            s0 = int(self.rng.integers(0, max(1, n_src - per_block)))
            blk_x = np.array(src_x[s0:s0 + per_block], dtype=np.float16, copy=True)
            bx.append(blk_x)
            by.append(np.array(src_y[s0:s0 + per_block], dtype=np.float32, copy=True))
            if use_temporal:
                btd.append(causal_delta_episode_np(blk_x))
            self._drop_cache(px)
            self._drop_cache(py)
        del src_x, src_y
        self._drop_cache(px)
        self._drop_cache(py)
        xs = [np.concatenate(bx)]
        ys = [np.concatenate(by)]
        tds = [np.concatenate(btd)] if use_temporal else []
        del bx, by, btd

        self.extra_start = len(xs[0])
        if extra_dirs and extra_target > 0:
            files = [f for d in extra_dirs for f in sorted(Path(d).glob('*.npz'))]
            self.rng.shuffle(files)
            ex_x, ex_y, ex_td, collected = [], [], [], 0
            for fi, f in enumerate(files):
                with np.load(f) as d:
                    n = len(d['raw'])
                    if n == 0:
                        continue
                    raw = d['raw'].copy()
                    raw[:, :2289] = np.clip((raw[:, :2289] - mean) / scale, -10.0, 10.0)
                    x16 = raw.astype(np.float16)
                    ex_x.append(x16)
                    ex_y.append(d['label'].astype(np.float32))
                    if use_temporal:
                        ex_td.append(causal_delta_episode_np(x16))
                    collected += n
                if fi % 12 == 0:
                    self._drop_cache(f)
                if collected >= extra_target:
                    break
            if ex_x:
                xs.append(np.concatenate(ex_x)[:extra_target])
                ys.append(np.concatenate(ex_y)[:extra_target])
                if use_temporal:
                    tds.append(np.concatenate(ex_td)[:extra_target])

        self.x = np.concatenate(xs)
        self.y = np.concatenate(ys)
        self.td = np.concatenate(tds) if use_temporal else None

    def sample(self, batch_size: int, device, extra_only: bool = False):
        import torch
        lo = self.extra_start if (extra_only and self.extra_start < len(self.x)) else 0
        idx = self.rng.integers(lo, len(self.x), size=batch_size)
        xb = torch.from_numpy(self.x[idx]).to(device, non_blocking=True).float()
        xb[:, :2289] = xb[:, :2289] * self.scale.to(device) + self.mean.to(device)
        yb = torch.from_numpy(self.y[idx]).to(device, non_blocking=True)
        tdb = torch.from_numpy(self.td[idx]).to(device, non_blocking=True).float() if self.td is not None else None
        return xb, yb, tdb


def build_critic_v2(student):
    """Privileged value network observing normalized state, current force (3), and recent 0.5 s impulse (3)."""
    import torch
    from torch import nn

    class CriticV2(nn.Module):
        def __init__(self, st):
            super().__init__()
            self.register_buffer('mean', st.mean.clone())
            self.register_buffer('scale', st.scale.clone())
            self.net = nn.Sequential(
                nn.Linear(2304 + 6, 512), nn.Tanh(),
                nn.Linear(512, 256), nn.Tanh(),
                nn.Linear(256, 1),
            )

        def forward(self, raw, force_and_imp):
            norm = torch.clamp((raw[..., :2289] - self.mean) / self.scale, -10.0, 10.0)
            frc = force_and_imp[..., :3] / 100.0
            imp = force_and_imp[..., 3:6] / 50.0
            x = torch.cat((norm, raw[..., 2289:], frc, imp), dim=-1)
            return 100.0 * self.net(x)[..., 0]

    return CriticV2(student)


def main():
    from scripts.review_sampler import CONDITIONS, Tripwire, parse_mix, training_case

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--worlds', type=int, default=192)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--templates', type=int, default=64)
    p.add_argument('--horizon', type=int, default=1500)
    p.add_argument('--focus-horizon', type=int, default=340, help='horizon for focused pre-shove curriculum worlds')
    p.add_argument('--focus-prob', type=float, default=0.70, help='fraction of lateral/back/mixed episodes jumping near pulse 1')
    p.add_argument('--mix', default='calm:0.12,wind:0.20,lateral:0.20,back:0.23,mixed:0.25')
    p.add_argument('--lr', type=float, default=1.5e-6)
    p.add_argument('--temporal-lr-mult', type=float, default=4.0)
    p.add_argument('--prop-lr-scale', type=float, default=1.5)
    p.add_argument('--rec-lr-scale', type=float, default=0.25)
    p.add_argument('--critic-lr', type=float, default=3e-4)
    p.add_argument('--critic-warmup', type=int, default=18)
    p.add_argument('--sigma', type=float, default=0.14, help='isotropic per-group exploration std')
    p.add_argument('--syn-sigma', type=float, default=0.22, help='low-rank synergy exploration std')
    p.add_argument('--calm-syn-sigma', type=float, default=0.0, help='when >0, state-gate synergy std down to this value during calm forward walking')
    p.add_argument('--calm-iso-scale', type=float, default=0.78, help='isotropic std multiplier when calm')
    p.add_argument('--syn-block-len', type=int, default=1, help='when >1, use temporally coherent macro-synergy blocks of this many ticks')
    p.add_argument('--syn-modes', type=int, default=16)
    p.add_argument('--desat-weight', type=float, default=0.0, help='off-balance soft pre-tanh desaturation regularizer weight')
    p.add_argument('--desat-floor', type=float, default=-1.10, help='soft pre-tanh floor on active biomechanical groups when off-balance')
    p.add_argument('--rescue-npz', type=Path, default=None, help='closed-loop pre-tanh 138-group CEM rescue trajectories npz')
    p.add_argument('--rescue-weight', type=float, default=0.0, help='pre-tanh MSE distillation weight on --rescue-npz')
    p.add_argument('--rescue-batch', type=int, default=256)
    p.add_argument('--mocap-dir', type=Path, default=None, help='optional harvested martial-arts/dance/run mocap segments')
    p.add_argument('--mocap-syn-modes', type=int, default=12, help='extra synergy modes extracted from --mocap-dir')
    p.add_argument('--anchor-ckpt', default='', help='optional separate anchor checkpoint (e.g. pure graph-bal4)')
    p.add_argument('--bc-cache', type=Path, default=Path('/home/mark/tmp/human-fly/claude/bc-cache'))
    p.add_argument('--bc-extra', nargs='*', default=[])
    p.add_argument('--bc-rows', type=int, default=131072)
    p.add_argument('--bc-batch', type=int, default=256)
    p.add_argument('--bc-weight', type=float, default=1.5)
    p.add_argument('--calm-anchor', type=float, default=0.02)
    p.add_argument('--cloud-unthrottled', action='store_true', help='unpaced datacenter Linux GPU mode (refused on WSL2)')
    p.add_argument('--templates-npz', type=Path, default=None, help='pre-extracted walk_templates64.npz for fast startup')
    p.add_argument('--upgrade-sver8', action='store_true', help='upgrade skill_version=3 checkpoint to skill_version=8 (6.8 RMS anti-tetanic input guard)')
    p.add_argument('--upgrade-sver9', action='store_true', help='upgrade checkpoint to skill_version=9 (gated FlyWire recovery_decoder + sver9 triggers)')
    p.add_argument('--freeze-backbone', action='store_true', help='freeze calm walking backbone; train only skill_proposer/skill_basis/recovery_decoder on active gated ticks')
    p.add_argument('--anat-synergies', action='store_true', help='include 12 anatomical reciprocal limb/arm/core reflex synergy modes')
    p.add_argument('--omni-dirs', nargs='*', default=[], help='harvested omnidirectional mocap/rescue episode directories for SVD synergies + live excitation BC')
    p.add_argument('--omni-bc-weight', type=float, default=0.0, help='live excitation-space BC weight on --omni-dirs')
    p.add_argument('--omni-bc-batch', type=int, default=256)
    p.add_argument('--mixed-curriculum', action='store_true', help='Goldilocks mastery curriculum for focused 1/2-pulse mixed recovery')
    p.add_argument('--mixed-scale-start', type=float, default=1.0, help='progressive force-scale start for mixed episodes')
    p.add_argument('--mixed-scale-end', type=float, default=1.0, help='progressive force-scale end for mixed episodes')
    p.add_argument('--curriculum-up', type=float, default=0.58)
    p.add_argument('--curriculum-down', type=float, default=0.22)
    p.add_argument('--curriculum-step', type=float, default=0.05)
    p.add_argument('--force-ramp-iters', type=int, default=120)
    p.add_argument('--fall-penalty', type=float, default=22.0)
    p.add_argument('--brake-bonus', type=float, default=0.25, help='potential-based braking bonus right after shoves')
    p.add_argument('--swing-clear-bonus', type=float, default=0.0, help='bonus for high-clearance rapid recovery swing steps')
    p.add_argument('--toe-scuff-pen', type=float, default=0.0, help='penalty for low-toe scuff during rapid recovery swing')
    p.add_argument('--crossover-bonus', type=float, default=0.0, help='bonus for crossover step or hop on ipsilateral stance pushes')
    p.add_argument('--cap-step-bonus', type=float, default=0.0, help='omnidirectional 2D capture-point swing + landing bonus')
    p.add_argument('--back-step-bonus', type=float, default=0.0, help='backward catch-step swing and planted stance behind COM bonus')
    p.add_argument('--yaw-bonus', type=float, default=0.0, help='push-induced yaw arrest & heading alignment bonus')
    p.add_argument('--tilt-arrest-bonus', type=float, default=0.0, help='trunk roll/pitch arrest bonus')
    p.add_argument('--arm-react-bonus', type=float, default=0.0, help='outward arm spread/lift + counter-yaw/pitch arm swing bonus during balance loss')
    p.add_argument('--save-every', type=int, default=0, help='optional save interval in iterations (in addition to --save-minutes)')
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=256)
    p.add_argument('--pause-ms', type=float, default=9.0)
    p.add_argument('--substep-pause-ms', type=float, default=3.5)
    p.add_argument('--substep-chunk', type=int, default=5)
    p.add_argument('--target-kl', type=float, default=0.02)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--gamma', type=float, default=0.995)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--guard-calm-rate', type=float, default=0.12)
    p.add_argument('--guard-wind-rate', type=float, default=0.55)
    p.add_argument('--guard-episodes', type=int, default=60)
    p.add_argument('--guard-z', type=float, default=2.5)
    p.add_argument('--seed', type=int, default=82112855)
    p.add_argument('--seconds', type=float, default=1500.0)
    p.add_argument('--deadline', type=float, default=float('inf'))
    p.add_argument('--iterations', type=int, default=10**9)
    p.add_argument('--save-minutes', type=float, default=8.0)
    p.add_argument('--warp-limit', type=float, default=4.2e9)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()

    started = time.monotonic()
    mix = parse_mix(a.mix)
    warmup_guard = -(-a.horizon // a.steps)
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
    import torch
    from torch import nn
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
    from scripts.gpu_dapg import TRAIN_SOURCES, load_graph_student
    from scripts.ppo_finetune import pre_tanh
    from scripts.train_bc import loss_terms as bc_loss_terms

    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    arith = 'dense' if cuda else 'sparse'
    student = load_graph_student(a.init, arithmetic=arith)
    if a.upgrade_sver9:
        student.core.skill_version = 9
        student.core.config['skill_version'] = 9
        student.config['skill_version'] = 9
        student.core.skill_gate_thresh.fill_(1.25)
        student.core.skill_gate_scale.fill_(0.35)
        if getattr(student.core, 'recovery_decoder', None) is None:
            student.core.recovery_decoder = nn.Linear(len(student.core.output_nodes), student.core.control_dim, bias=False)
            nn.init.zeros_(student.core.recovery_decoder.weight)
    elif a.upgrade_sver8:
        student.core.skill_version = 8
        student.core.config['skill_version'] = 8
        student.config['skill_version'] = 8
    use_temporal = getattr(student, 'temporal_mode', None) == 'causal_delta_v1'

    # Load compact CPU BC bank BEFORE starting GPU VRAM heartbeat so disk I/O never stalls heartbeat
    bc_bank = None
    if a.bc_weight > 0 and a.bc_cache.exists():
        bc_bank = TemporalBCBank(
            a.bc_cache, a.bc_extra, a.bc_rows,
            student.mean.cpu().numpy(), student.scale.cpu().numpy(),
            a.seed + 11, use_temporal=use_temporal,
        )

    heartbeat = guard = None
    if cuda:
        from human_fly.vram_heartbeat import Heartbeat
        from scripts.benchmark_mjwarp import AllocationBudget
        heartbeat = Heartbeat(torch)
        if a.cloud_unthrottled:
            wdev = wp.get_device(a.device)
            guard = AllocationBudget(wdev.get_allocator(), int(max(a.warp_limit, 12e9)))
            wp.set_device_allocator(wdev, guard)
        else:
            limit = int(os.environ.get('HUMAN_FLY_TORCH_LIMIT_BYTES', '2200000000'))
            torch.cuda.set_per_process_memory_fraction(
                min(limit, 2_200_000_000) / torch.cuda.get_device_properties(0).total_memory, 0
            )
            wdev = wp.get_device(a.device)
            guard = AllocationBudget(wdev.get_allocator(), int(a.warp_limit))
            wp.set_device_allocator(wdev, guard)
            wp.set_mempool_release_threshold(wdev, 0)

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(int(rng.integers(2**62)))

    template_arrays, first = None, None
    if a.templates_npz is not None:
        model = mujoco.MjModel.from_binary_path(str(BODY))
        key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
        cmd_vec = rate_command('walk_forward', (1.0, 0.0), 1.0)
        helper = BalanceFeatures(model)
        wm, _ = put_pinned_model(model, mjw, wp)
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
            arrays = {name: wp.to_torch(v).clone() for name, v in world_arrays(one, wp)}
            template_arrays = {n: [v] for n, v in arrays.items()} if template_arrays is None else {
                n: template_arrays[n] + [arrays[n]] for n in arrays
            }
            first = first or d
    else:
        from human_fly.common_native_review import ReviewWorld
        from human_fly.teacher_distillation import state
        world = ReviewWorld()
        model = world.model
        key_ids = list(world.key_ids)
        cmd_vec = np.asarray(world.command, np.float32)
        helper = BalanceFeatures(model)
        wm, _ = put_pinned_model(model, mjw, wp)
        for _ in range(a.templates):
            seed, index = int(rng.choice(TRAIN_SOURCES)), int(rng.integers(50, 301))
            world.reset(seed, index=index, disturbance=None)
            d = mujoco.MjData(model)
            mujoco.mj_setState(model, d, state(model, world.data), mujoco.mjtState.mjSTATE_INTEGRATION)
            d.xfrc_applied[:] = 0
            mujoco.mj_fwdPosition(model, d)
            mujoco.mj_fwdVelocity(model, d)
            one = mjw.put_data(model, d, nworld=1, nconmax=128, njmax=512)
            wp.synchronize()
            arrays = {name: wp.to_torch(v).clone() for name, v in world_arrays(one, wp)}
            template_arrays = {n: [v] for n, v in arrays.items()} if template_arrays is None else {
                n: template_arrays[n] + [arrays[n]] for n in arrays
            }
            first = first or d
            if heartbeat is not None:
                heartbeat.beat()

    templates = {n: torch.cat(v) for n, v in template_arrays.items()}
    n = a.worlds
    wd = mjw.put_data(model, first, nworld=n, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=512_000_000)
    bank.reset(torch.arange(n, device=dev), torch.arange(n, device=dev) % a.templates)

    body_id = {model.body(i).name: i for i in range(model.nbody)}
    world_kind = ['calm'] * n
    staggered = [False] * n
    world_focus_mixed = [False] * n
    next_horizons = np.full(n, a.horizon, dtype=np.int64)
    # Precompute cumulative 0.5 s (25-tick) impulse & 2.0 s (100-tick) post-shove arrest mask per world
    recent_imp_sched = torch.zeros((n, a.horizon + 75, 3), dtype=torch.float32, device=dev)
    arrest_mask_sched = torch.zeros((n, a.horizon + 75), dtype=torch.float32, device=dev)
    cur_mixed_scale = [float(a.mixed_scale_start)]

    def make_world_schedule(i: int, init_stagger: int | None = None):
        cond = str(rng.choice(CONDITIONS, p=mix))
        tc = training_case(rng, cond)
        world_focus_mixed[i] = False
        if init_stagger is not None and init_stagger > 0:
            force, bodies = make_schedule(tc)
            if cond == 'mixed' and cur_mixed_scale[0] != 1.0:
                force = force * float(cur_mixed_scale[0])
            off = int(init_stagger)
            hz = max(64, a.horizon - off)
            staggered[i] = True
        elif a.mixed_curriculum and cond == 'mixed' and rng.random() < min(a.focus_prob, 0.85):
            force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            n_p = 1 if cur_mixed_scale[0] < 0.68 else (2 if cur_mixed_scale[0] < 0.90 else 3)
            t_p = int(rng.integers(12, 28))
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
                strength = float(rng.uniform(30.0, 180.0)) * float(cur_mixed_scale[0])
                if t_p + dur <= a.horizon:
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                    bodies[t_p:t_p + dur] = [body] * dur
                t_p += dur + int(rng.integers(100, 201))
            off = 0
            hz = min(a.horizon, 190 if n_p == 1 else (340 if n_p == 2 else 460))
            staggered[i] = True
            world_focus_mixed[i] = True
        else:
            force, bodies = make_schedule(tc)
            if cond == 'mixed' and cur_mixed_scale[0] != 1.0:
                force = force * float(cur_mixed_scale[0])
            if cond == 'mixed' and tc['pulses'] and rng.random() < min(a.focus_prob, 0.85):
                p_k = tc['pulses'][int(rng.integers(len(tc['pulses'])))]
                lead = int(rng.integers(14, 34))
                off = max(0, int(p_k['start_tick']) - lead)
                hz = min(a.horizon - off, max(420, int(a.focus_horizon * 1.4)))
                staggered[i] = True
            elif cond in ('lateral', 'back') and tc['pulses'] and rng.random() < a.focus_prob:
                p0 = int(tc['pulses'][0]['start_tick'])
                lead = int(rng.integers(14, 36))
                off = max(0, p0 - lead)
                hz = min(a.horizon, a.focus_horizon)
                staggered[i] = True  # exclude focused short-horizon episodes from 30s Tripwire counts
            else:
                off = 0
                hz = a.horizon
                staggered[i] = False
        if off > 0:
            force = np.concatenate((force[off:], np.zeros((off, 3))))
            bodies = list(bodies[off:]) + ['thoracic1'] * off
        world_kind[i] = cond
        next_horizons[i] = hz

        # Compute 25-tick rolling impulse (N*s) and 100-tick (2.0 s) post-shove arrest mask on CPU
        L = len(force)
        csum = np.vstack((np.zeros((1, 3)), np.cumsum(force * 0.02, axis=0)))
        idx_hi = np.arange(1, L + 1)
        idx_lo = np.maximum(0, idx_hi - 25)
        rimp = (csum[idx_hi] - csum[idx_lo]).astype(np.float32)
        fmag = np.linalg.norm(force[:, :2], axis=1) > 18.0
        # Active during >18 N shove and for 100 ticks (2.0 s) afterward
        conv = np.convolve(fmag.astype(np.int32), np.ones(101, dtype=np.int32), mode='full')[:L] > 0
        recent_imp_sched[i] = torch.from_numpy(rimp).to(dev)
        arrest_mask_sched[i] = torch.from_numpy(conv.astype(np.float32)).to(dev)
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

    init_offs = rng.integers(0, a.horizon // 2, n)
    f0, b0 = schedules(torch.arange(n), init_offs)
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

    student = student.to(dev)
    anchor_path = a.anchor_ckpt if a.anchor_ckpt else a.init
    anchor = load_graph_student(anchor_path, arithmetic=arith).to(dev).eval()
    if a.upgrade_sver8:
        anchor.core.skill_version = 8
        anchor.core.config['skill_version'] = 8
        anchor.config['skill_version'] = 8
    for q in anchor.parameters():
        q.requires_grad_(False)

    arm_kw = ('delt', 'supsp', 'infsp', 'subsc', 'tmin', 'tmaj', 'pecm', 'lat', 'corb', 'tri', 'bic', 'bra', 'brd', 'anc', 'trap', 'serr')
    rib_kw = ('extic', 'intic')
    w_np = np.ones(700, dtype=np.float32) * 0.70
    w_np[:100] = 3.0
    for ai in range(100, 700):
        anm = model.actuator(ai).name.lower()
        if any(k in anm for k in arm_kw):
            w_np[ai] = 2.5
        elif any(k in anm for k in rib_kw):
            w_np[ai] = 0.12
    w_np *= 700.0 / float(w_np.sum())
    bc_weights = torch.from_numpy(w_np).to(dev)

    omni_x = omni_td = omni_y = None
    if a.omni_dirs:
        from human_fly.common_students import causal_delta_episode_np
        mean_np = student.mean.detach().cpu().numpy()
        scale_np = student.scale.detach().cpu().numpy()
        ox, oy, otd = [], [], []
        for d_str in a.omni_dirs:
            dp = Path(d_str)
            if not dp.exists():
                continue
            for f_npz in sorted(dp.glob('*.npz')):
                with np.load(f_npz) as dz:
                    if len(dz['raw']) == 0:
                        continue
                    raw_ep = dz['raw'].astype(np.float32)
                    ox.append(raw_ep)
                    oy.append(dz['label'].astype(np.float32))
                    if use_temporal:
                        nx_ep = raw_ep.copy()
                        nx_ep[:, :2289] = np.clip((nx_ep[:, :2289] - mean_np) / scale_np, -10.0, 10.0)
                        otd.append(causal_delta_episode_np(nx_ep.astype(np.float16)).astype(np.float32))
        if ox:
            ox_all = np.concatenate(ox)
            oy_all = np.concatenate(oy)
            if len(ox_all) > 12000:
                sel = rng.choice(len(ox_all), size=12000, replace=False)
                ox_all, oy_all = ox_all[sel], oy_all[sel]
                otd_all = np.concatenate(otd)[sel] if (use_temporal and otd) else None
            else:
                otd_all = np.concatenate(otd) if (use_temporal and otd) else None
            omni_x = torch.from_numpy(ox_all).to(dev)
            omni_y = torch.from_numpy(oy_all).to(dev)
            omni_td = torch.from_numpy(otd_all).to(dev) if otd_all is not None else None
            print(json.dumps(dict(omni_rows_loaded=int(len(omni_x)))), flush=True)

    syn_parts = []
    if a.anat_synergies and a.syn_sigma > 0.0:
        anat_rows = []
        def _add_anat(pos_idx, neg_idx):
            v = np.zeros(138, dtype=np.float32)
            for pi, pw in pos_idx:
                v[pi] = float(pw)
            for ni, nw in neg_idx:
                v[ni] = -float(nw)
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-6:
                anat_rows.append(v / nrm)
        _add_anat([(9, 1.0), (3, 0.9), (19, 0.8)], [(13, 0.9), (16, 0.5)])
        _add_anat([(31, 1.0), (25, 0.9), (41, 0.8)], [(35, 0.9), (38, 0.5)])
        _add_anat([(13, 1.0), (16, 0.8), (17, 0.7), (19, 0.8)], [(9, 0.8)])
        _add_anat([(35, 1.0), (38, 0.8), (39, 0.7), (41, 0.8)], [(31, 0.8)])
        _add_anat([(10, 1.0), (11, 0.9), (15, 0.8)], [(0, 0.9), (1, 0.9), (2, 0.7), (12, 0.7)])
        _add_anat([(32, 1.0), (33, 0.9), (37, 0.8)], [(22, 0.9), (23, 0.9), (24, 0.7), (34, 0.7)])
        _add_anat([(21, 1.0), (18, 0.9), (8, 0.8), (9, 0.8), (10, 0.7)], [(3, 0.4)])
        _add_anat([(43, 1.0), (40, 0.9), (30, 0.8), (31, 0.8), (32, 0.7)], [(25, 0.4)])
        _add_anat([(47, 1.0), (70, 1.0), (49, 0.9), (72, 0.9), (46, 0.6), (69, 0.6),
                   (103, 0.7), (127, 0.7), (110, 0.7), (134, 0.7)], [(44, 0.4), (67, 0.4)])
        _add_anat([(46, 1.0), (69, 1.0), (53, 0.8), (54, 0.8), (76, 0.8), (77, 0.8), (57, 0.6), (80, 0.6)],
                  [(48, 0.9), (71, 0.9), (44, 0.7), (45, 0.7), (67, 0.7), (68, 0.7), (55, 0.6), (78, 0.6)])
        _add_anat([(46, 1.0), (54, 0.8), (71, 1.0), (68, 0.8), (121, 0.8), (98, 0.8)],
                  [(69, 1.0), (77, 0.8), (48, 1.0), (45, 0.8), (97, 0.8), (122, 0.8)])
        _add_anat([(90, 1.0), (114, 1.0), (97, 0.8), (121, 0.8), (98, 0.7), (122, 0.7)],
                  [(91, 0.8), (92, 0.8), (96, 0.7), (115, 0.8), (116, 0.8), (120, 0.7)])
        # Mode 12: asymmetric lateral arm fling (R out vs L in)
        _add_anat([(47, 1.0), (49, 0.9), (46, 0.7), (103, 0.7), (110, 0.6)],
                  [(70, 1.0), (72, 0.9), (69, 0.7), (127, 0.7), (134, 0.6)])
        # Mode 13: trunk lateral side-bend (R vs L)
        _add_anat([(93, 1.0), (94, 0.9), (95, 0.8), (97, 0.7), (98, 0.7)],
                  [(117, 1.0), (118, 0.9), (119, 0.8), (121, 0.7), (122, 0.7)])
        syn_parts.append(torch.tensor(np.asarray(anat_rows, dtype=np.float32), device=dev))

    if omni_x is not None and a.syn_modes > 0 and a.syn_sigma > 0.0:
        with torch.no_grad():
            sub_n = min(3072, len(omni_x))
            pm_o = _chunked_pre_tanh(anchor, omni_x[:sub_n], temporal=(omni_td[:sub_n] if omni_td is not None else None))
            diff_o = torch.atanh(omni_y[:sub_n].clamp(-0.985, 0.985)) - pm_o
            diff_o[:, [112, 113, 136, 137]] = 0.0
            diff_o = diff_o - diff_o.mean(dim=0, keepdim=True)
            _, _, vh_o = torch.linalg.svd(diff_o, full_matrices=False)
            syn_parts.append(vh_o[:min(a.syn_modes, len(vh_o))].contiguous())

    syn_basis = None
    if bc_bank is not None:
        with torch.no_grad():
            px, py, ptd = bc_bank.sample(min(3072, len(bc_bank.x)), torch.device('cpu'), extra_only=True)
            anchor_temp = ptd if getattr(anchor, 'temporal_mode', None) == 'causal_delta_v1' else None
            pm = _chunked_pre_tanh(anchor, px, temporal=anchor_temp)
            act_a = torch.tanh(pm)
            exc = torch.sigmoid(5.0 * (act_a - 0.5))
            sens = (5.0 * exc * (1.0 - exc) * (1.0 - act_a.square())).mean(0)
            rel_scale = (sens / sens.median().clamp_min(1e-3)).sqrt().clamp(0.45, 1.45)
            iso_std = a.sigma * rel_scale
            if (a.syn_modes > 0 or a.mocap_syn_modes > 0) and a.syn_sigma > 0.0:
                b_ex = extract_combined_synergy_basis(
                    anchor, px, py, k_modes=a.syn_modes, temporal=anchor_temp,
                    mocap_dir=a.mocap_dir, mocap_modes=a.mocap_syn_modes,
                )
                if b_ex is not None:
                    syn_parts.append(b_ex)
            del px, py, ptd, pm, act_a, exc
            if cuda:
                torch.cuda.empty_cache()
    else:
        iso_std = torch.full((138,), a.sigma, device=dev)

    if syn_parts:
        stacked_syn = torch.cat(syn_parts, dim=0)
        q_syn, _ = torch.linalg.qr(stacked_syn.T, mode='reduced')
        syn_basis = q_syn.T.contiguous()

    rescue_x = rescue_td = rescue_u = None
    if a.rescue_npz is not None and a.rescue_npz.exists():
        with np.load(a.rescue_npz) as rz:
            rescue_x = torch.from_numpy(rz['raw'].astype(np.float32)).to(dev)
            rescue_u = torch.from_numpy(rz['u_target'].astype(np.float32)).to(dev)
            if use_temporal and 'temporal' in rz.files:
                rescue_td = torch.from_numpy(rz['temporal'].astype(np.float32)).to(dev)
            print(json.dumps(dict(rescue_rows_loaded=int(len(rescue_x)))), flush=True)

    if a.syn_block_len > 1 and syn_basis is not None and a.syn_sigma > 0.0:
        dist = BlockSynergyDistribution(
            iso_std, syn_basis, syn_std=a.syn_sigma,
            calm_syn_std=a.calm_syn_sigma, block_len=a.syn_block_len, calm_iso_scale=a.calm_iso_scale,
        )
    elif a.calm_syn_sigma > 0.0:
        dist = StateGatedSynergyDistribution(
            iso_std, syn_basis, syn_std=a.syn_sigma, calm_syn_std=a.calm_syn_sigma, calm_iso_scale=a.calm_iso_scale,
        )
    else:
        dist = SynergyDistribution(iso_std, syn_basis, syn_std=a.syn_sigma)
    is_block_dist = isinstance(dist, BlockSynergyDistribution)
    desat_idx = torch.tensor(
        list(range(0, 59)) + list(range(67, 82)) + list(range(90, 112)) + list(range(114, 136)),
        device=dev, dtype=torch.long,
    )
    critic = build_critic_v2(student).to(dev)
    gi = student.group_index.to(dev)

    if a.freeze_backbone:
        for q in student.parameters():
            q.requires_grad_(False)
        prop_params, rec_params = [], []
        for m_name in ('skill_proposer', 'skill_basis'):
            mod = getattr(student.core, m_name, None)
            if mod is not None:
                for q in mod.parameters():
                    q.requires_grad_(True)
                prop_params.extend(list(mod.parameters()))
        rec_mod = getattr(student.core, 'recovery_decoder', None)
        if rec_mod is not None:
            for q in rec_mod.parameters():
                q.requires_grad_(True)
            rec_params.extend(list(rec_mod.parameters()))
        params = prop_params + rec_params
        if not params:
            raise ValueError('--freeze-backbone requires skill_proposer/skill_basis/recovery_decoder')
        groups = []
        if prop_params:
            groups.append(dict(params=prop_params, lr=a.lr * a.prop_lr_scale, lr_scale=a.prop_lr_scale))
        if rec_params:
            groups.append(dict(params=rec_params, lr=a.lr * a.rec_lr_scale, lr_scale=a.rec_lr_scale))
        popt = torch.optim.Adam(groups)
    else:
        fast_mods = []
        if use_temporal and student.core.temporal_encoder is not None:
            fast_mods.extend(list(student.core.temporal_encoder.parameters()))
        if getattr(student.core, 'skill_proposer', None) is not None:
            fast_mods.extend(list(student.core.skill_proposer.parameters()))
        if getattr(student.core, 'skill_basis', None) is not None:
            fast_mods.extend(list(student.core.skill_basis.parameters()))
        if getattr(student.core, 'recovery_decoder', None) is not None:
            fast_mods.extend(list(student.core.recovery_decoder.parameters()))
        if fast_mods:
            t_ids = {id(q) for q in fast_mods}
            b_params = [q for q in student.parameters() if id(q) not in t_ids]
            params = b_params + fast_mods
            popt = torch.optim.Adam([
                dict(params=b_params, lr=a.lr, lr_scale=1.0),
                dict(params=fast_mods, lr=a.lr * a.temporal_lr_mult, lr_scale=a.temporal_lr_mult),
            ])
        else:
            params = list(student.parameters())
            popt = torch.optim.Adam([dict(params=params, lr=a.lr, lr_scale=1.0)])
    copt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)

    (a.out / 'config.json').write_text(json.dumps(
        dict({k: str(v) for k, v in vars(a).items()}, versions=versions,
             use_temporal=use_temporal, synergy_modes=(0 if syn_basis is None else int(syn_basis.shape[0]))),
        indent=2,
    ))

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
    use_foot_shaping = any(x > 0.0 for x in (a.swing_clear_bonus, a.toe_scuff_pen, a.crossover_bonus,
                                             a.cap_step_bonus, a.back_step_bonus, a.yaw_bonus, a.tilt_arrest_bonus, a.arm_react_bonus))

    class Wrapped:
        def _obs(self, raw):
            t_clamp = backend.ticks.clamp_max(backend.force.shape[1] - 1)
            frc = backend.force[backend.rows, t_clamp]
            imp = recent_imp_sched[backend.rows, t_clamp]
            return torch.cat((raw, frc, imp), dim=1)  # 2304 + 6 = 2310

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
            yaw_sin_now = (obs[:, 3] / hn_now).abs()
            back_retreat = (v_com_xy[:, 0] < -0.05) | (p_cap[:, 0] < torch.minimum(sup_r[:, 0], sup_l[:, 0]) - 0.06)
            balance_lost = (cur_dist_cap > 0.20) | (backend.mechanics['upright'] < 0.92) | back_retreat | (yaw_sin_now > 0.32)

            if bool((in_arrest | balance_lost).any()):
                vel_pen = (0.8 - backend.reward_terms['velocity']).clamp_min(0.0)
                ang_pen = (-backend.reward_terms['excess_net_angular_momentum']).clamp_min(0.0)
                refund_w = torch.where(balance_lost, torch.full_like(r, 1.0), torch.full_like(r, 0.85))
                ang_w = torch.where(balance_lost, torch.full_like(r, 1.0), torch.full_like(r, 0.80))
                refund = refund_w * vel_pen + ang_w * ang_pen
                brake = a.brake_bonus * (prev_speed_err - cur_err).clamp(-0.6, 0.6) * ((prev_speed_err > 0.45) & (~balance_lost)).float()
                r = torch.where((in_arrest | balance_lost) & upright_ok, r + refund + brake, r)

            if use_foot_shaping:
                foot_adj = torch.zeros_like(r)
                if a.toe_scuff_pen > 0.0:
                    need_step = (cur_err > 0.28) | (cur_dist_cap > 0.16)
                    scuff_r = (l_stance & (r_spd > 0.70)).float() * ((0.030 - hr_toe) / 0.030).clamp(0.0, 1.0)
                    scuff_l = (r_stance & (l_spd > 0.70)).float() * ((0.030 - hl_toe) / 0.030).clamp(0.0, 1.0)
                    foot_adj = foot_adj - a.toe_scuff_pen * (scuff_r + scuff_l) * need_step.float()

                if a.swing_clear_bonus > 0.0:
                    err_dir = err_xy / cur_err[:, None].clamp_min(1e-4)
                    adv_r = ((vr_xy - v_com_xy) * err_dir).sum(dim=1).clamp(0.0, 2.2) * (l_stance & (hr_toe > 0.044)).float()
                    adv_l = ((vl_xy - v_com_xy) * err_dir).sum(dim=1).clamp(0.0, 2.2) * (r_stance & (hl_toe > 0.044)).float()
                    foot_adj = foot_adj + a.swing_clear_bonus * torch.maximum(adv_r, adv_l) * (cur_err > 0.38).float()

                if a.cap_step_bonus > 0.0:
                    u_to_cap_l = (p_cap - cur_tl[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tl[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
                    u_to_cap_r = (p_cap - cur_tr[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tr[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
                    clr_l_cap = ((hl_toe - 0.038) / 0.045).clamp(0.0, 1.0)
                    clr_r_cap = ((hr_toe - 0.038) / 0.045).clamp(0.0, 1.0)
                    cap_sw_l = (r_stance & (~l_stance) & (d_cap_r > 0.16)).float() * clr_l_cap * (vl_xy * u_to_cap_l).sum(dim=1).clamp(0.0, 2.8)
                    cap_sw_r = (l_stance & (~r_stance) & (d_cap_l > 0.16)).float() * clr_r_cap * (vr_xy * u_to_cap_r).sum(dim=1).clamp(0.0, 2.8)
                    cap_land = ((prev_dist_cap > 0.18) & (r_stance | l_stance)).float() * (prev_dist_cap - cur_dist_cap).clamp(-0.12, 0.35) * 2.2
                    foot_adj = foot_adj + a.cap_step_bonus * (0.55 * torch.maximum(cap_sw_l, cap_sw_r) + cap_land)

                if a.back_step_bonus > 0.0:
                    bk_sw_l = (r_stance & (~l_stance)).float() * ((hl_toe - 0.030) / 0.045).clamp(0.0, 1.0) * (v_com_xy[:, 0] - vl_xy[:, 0]).clamp(0.0, 2.6)
                    bk_sw_r = (l_stance & (~r_stance)).float() * ((hr_toe - 0.030) / 0.045).clamp(0.0, 1.0) * (v_com_xy[:, 0] - vr_xy[:, 0]).clamp(0.0, 2.6)
                    bk_plant = (r_stance | l_stance).float() * (com_xy[:, 0] - torch.minimum(sup_r[:, 0], sup_l[:, 0]) - 0.06).clamp(0.0, 0.40) * 1.8
                    foot_adj = foot_adj + a.back_step_bonus * back_retreat.float() * (0.55 * torch.maximum(bk_sw_l, bk_sw_r) + bk_plant)

                if a.crossover_bonus > 0.0:
                    span = cur_cr[:, :2] - cur_cl[:, :2]
                    u_out_r = span / torch.linalg.vector_norm(span, dim=1, keepdim=True).clamp_min(1e-3)
                    u_out_l = -u_out_r
                    ipsi_r = r_stance & (~l_stance) & (((p_cap - cur_cr[:, :2]) * u_out_r).sum(dim=1) > 0.05)
                    ipsi_l = l_stance & (~r_stance) & (((p_cap - cur_cl[:, :2]) * u_out_l).sum(dim=1) > 0.05)
                    cross_l = ((vl_xy - v_com_xy) * u_out_r).sum(dim=1).clamp(0.0, 2.5) * (ipsi_r & (hl_toe > 0.040)).float()
                    cross_r = ((vr_xy - v_com_xy) * u_out_l).sum(dim=1).clamp(0.0, 2.5) * (ipsi_l & (hr_toe > 0.040)).float()
                    hop = ((~r_stance) & (~l_stance) & ((cur_err > 0.55) | (cur_dist_cap > 0.24)) & (backend.mechanics['pelvis_height'] > 0.72)).float() * 0.45
                    foot_adj = foot_adj + a.crossover_bonus * (cross_l + cross_r + hop)

                if a.yaw_bonus > 0.0:
                    cur_yaw_err = yaw_sin_now + 0.22 * obs[:, 91].abs()
                    yaw_prog = (prev_yaw_err - cur_yaw_err).clamp(-0.25, 0.25) * 4.0 * (prev_yaw_err > 0.18).float()
                    yaw_pen = -0.15 * (yaw_sin_now - 0.32).clamp_min(0.0) * (~in_arrest).float()
                    foot_adj = foot_adj + a.yaw_bonus * yaw_prog + yaw_pen
                    prev_yaw_err = cur_yaw_err.detach()

                if a.tilt_arrest_bonus > 0.0:
                    cur_tilt_err = (1.0 - backend.mechanics['upright']) + 0.16 * torch.hypot(obs[:, 89], obs[:, 90])
                    tilt_prog = (prev_tilt_err - cur_tilt_err).clamp(-0.20, 0.28) * 4.5 * (prev_tilt_err > 0.06).float()
                    foot_adj = foot_adj + a.tilt_arrest_bonus * tilt_prog
                    prev_tilt_err = cur_tilt_err.detach()

                if a.arm_react_bonus > 0.0:
                    cur_pelv = xpos_live[:, pelv_id]
                    c_h, s_h = obs[:, 1] / hn_now, obs[:, 3] / hn_now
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
            if is_block_dist:
                dist.reset_worlds(indices)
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

    rollout_uids = []
    rollout_gates = []

    def act(obs, memory):
        with torch.no_grad():
            raw = obs[:, :2304]
            if use_temporal:
                d_feat, next_mem = causal_delta_step(student.normalize(raw), memory)
                m = pre_tanh(student, raw, temporal=d_feat)
            else:
                m = pre_tanh(student, raw)
                next_mem = None
            act_step = None
            if a.freeze_backbone:
                g_step = getattr(student.core, '_last_sk_gate', None)
                g_vec = g_step[:, 0].detach().clone() if g_step is not None else raw.new_zeros(len(raw))
                rollout_gates.append(g_vec)
                act_step = g_vec > 0.01
            if is_block_dist:
                u, uid = dist.sample_step(m, raw=obs, force_active=act_step)
                rollout_uids.append(uid)
                logp = m.new_zeros(len(raw))
            else:
                u = dist.sample(m, raw=obs)
                logp = dist.log_prob(m, u, raw=obs)
            v = critic(raw, obs[:, 2304:2310])
        return PolicyOutput(u, logp, v, memory=next_mem)

    def value_fn(obs):
        with torch.no_grad():
            return critic(obs[:, :2304], obs[:, 2304:2310])

    def _calm_and_desat(m_pred, obs_sub, mem_sub):
        calm_m = _is_calm_obs(obs_sub).float()
        if a.calm_anchor > 0.0 and float(calm_m.sum()) > 0:
            with torch.no_grad():
                m0 = pre_tanh(anchor, obs_sub[:, :2304], memory=(mem_sub if getattr(anchor, 'temporal_mode', None) == 'causal_delta_v1' else None))
            anc_v = ((m_pred - m0).square().mean(1) * calm_m).mean()
        else:
            anc_v = m_pred.new_tensor(0.0)
        if a.desat_weight > 0.0:
            m_act = m_pred[:, desat_idx]
            off_bal = 1.0 - calm_m
            desat_v = (((a.desat_floor - m_act).clamp_min(0.0).square() + (m_act - 2.4).clamp_min(0.0).square()).mean(dim=1) * off_bal).mean()
        else:
            desat_v = m_pred.new_tensor(0.0)
        return anc_v, desat_v

    init_mem = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32) if use_temporal else None
    frontier = Frontier(env._obs(backend.observation), backend.ticks.clone(), torch.zeros(n, device=dev, dtype=torch.int64), memory=init_mem)
    log = (a.out / 'metrics.jsonl').open('a')
    last_save = time.monotonic()
    trip = Tripwire(a.guard_calm_rate, a.guard_wind_rate, max(a.guard_episodes, 1), z=a.guard_z)
    lr_mult, reverted = 1.0, 0
    it, total = 0, 0
    mf_n, mf_surv = 0, 0
    saved_last = [None]

    def save(tag):
        saved_last[0] = it
        if heartbeat is not None:
            heartbeat.beat()
        sd_cpu = {k: v.detach().cpu() for k, v in student.state_dict().items()}
        save_cfg = dict(student.config, graph_arithmetic='sparse')
        torch.save(
            dict(learner=dict(config=save_cfg, state_dict=sd_cpu), init=a.init, iteration=it, steps=total),
            a.out / f'student-{tag}.pt',
            _use_new_zipfile_serialization=False,
        )
        if heartbeat is not None:
            heartbeat.beat()
        ratio, detail = trip.rate()
        with (a.out / 'saves.jsonl').open('a') as f:
            f.write(json.dumps(dict(iteration=it, guard_rate=ratio, guard=detail)) + '\n')

    try:
        while (it < a.iterations and time.monotonic() - started < a.seconds
               and time.time() < a.deadline and not (a.out / 'STOP').exists()):
            t0 = time.monotonic()
            finished.clear()
            student.eval()
            if is_block_dist:
                dist.start_rollout(n, dev, torch.float32)
                rollout_uids.clear()
            if a.freeze_backbone:
                rollout_gates.clear()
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
            obs = d['observation'].reshape(-1, d['observation'].shape[-1])
            mem_flat = d['memory'].reshape(-1, TEMPORAL_MEM_DIM) if use_temporal else None
            u, old = d['action'].reshape(-1, 138), d['log_prob'].reshape(-1)
            adv, ret = d['advantage'].reshape(-1), d['return'].reshape(-1)
            nadv = (adv - adv.mean()) / (adv.std() + 1e-8)
            m_total = len(obs)
            total += m_total
            gate_flat = torch.stack(rollout_gates, dim=0).reshape(-1) if (a.freeze_backbone and rollout_gates) else None
            act_tick_mask = (gate_flat > 0.01) if gate_flat is not None else None
            active_frac_val = (None if act_tick_mask is None else round(float(act_tick_mask.float().mean()), 4))
            stats = dict(pl=0.0, vl=0.0, bc=0.0, anchor=0.0, desat=0.0, kl=0.0, clipfrac=0.0)
            counts = dict(critic=0, actor=0)
            stop = False
            t1 = time.monotonic()
            student.train()

            c_epochs = 6 if it < a.critic_warmup else a.epochs
            for _ in range(c_epochs):
                order = torch.randperm(m_total, device=dev)
                n_chunks = -(-m_total // a.minibatch)
                for ci, s0 in enumerate(range(0, m_total, a.minibatch), 1):
                    if (ci - 1) % 4 == 0:
                        pacer.mark_start()
                    idx = order[s0:s0 + a.minibatch]
                    vloss = 0.5 * ((critic(obs[idx, :2304], obs[idx, 2304:2310]) - ret[idx]) / 100.0).square().mean()
                    copt.zero_grad()
                    vloss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    copt.step()
                    stats['vl'] += float(vloss.detach())
                    counts['critic'] += 1
                    if ci % 4 == 0 or ci == n_chunks:
                        pacer.sync_and_yield(substep=True)
                if heartbeat is not None:
                    heartbeat.beat()

            if it >= a.critic_warmup:
                if a.freeze_backbone and act_tick_mask is not None and bool(act_tick_mask.any()):
                    act_adv = adv[act_tick_mask]
                    nadv = (adv - act_adv.mean()) / (act_adv.std() + 1e-8)
                run_actor_epochs = True
                if is_block_dist:
                    b_fidx, b_valid, b_counts = BlockSynergyDistribution.pack_blocks(torch.stack(rollout_uids, dim=0), dist.block_len)
                    cm_flat = dist.is_calm(obs)
                    if a.freeze_backbone and act_tick_mask is not None:
                        cm_flat = cm_flat & (~act_tick_mask)
                    mb_blocks = max(16, a.minibatch // dist.block_len)
                    n_blocks = len(b_counts)
                    if a.freeze_backbone and gate_flat is not None:
                        act_b_mask = (b_valid & (gate_flat[b_fidx] > 0.01)).any(dim=1)
                        sel_blocks = torch.nonzero(act_b_mask).flatten()
                    else:
                        sel_blocks = torch.arange(n_blocks, device=dev)
                    n_sel = len(sel_blocks)
                    run_actor_epochs = (n_sel > 0)
                    if run_actor_epochs:
                        total_sel_ticks = int(b_counts[sel_blocks].sum())
                        old_block_lp = torch.zeros(n_blocks, device=dev, dtype=torch.float32)
                        with torch.no_grad():
                            for s0 in range(0, n_sel, mb_blocks):
                                mb = sel_blocks[s0:s0 + mb_blocks]
                                fidx_mb, valid_mb = b_fidx[mb], b_valid[mb]
                                valid_flat = fidx_mb[valid_mb]
                                raw_v = obs[valid_flat, :2304]
                                mem_v = mem_flat[valid_flat] if mem_flat is not None else None
                                m_v = pre_tanh(student, raw_v, memory=mem_v)
                                m_b = m_v.new_zeros((len(mb), dist.block_len, 138))
                                m_b[valid_mb] = m_v
                                old_block_lp[mb] = dist.block_log_prob(m_b, u[fidx_mb], cm_flat[fidx_mb], valid_mb)
                        kl_b_idx = sel_blocks[torch.randperm(n_sel, device=dev)[:max(32, 2048 // dist.block_len)]]
                        old_m_kl_parts = []
                        with torch.no_grad():
                            for s0 in range(0, len(kl_b_idx), mb_blocks):
                                ch_b = kl_b_idx[s0:s0 + mb_blocks]
                                fidx_ch, valid_ch = b_fidx[ch_b], b_valid[ch_b]
                                vf_ch = fidx_ch[valid_ch]
                                raw_v = obs[vf_ch, :2304]
                                mem_v = mem_flat[vf_ch] if mem_flat is not None else None
                                m_v = pre_tanh(student, raw_v, memory=mem_v)
                                m_b = m_v.new_zeros((len(ch_b), dist.block_len, 138))
                                m_b[valid_ch] = m_v
                                old_m_kl_parts.append(m_b)
                        old_m_kl = torch.cat(old_m_kl_parts, dim=0) if old_m_kl_parts else obs.new_zeros((0, dist.block_len, 138))
                else:
                    if a.freeze_backbone and act_tick_mask is not None:
                        sel_ticks = torch.nonzero(act_tick_mask).flatten()
                        n_sel_ticks = len(sel_ticks)
                        run_actor_epochs = (n_sel_ticks > 0)
                        kl_idx = sel_ticks[torch.randperm(n_sel_ticks, device=dev)[:2048]] if run_actor_epochs else sel_ticks
                    else:
                        sel_ticks = torch.arange(m_total, device=dev)
                        n_sel_ticks = m_total
                        kl_idx = torch.randperm(m_total, device=dev)[:2048]
                for _ in range(a.epochs if run_actor_epochs else 0):
                    if stop:
                        break
                    backup = [q.detach().clone() for q in params]
                    popt.zero_grad()
                    if is_block_dist:
                        b_order = sel_blocks[torch.randperm(n_sel, device=dev)]
                        for s0 in range(0, n_sel, mb_blocks):
                            pacer.mark_start()
                            mb = b_order[s0:s0 + mb_blocks]
                            fidx_mb, valid_mb = b_fidx[mb], b_valid[mb]
                            n_valid_b = b_counts[mb].to(torch.float32)
                            valid_flat = fidx_mb[valid_mb]
                            obs_v = obs[valid_flat]
                            mem_v = mem_flat[valid_flat] if mem_flat is not None else None
                            m_v = pre_tanh(student, obs_v[:, :2304], memory=mem_v)
                            m_b = m_v.new_zeros((len(mb), dist.block_len, 138))
                            m_b[valid_mb] = m_v
                            lp_b = dist.block_log_prob(m_b, u[fidx_mb], cm_flat[fidx_mb], valid_mb)
                            log_ratio = (lp_b - old_block_lp[mb]).clamp(-10.0, 10.0)
                            ratio = log_ratio.exp()
                            adv_b = (valid_mb.float() * nadv[fidx_mb]).sum(dim=1) / n_valid_b
                            w_in_mb = n_valid_b / n_valid_b.sum()
                            surr = (w_in_mb * torch.min(ratio * adv_b, ratio.clamp(1.0 - a.clip, 1.0 + a.clip) * adv_b)).sum()
                            anc, desat = _calm_and_desat(m_v, obs_v, mem_v)
                            w = len(valid_flat) / total_sel_ticks
                            loss_chunk = (-surr + a.calm_anchor * anc + a.desat_weight * desat) * w
                            loss_chunk.backward()
                            with torch.no_grad():
                                stats['clipfrac'] += w * float((w_in_mb * ((ratio - 1.0).abs() > a.clip).float()).sum())
                                stats['pl'] += w * float(-surr.detach())
                                stats['anchor'] += w * float(anc.detach())
                                stats['desat'] += w * float(desat.detach())
                            pacer.sync_and_yield(substep=False)
                    else:
                        order = sel_ticks[torch.randperm(n_sel_ticks, device=dev)]
                        for s0 in range(0, n_sel_ticks, a.minibatch):
                            pacer.mark_start()
                            idx = order[s0:s0 + a.minibatch]
                            obs_b = obs[idx]
                            mem_b = mem_flat[idx] if mem_flat is not None else None
                            m = pre_tanh(student, obs_b[:, :2304], memory=mem_b)
                            logp = dist.log_prob(m, u[idx], raw=obs_b)
                            ratio = (logp - old[idx]).clamp(-10.0, 10.0).exp()
                            surr = torch.min(ratio * nadv[idx], ratio.clamp(1.0 - a.clip, 1.0 + a.clip) * nadv[idx]).mean()
                            anc, desat = _calm_and_desat(m, obs_b, mem_b)
                            w = len(idx) / n_sel_ticks
                            loss_chunk = (-surr + a.calm_anchor * anc + a.desat_weight * desat) * w
                            loss_chunk.backward()
                            with torch.no_grad():
                                stats['clipfrac'] += w * float(((ratio - 1.0).abs() > a.clip).float().mean())
                                stats['pl'] += w * float(-surr.detach())
                                stats['anchor'] += w * float(anc.detach())
                                stats['desat'] += w * float(desat.detach())
                            pacer.sync_and_yield(substep=False)

                    if bc_bank is not None and a.bc_weight > 0.0:
                        pacer.mark_start()
                        xb, yb, tdb = bc_bank.sample(a.bc_batch, dev)
                        act_mse, exc_mse = bc_loss_terms(student, xb, yb, bc_weights, temporal=tdb)
                        bc_loss = act_mse + exc_mse
                        (a.bc_weight * bc_loss).backward()
                        stats['bc'] += float(bc_loss.detach())
                        pacer.sync_and_yield(substep=False)

                    if omni_x is not None and a.omni_bc_weight > 0.0:
                        pacer.mark_start()
                        oidx = torch.randint(0, len(omni_x), (min(a.omni_bc_batch, len(omni_x)),), device=dev)
                        ox_b = omni_x[oidx]
                        oy_b = omni_y[oidx][:, gi]
                        otd_b = omni_td[oidx] if omni_td is not None else None
                        om_u = pre_tanh(student, ox_b, temporal=otd_b)
                        om_pred = torch.tanh(om_u)[:, gi]
                        # Pure excitation-space MSE so inactive muscles are never forced down into -3.5 saturation!
                        om_exc = ((torch.sigmoid(5.0 * (om_pred - 0.5)) - torch.sigmoid(5.0 * (oy_b - 0.5))).square() * bc_weights).sum() / (700 * len(ox_b))
                        (a.omni_bc_weight * om_exc).backward()
                        stats['bc'] += float(om_exc.detach())
                        pacer.sync_and_yield(substep=False)

                    if rescue_x is not None and a.rescue_weight > 0.0 and len(rescue_x) > 0:
                        pacer.mark_start()
                        ridx = torch.randint(0, len(rescue_x), (min(a.rescue_batch, len(rescue_x)),), device=dev)
                        rx_b = rescue_x[ridx]
                        ru_b = rescue_u[ridx]
                        rtd_b = rescue_td[ridx] if rescue_td is not None else None
                        rm_pred = pre_tanh(student, rx_b, temporal=rtd_b)
                        r_loss = (rm_pred - ru_b).square().mean()
                        (a.rescue_weight * r_loss).backward()
                        stats['bc'] += float(r_loss.detach())
                        pacer.sync_and_yield(substep=False)

                    nn.utils.clip_grad_norm_(params, 0.5)
                    popt.step()
                    counts['actor'] += 1
                    if heartbeat is not None:
                        heartbeat.beat()

                    with torch.no_grad():
                        total_kl = 0.0
                        if is_block_dist:
                            total_kl_ticks = 0
                            for s0 in range(0, len(kl_b_idx), mb_blocks):
                                pacer.mark_start()
                                ch_b = kl_b_idx[s0:s0 + mb_blocks]
                                fidx_ch, valid_ch = b_fidx[ch_b], b_valid[ch_b]
                                vf_ch = fidx_ch[valid_ch]
                                raw_v = obs[vf_ch, :2304]
                                mem_v = mem_flat[vf_ch] if mem_flat is not None else None
                                m_v = pre_tanh(student, raw_v, memory=mem_v)
                                m_b = m_v.new_zeros((len(ch_b), dist.block_len, 138))
                                m_b[valid_ch] = m_v
                                total_kl += float(dist.block_kl(old_m_kl[s0:s0 + mb_blocks], m_b, cm_flat[fidx_ch], valid_ch).sum())
                                if a.freeze_backbone and gate_flat is not None:
                                    total_kl_ticks += int((valid_ch & (gate_flat[fidx_ch] > 0.01)).sum())
                                else:
                                    total_kl_ticks += int(b_counts[ch_b].sum())
                                pacer.sync_and_yield(substep=True)
                            kl = total_kl / max(1, total_kl_ticks)
                        else:
                            for s0 in range(0, len(kl_idx), a.minibatch):
                                pacer.mark_start()
                                ch = kl_idx[s0:s0 + a.minibatch]
                                mem_ch = mem_flat[ch] if mem_flat is not None else None
                                obs_ch = obs[ch]
                                lp = dist.log_prob(pre_tanh(student, obs_ch[:, :2304], memory=mem_ch), u[ch], raw=obs_ch)
                                total_kl += float(((lp - old[ch]).exp() - 1.0 - (lp - old[ch])).sum())
                                pacer.sync_and_yield(substep=True)
                            kl = total_kl / len(kl_idx)
                    stats['kl'] += kl
                    if kl > 1.5 * a.target_kl:
                        for q, b in zip(params, backup):
                            q.data.copy_(b)
                        lr_mult = max(lr_mult / 2.0, 1.0 / 32.0)
                        reverted += 1
                    elif kl < 0.5 * a.target_kl:
                        lr_mult = min(1.0, lr_mult * 1.25)
                    for g_ in popt.param_groups:
                        g_['lr'] = a.lr * lr_mult * g_.get('lr_scale', 1.0)
                    stop = kl > a.target_kl

            update_s = time.monotonic() - t1
            it += 1
            by = {c: dict(n=0, fell=0, survived=0) for c in (*CONDITIONS, 'mixed_focus', 'stagger')}
            for kind, fell, stag, fmix in finished:
                key = 'mixed_focus' if fmix else ('stagger' if stag else kind)
                g = by[key]
                g['n'] += 1
                g['fell'] += fell
                g['survived'] += not fell
            if a.mixed_curriculum:
                if it > a.critic_warmup:
                    mf = by['mixed_focus']
                    mf_n += mf['n']
                    mf_surv += mf['survived']
                    if mf_n >= 48:
                        mf_rate_val = mf_surv / mf_n
                        if mf_rate_val >= a.curriculum_up:
                            cur_mixed_scale[0] = min(float(a.mixed_scale_end), cur_mixed_scale[0] + float(a.curriculum_step))
                            mf_n = mf_surv = 0
                        elif mf_rate_val < a.curriculum_down:
                            cur_mixed_scale[0] = max(0.34, cur_mixed_scale[0] - 0.02)
                            mf_n = mf_surv = 0
                        elif mf_n >= 96:
                            mf_n //= 2
                            mf_surv //= 2
            elif a.mixed_scale_start != a.mixed_scale_end:
                lin_sc = float(a.mixed_scale_start) + (float(a.mixed_scale_end) - float(a.mixed_scale_start)) * min(1.0, it / max(1, a.force_ramp_iters))
                mx_c = by['mixed']
                if mx_c['n'] >= 6 and (mx_c['survived'] / mx_c['n']) >= 0.35:
                    cur_mixed_scale[0] = min(float(a.mixed_scale_end), max(lin_sc, cur_mixed_scale[0] + 0.04))
                else:
                    cur_mixed_scale[0] = max(cur_mixed_scale[0], lin_sc)
            if it > warmup_guard:
                trip.add({k: (by[k]['n'], by[k]['fell']) for k in ('calm', 'wind')})
            ratio, detail = trip.rate()
            kc, ka = max(counts['critic'], 1), max(counts['actor'], 1)
            rec_dec = getattr(student.core, 'recovery_decoder', None)
            sk_prop = getattr(student.core, 'skill_proposer', None)
            row = dict(
                iteration=it, steps=total,
                decisions_per_s=round(m_total / collect_s, 1),
                wall_decisions_per_s=round(m_total / (collect_s + update_s), 1),
                collect_s=round(collect_s, 2), update_s=round(update_s, 2),
                reward_per_step=round(float(d['reward'].mean()), 4),
                mean_ret=round(float(ret.mean()), 2),
                episodes={k: v for k, v in by.items() if v['n']},
                actor_steps=counts['actor'], lr_mult=round(lr_mult, 4), reverted=reverted,
                mixed_scale=round(float(cur_mixed_scale[0]), 3),
                mixed_focus_rate=(None if mf_n == 0 else round(mf_surv / mf_n, 4)),
                active_frac=active_frac_val,
                rec_w_norm=(None if rec_dec is None else round(float(rec_dec.weight.norm()), 4)),
                prop_w_norm=(None if sk_prop is None else round(float(sk_prop[-1].weight.norm()), 4)),
                pacer=pacer.stats(),
                **{kk: round(v / (kc if kk == 'vl' else ka), 5) for kk, v in stats.items()},
                guard_rate=None if ratio is None else round(ratio, 4), guard=detail,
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

            if a.guard_episodes and trip.tripped():
                (a.out / 'REGRESSED').write_text(f'guard:{it}:{ratio:.3f}')
                (a.out / 'STOP').touch()
                print(json.dumps(dict(tripwire='calm/wind', iteration=it, ratio=round(ratio, 4), guard=detail)), flush=True)
                break
            if (a.save_every > 0 and it >= a.critic_warmup and it % a.save_every == 0) or (time.monotonic() - last_save > 60 * a.save_minutes):
                save(f'{it:05d}')
                last_save = time.monotonic()
    finally:
        if saved_last[0] != it:
            save(f'{it:05d}')
        if heartbeat is not None:
            heartbeat.close()


if __name__ == '__main__':
    main()
