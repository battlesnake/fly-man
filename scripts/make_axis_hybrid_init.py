"""Closed-Loop 2-Teacher DAgger Hybrid Init for Multi-Axis Smooth Walking (`axis_loco_v1`).

Combines two frozen specialists via clean command-partitioned closed-loop DAgger (8 rounds x 100 ticks x 512 worlds):
  - `walk_specialist_mask(cmd4)` -> Smooth Walk Specialist (`bridge_v11b_best.pt`, 163-D)
  - All other commands (stand, jog/run, back-step, turn, strafe, crouch) -> Multi-Axis Specialist (`axis_v7f_best.pt`, 164-D)

Runs a deterministic post-DAgger probe on `normal_walk` and `crouch_walk` before saving.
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.make_axis_hybrid_init', *sys.argv[1:]], _env)

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from human_fly.muscle_mapper import MuscleMapper, extract_skeleton_structure, extract_warp_moment
from scripts.train_axis_loco_teacher import OBS_DIM_AXIS, compute_axis_obs
from scripts.train_bridge_walk_teacher import (
    _setup_warp,
    compute_heading_rel_kinematics,
    natural_gait_indices,
    summarize_det_gait_metrics,
)
from scripts.train_hier_omni_teacher import (
    ACT_DIM,
    LatticeActor,
    RunningObsNorm,
    actions_to_qdes,
    build_default_pose_and_spans,
    qdes_to_actions,
)


def walk_specialist_mask(cmd4: torch.Tensor) -> torch.Tensor:
    """Clean command partition: neutral forward walk band (including tall walk) uses bridge_v11b."""
    return (
        (cmd4[:, 3] >= -0.04)
        & (cmd4[:, 1].abs() < 0.15)
        & (cmd4[:, 2].abs() <= 1.20)
        & (cmd4[:, 0] >= 0.55)
        & (cmd4[:, 0] <= 1.38)
    )


def _sample_dagger_cmds(n: int, rng: np.random.Generator, dev: torch.device) -> torch.Tensor:
    """Sample 50% walk-band and 50% multi-axis balanced commands across all `n` worlds."""
    m = np.zeros((n, 4), dtype=np.float32)
    is_walk = rng.random(n) < 0.50
    for i in range(n):
        if is_walk[i]:
            m[i, 0] = rng.uniform(0.60, 1.35)
            m[i, 3] = rng.uniform(0.03, 0.05) if rng.random() < 0.14 else 0.0
        else:
            cat = rng.choice(
                ['stand', 'jog', 'back', 'turn', 'strafe', 'crouch'],
                p=[0.14, 0.22, 0.10, 0.18, 0.18, 0.18],
            )
            if cat == 'stand':
                pass
            elif cat == 'jog':
                m[i, 0] = rng.uniform(1.55, 2.15)
                m[i, 2] = rng.uniform(-0.25, 0.25)
            elif cat == 'back':
                m[i, 0] = rng.uniform(-0.38, -0.18)
            elif cat == 'turn':
                sgn = -1.0 if rng.random() < 0.5 else 1.0
                m[i, 0] = rng.uniform(0.75, 1.15)
                m[i, 2] = sgn * rng.uniform(0.45, 1.05)
            elif cat == 'strafe':
                sgn = -1.0 if rng.random() < 0.5 else 1.0
                m[i, 0] = rng.uniform(-0.05, 0.20)
                m[i, 1] = sgn * rng.uniform(0.45, 0.85)
            else:
                m[i, 0] = rng.uniform(0.45, 0.90)
                m[i, 1] = rng.uniform(-0.10, 0.10)
                m[i, 2] = rng.uniform(-0.35, 0.35)
                m[i, 3] = rng.uniform(-0.18, -0.10)
    return torch.from_numpy(m).to(dev)


class _ObsActRing:
    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.obs = torch.empty((capacity, OBS_DIM_AXIS), dtype=torch.float32)
        self.act = torch.empty((capacity, ACT_DIM), dtype=torch.float32)
        self.ptr = 0
        self.size = 0

    def add(self, obs_c: torch.Tensor, act_c: torch.Tensor) -> None:
        m = len(obs_c)
        if m == 0:
            return
        if m >= self.capacity:
            self.obs.copy_(obs_c[-self.capacity:])
            self.act.copy_(act_c[-self.capacity:])
            self.ptr = 0
            self.size = self.capacity
            return
        if self.ptr + m <= self.capacity:
            self.obs[self.ptr:self.ptr + m].copy_(obs_c)
            self.act[self.ptr:self.ptr + m].copy_(act_c)
        else:
            first = self.capacity - self.ptr
            rem = m - first
            self.obs[self.ptr:].copy_(obs_c[:first])
            self.act[self.ptr:].copy_(act_c[:first])
            self.obs[:rem].copy_(obs_c[first:])
            self.act[:rem].copy_(act_c[first:])
        self.ptr = (self.ptr + m) % self.capacity
        self.size = min(self.capacity, self.size + m)


def _make_hybrid_main(a):
    import mujoco
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.free_mocap import BODY, PREPARED
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.mocap_learning import rate_command
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_resident_reset import ResidentResetBank

    started = time.monotonic()
    a.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    wp, mjw, put_pinned_model, _, heartbeat = _setup_warp(a.device, a.cloud_unthrottled, a.warp_limit)
    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(int(rng.integers(2**62)))

    model = mujoco.MjModel.from_binary_path(str(BODY))
    struct = extract_skeleton_structure(model)
    mapper = MuscleMapper(struct, reg=1e-3, n_iters=a.mapper_iters, compensate_passive=True).to(dev)
    key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
    body_id = {model.body(i).name: i for i in range(model.nbody)}
    cmd_vec = rate_command('walk_forward', (1.0, 0.0), 1.0)
    helper = BalanceFeatures(model)

    ck_b = torch.load(a.bridge_ckpt, map_location='cpu', weights_only=False)
    b_norm = RunningObsNorm(163).to(dev).eval()
    b_norm.load_state_dict(ck_b['obs_norm_state_dict'])
    b_actor = LatticeActor(obs_dim=163, act_dim=ACT_DIM).to(dev).eval()
    b_actor.load_state_dict(ck_b['actor_state_dict'])
    for p in list(b_actor.parameters()) + list(b_norm.parameters()):
        p.requires_grad_(False)

    ck_m = torch.load(a.multi_ckpt, map_location='cpu', weights_only=False)
    m_norm = RunningObsNorm(OBS_DIM_AXIS).to(dev).eval()
    m_norm.load_state_dict(ck_m['obs_norm_state_dict'])
    m_actor = LatticeActor(obs_dim=OBS_DIM_AXIS, act_dim=ACT_DIM).to(dev).eval()
    m_actor.load_state_dict(ck_m['actor_state_dict'])
    for p in list(m_actor.parameters()) + list(m_norm.parameters()):
        p.requires_grad_(False)

    wm, _ = put_pinned_model(model, mjw, wp)
    zt = np.load(a.templates_npz, allow_pickle=False)
    n_walk_tpl = min(64, int(zt['n_walk']) if 'n_walk' in zt.files else len(zt['qpos']))
    template_arrays, first = None, None
    for row_i in range(n_walk_tpl):
        d = mujoco.MjData(model)
        d.qpos[:] = zt['qpos'][row_i]
        d.qvel[:] = zt['qvel'][row_i]
        d.act[:] = zt['act'][row_i] if 'act' in zt.files else 0.05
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

    n_run_tpl = 0
    if a.omni_clips_npz is not None and a.omni_clips_npz.exists():
        zc = np.load(a.omni_clips_npz, allow_pickle=True)
        rgs = json.loads(str(zc['ranges'].item() if hasattr(zc['ranges'], 'item') else zc['ranges']))
        run_items = [it for it in rgs if it['clip'] == 'run_fwd']
        if run_items:
            rs_i, re_i = int(run_items[0]['start']), int(run_items[0]['end'])
            for fi in np.linspace(rs_i, re_i - 1, min(24, max(1, re_i - rs_i)), dtype=int):
                d = mujoco.MjData(model)
                d.qpos[:] = zc['qpos'][int(fi)]
                d.qvel[:] = zc['qvel'][int(fi)]
                d.act[:] = 0.05
                d.xfrc_applied[:] = 0
                mujoco.mj_fwdPosition(model, d)
                mujoco.mj_fwdVelocity(model, d)
                one = mjw.put_data(model, d, nworld=1, nconmax=128, njmax=512)
                wp.synchronize()
                arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
                template_arrays = {nm: template_arrays[nm] + [arrays[nm]] for nm in arrays}
                n_run_tpl += 1
            templates = {nm: torch.cat(v) for nm, v in template_arrays.items()}

    n = a.worlds
    wd = mjw.put_data(model, first, nworld=n, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=2_000_000_000)

    cmd4_cur = _sample_dagger_cmds(n, rng, dev)
    cmd4_tgt = cmd4_cur.clone()
    is_probe = [False]

    def _choose_tpl(idx):
        if is_probe[0]:
            return torch.randint(0, n_walk_tpl, (len(idx),), device=dev)
        is_run = (cmd4_cur[idx, 0] >= 1.55) & (cmd4_cur[idx, 3] > -0.04) & (cmd4_cur[idx, 1].abs() < 0.25)
        use_run = (n_run_tpl > 0) & is_run & (torch.rand((len(idx),), device=dev) < 0.65)
        w_t = torch.randint(0, n_walk_tpl, (len(idx),), device=dev)
        r_t = torch.randint(n_walk_tpl, max(n_walk_tpl + 1, n_walk_tpl + n_run_tpl), (len(idx),), device=dev)
        return torch.where(use_run, r_t, w_t)

    f0 = torch.zeros((n, max(a.round_ticks, 200) + 75, 3), device=dev, dtype=torch.float32)
    b0 = torch.full((n, max(a.round_ticks, 200) + 75), body_id['thoracic1'], device=dev, dtype=torch.int64)
    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=key_ids, pelvis=helper.root, upper=helper.upper, floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=torch.as_tensor(cmd_vec, device=dev, dtype=torch.float32).unsqueeze(0).expand(n, -1).contiguous(),
        horizons=torch.full((n,), max(a.round_ticks, 200) + 20, device=dev, dtype=torch.int64),
        choose_templates=_choose_tpl,
        force=f0, force_body=b0,
        choose_schedules=lambda idx: (
            torch.zeros((len(idx), f0.shape[1], 3), device=dev, dtype=torch.float32),
            torch.full((len(idx), f0.shape[1]), body_id['thoracic1'], device=dev, dtype=torch.int64),
        ),
        use_cuda_graph=bool(cuda and a.cloud_unthrottled),
        pacer=GentleGpuPacer(torch, wp, enabled=(cuda and not a.cloud_unthrottled), pause_ms=9.0, substep_pause_ms=3.5),
        substep_chunk=5,
    )

    q_def_np, pos_span_np, neg_span_np, half_rng_np = build_default_pose_and_spans(struct)
    q_def_t = torch.from_numpy(q_def_np).to(dev)
    pos_span_t = torch.from_numpy(pos_span_np).to(dev)
    neg_span_t = torch.from_numpy(neg_span_np).to(dev)
    half_rng_t = torch.from_numpy(half_rng_np).to(dev)
    indep_q_t = torch.from_numpy(struct.indep_qpos_idx).to(dev)
    indep_d_t = torch.from_numpy(struct.indep_dof_idx).to(dev)
    jnt_lo_t = torch.from_numpy(struct.jnt_lo).to(dev)
    jnt_hi_t = torch.from_numpy(struct.jnt_hi).to(dev)

    qpos_live = wp.to_torch(wd.qpos)
    qvel_live = wp.to_torch(wd.qvel)
    actlen_live = wp.to_torch(wd.actuator_length)
    actvel_live = wp.to_torch(wd.actuator_velocity)
    xpos_live = wp.to_torch(wd.xpos)
    floor_z = float(first.geom_xpos[model.geom('floor').id, 2])
    g_idx = natural_gait_indices(struct, helper, body_id)
    tr_id, cr_id, tl_id, cl_id = body_id['toes_r'], body_id['calcn_r'], body_id['toes_l'], body_id['calcn_l']
    zeros10 = torch.zeros((n, 10), device=dev, dtype=torch.float32)
    all_idx = torch.arange(n, device=dev, dtype=torch.int64)

    obs_norm = RunningObsNorm(OBS_DIM_AXIS).to(dev)
    actor = LatticeActor(obs_dim=OBS_DIM_AXIS, act_dim=ACT_DIM).to(dev)
    ring = _ObsActRing(a.ring_size)
    betas = [1.0, 0.60, 0.35, 0.20, 0.10, 0.0, 0.0, 0.0]
    walk_frames, multi_frames = 0, 0
    tr_mse = 0.0

    def _specialist_actions(obs164: torch.Tensor, c4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w_mask = walk_specialist_mask(c4)
        w_i = torch.nonzero(w_mask, as_tuple=False).flatten()
        m_i = torch.nonzero(~w_mask, as_tuple=False).flatten()
        act_t = torch.empty((len(obs164), ACT_DIM), device=dev, dtype=torch.float32)
        if len(w_i):
            obs163_b = obs164[w_i, :163].clone()
            obs163_b[:, 148] = 1.0
            obs163_b[:, 149:152] = 0.0
            act_t[w_i] = b_actor.mean_only(b_norm(obs163_b)).clamp(-1.0, 1.0)
        if len(m_i):
            act_t[m_i] = m_actor.mean_only(m_norm(obs164[m_i])).clamp(-1.0, 1.0)
        return act_t, w_mask

    try:
        for rnd, beta in enumerate(betas):
            cmd4_cur = _sample_dagger_cmds(n, rng, dev)
            cmd4_tgt = cmd4_cur.clone()
            backend.needs_reset.fill_(True)
            raw_cur = backend.reset(all_idx)
            a_filt = qdes_to_actions(qpos_live[:, indep_q_t].float(), q_def_t, pos_span_t, neg_span_t)

            use_teacher_w = (torch.rand((n,), device=dev) < beta)
            round_obs, round_act = [], []
            actor.eval()
            with torch.no_grad():
                for tk in range(a.round_ticks):
                    if tk > 0 and tk % 70 == 0:
                        cmd4_tgt = _sample_dagger_cmds(n, rng, dev)
                        if beta > 0.0:
                            use_teacher_w = (torch.rand((n,), device=dev) < beta)
                    cmd4_cur.lerp_(cmd4_tgt, 0.25)

                    fc4 = torch.stack((
                        xpos_live[:, tr_id, 2] - floor_z, xpos_live[:, cr_id, 2] - floor_z,
                        xpos_live[:, tl_id, 2] - floor_z, xpos_live[:, cl_id, 2] - floor_z,
                    ), dim=-1)
                    obs164, _, _ = compute_axis_obs(
                        torch.cat((raw_cur, zeros10), dim=1),
                        qpos_live, qvel_live, indep_q_t, indep_d_t, q_def_t, half_rng_t, fc4, a_filt, cmd4_cur,
                    )
                    tgt_act, w_mask = _specialist_actions(obs164, cmd4_cur)
                    round_obs.append(obs164.cpu())
                    round_act.append(tgt_act.cpu())
                    walk_frames += int(w_mask.sum().item())
                    multi_frames += int((~w_mask).sum().item())

                    if beta >= 0.999:
                        ac_exec = tgt_act
                    elif beta <= 0.0:
                        ac_exec = actor.mean_only(obs_norm(obs164)).clamp(-1.0, 1.0)
                    else:
                        ac_stu = actor.mean_only(obs_norm(obs164)).clamp(-1.0, 1.0)
                        ac_exec = torch.where(use_teacher_w.unsqueeze(1), tgt_act, ac_stu)

                    a_filt.copy_((1.0 - a.alpha_smooth) * a_filt + a.alpha_smooth * ac_exec)
                    qd = actions_to_qdes(a_filt, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                    jm = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                    obs_nx, _, term, trunc = backend.step(
                        mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm, qd)
                    )
                    done = torch.nonzero(term | trunc, as_tuple=False).flatten()
                    if len(done):
                        cmd4_cur[done] = _sample_dagger_cmds(len(done), rng, dev)
                        cmd4_tgt[done] = cmd4_cur[done]
                        raw_cur = backend.reset(done)
                        if len(done) != n:
                            raw_cur = backend.observation
                        a_filt[done] = qdes_to_actions(qpos_live[done][:, indep_q_t].float(), q_def_t, pos_span_t, neg_span_t)
                    else:
                        raw_cur = obs_nx

            obs_r = torch.cat(round_obs, dim=0)
            act_r = torch.cat(round_act, dim=0)
            ring.add(obs_r, act_r)
            if rnd == 0:
                obs_norm.update(obs_r.to(dev))
                obs_norm.var.clamp_min_(1e-2)
                obs_norm.eval()
                n_epochs = 60
                opt = torch.optim.AdamW(actor.parameters(), lr=2.0e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1.5e-3)
            else:
                n_epochs = 25
                lr_r = 1.5e-3 * ((2.0e-4 / 1.5e-3) ** (rnd / max(1, len(betas) - 1)))
                opt = torch.optim.AdamW(actor.parameters(), lr=lr_r, weight_decay=1e-4)
                sched = None

            n_buf = ring.size
            actor.train()
            for ep in range(1, n_epochs + 1):
                order = torch.randperm(n_buf)
                # Iterate ~64 minibatches per epoch to keep each round fast and bounded
                steps_ep = min(64, max(1, n_buf // a.batch))
                for s_i in range(steps_ep):
                    idx = order[s_i * a.batch:(s_i + 1) * a.batch]
                    xb = obs_norm(ring.obs[idx].to(dev))
                    yb = ring.act[idx].to(dev)
                    pred = actor.mean_only(xb)
                    loss = 0.5 * F.mse_loss(pred, yb) + 0.5 * F.smooth_l1_loss(pred, yb, beta=0.1)
                    opt.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), 1.0); opt.step()
                if sched is not None:
                    sched.step()
                tr_mse = float(loss.detach())

            print(
                f'[DAgger Rnd {rnd}/{len(betas) - 1}] beta={beta:.2f} ring={ring.size} '
                f'loss={tr_mse:.5f} walk={walk_frames} multi={multi_frames} wall={time.monotonic() - started:.1f}s',
                flush=True,
            )

        # Deterministic post-DAgger probe on normal_walk (worlds 0..63) and crouch_walk (worlds 64..127)
        is_probe[0] = True
        cmd4_cur[:64] = torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev)
        cmd4_cur[64:128] = torch.tensor([0.65, 0.0, 0.0, -0.16], device=dev)
        cmd4_cur[128:] = torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev)
        backend.needs_reset.fill_(True)
        raw_p = backend.reset(all_idx)
        a_filt = qdes_to_actions(qpos_live[:, indep_q_t].float(), q_def_t, pos_span_t, neg_span_t)
        ever_fell = torch.zeros((n,), device=dev, dtype=torch.bool)
        tr_w, tl_w, hr_w, hl_w, hz_w, elb_w, c_pz, c_vl = [], [], [], [], [], [], [], []
        actor.eval()
        with torch.no_grad():
            for tk in range(150):
                fc4 = torch.stack((
                    xpos_live[:, tr_id, 2] - floor_z, xpos_live[:, cr_id, 2] - floor_z,
                    xpos_live[:, tl_id, 2] - floor_z, xpos_live[:, cl_id, 2] - floor_z,
                ), dim=-1)
                obs164, _, _ = compute_axis_obs(
                    torch.cat((raw_p, zeros10), dim=1),
                    qpos_live, qvel_live, indep_q_t, indep_d_t, q_def_t, half_rng_t, fc4, a_filt, cmd4_cur,
                )
                ac = actor.mean_only(obs_norm(obs164)).clamp(-1.0, 1.0)
                a_filt.copy_((1.0 - a.alpha_smooth) * a_filt + a.alpha_smooth * ac)
                qd = actions_to_qdes(a_filt, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                jm = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                obs_nx_p, _, term_p, trunc_p = backend.step(
                    mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm, qd)
                )
                ever_fell |= term_p
                if tk >= 50:
                    kin = compute_heading_rel_kinematics(xpos_live, qpos_live, obs_nx_p, floor_z, g_idx)
                    tr_w.append(kin['tr_fwd'][:64].clone())
                    tl_w.append(kin['tl_fwd'][:64].clone())
                    hr_w.append(kin['hr_fwd'][:64].clone())
                    hl_w.append(kin['hl_fwd'][:64].clone())
                    hz_w.append((0.5 * (kin['hr_z'][:64] + kin['hl_z'][:64])).clone())
                    elb_w.append((0.5 * (kin['elb_r'][:64] + kin['elb_l'][:64])).clone())
                    c_ok = (~ever_fell[64:128]) & (~term_p[64:128])
                    if bool(c_ok.any()):
                        c_pz.append(float(backend.mechanics['pelvis_height'][64:128][c_ok].mean()))
                        vc = backend.mechanics['com_velocity'][64:128][c_ok]
                        ch, sh = kin['c_h'][64:128][c_ok], kin['s_h'][64:128][c_ok]
                        c_vl.append(float((-sh * vc[:, 0] + ch * vc[:, 1]).mean()))
                done_p = torch.nonzero(term_p | trunc_p, as_tuple=False).flatten()
                if len(done_p):
                    raw_p = backend.reset(done_p)
                    if len(done_p) != n:
                        raw_p = backend.observation
                    a_filt[done_p] = qdes_to_actions(qpos_live[done_p][:, indep_q_t].float(), q_def_t, pos_span_t, neg_span_t)
                else:
                    raw_p = obs_nx_p

        w_ok = ~ever_fell[:64]
        gm = summarize_det_gait_metrics(tr_w, tl_w, hr_w, hl_w, hz_w, elb_w, w_ok)
        hr_t = torch.stack(hr_w, dim=0)[:, w_ok] if bool(w_ok.any()) else torch.zeros((1, 1))
        hl_t = torch.stack(hl_w, dim=0)[:, w_ok] if bool(w_ok.any()) else torch.zeros((1, 1))
        probe = dict(
            normal_walk_surv=round(float(w_ok.float().mean()), 3),
            normal_walk_stT=gm['det_stride_T'],
            normal_walk_hamp=gm['det_hand_diff_amp'],
            normal_walk_hfwd=round(float((0.5 * (hr_t + hl_t)).mean()), 3),
            normal_walk_hmin=round(float((0.5 * (hr_t.min(0).values + hl_t.min(0).values)).mean()), 3),
            crouch_surv=round(float((~ever_fell[64:128]).float().mean()), 3),
            crouch_pz=round(float(np.mean(c_pz)), 3) if c_pz else None,
            crouch_vl=round(float(np.mean(c_vl)), 3) if c_vl else None,
        )
        print(f'[Hybrid DAgger Probe] {json.dumps(probe)}', flush=True)

        actor.log_std_h.data.fill_(math.log(0.16))
        actor.log_std_a.data.fill_(math.log(0.10))
        torch.save(
            dict(
                algo='axis_loco_v1',
                iteration=0,
                steps=0,
                obs_dim=OBS_DIM_AXIS,
                act_dim=ACT_DIM,
                alpha_smooth=float(a.alpha_smooth),
                actor_state_dict={k: v.detach().cpu() for k, v in actor.state_dict().items()},
                obs_norm_state_dict={k: v.detach().cpu() for k, v in obs_norm.state_dict().items()},
                hybrid_meta=dict(
                    ring_size=ring.size,
                    walk_frames=walk_frames,
                    multi_frames=multi_frames,
                    last_loss=round(tr_mse, 5),
                    probe=probe,
                    wall=round(time.monotonic() - started, 1),
                ),
            ),
            a.out_ckpt,
            _use_new_zipfile_serialization=False,
        )
        print(f'[Hybrid Init Saved] {a.out_ckpt} | wall={time.monotonic() - started:.1f}s', flush=True)
    finally:
        if heartbeat is not None:
            heartbeat.close()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bridge-ckpt', type=Path, required=True)
    p.add_argument('--multi-ckpt', type=Path, required=True)
    p.add_argument('--templates-npz', type=Path, required=True)
    p.add_argument('--omni-clips-npz', type=Path, default=None)
    p.add_argument('--out-ckpt', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cloud-unthrottled', action='store_true')
    p.add_argument('--worlds', type=int, default=512)
    p.add_argument('--round-ticks', type=int, default=100)
    p.add_argument('--ring-size', type=int, default=250_000)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--alpha-smooth', type=float, default=0.65)
    p.add_argument('--mapper-iters', type=int, default=15)
    p.add_argument('--warp-limit', type=float, default=4.2e9)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261218)
    return p.parse_args()


def main():
    _make_hybrid_main(parse_args())


if __name__ == '__main__':
    main()
