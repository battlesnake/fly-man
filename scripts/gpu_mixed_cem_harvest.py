"""GPU-Batched Closed-Loop Synergy-CEM Rescue Harvester for Omnidirectional Mixed Shoves.

Discovers physically verified backward catch-steps, crossover steps, yaw arrests, and
reactive outward arm-spread maneuvers on training-only seeds (TRAIN_SOURCES 10..39,
strictly zero evaluation-seed overlap) using 512 parallel WarpFastBackend worlds:
  1. Screens 512 training shoves (75% mixed, 12.5% back, 12.5% lateral) under the
     current FlyWire CommonStudent deterministically to find shoves that cause a fall.
  2. For each fatal shove, runs 512-world Cross-Entropy Method (CEM) over smooth
     4-knot piecewise-linear 28-mode anatomical + omni-SVD synergy trajectories
     (strictly causal ticks 21..66, tapering smoothly to 0 over ticks 66..76),
     followed by 44 ticks (0.88 s) of 100% UNASSISTED closed-loop student continuation.
  3. Retains ONLY rescues that survive all 120 ticks AND finish upright (upright > 0.88,
     pelvis_z > 0.78), saving (raw_obs, temporal_delta, u_target_138) for direct
     pre-tanh distillation in scripts/gpu_synergy_dapg.py (--rescue-npz).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

import numpy as np


def build_knot_weights(horizon: int = 120, t_start: int = 21, knots: tuple[int, ...] = (24, 36, 50, 66), t_end: int = 76):
    """Piecewise-linear interpolation matrix W of shape (horizon, len(knots)) ramping from 0 at t_start
    through each knot and tapering smoothly back to 0 at t_end (0 everywhere outside [t_start, t_end))."""
    k = len(knots)
    w = np.zeros((horizon, k), dtype=np.float32)
    pts = [t_start, *knots, t_end]
    for t in range(t_start, t_end):
        # Find segment [pts[s], pts[s+1]]
        for s in range(len(pts) - 1):
            a0, a1 = pts[s], pts[s + 1]
            if a0 <= t <= a1:
                alpha = float(t - a0) / max(1.0, float(a1 - a0))
                if 1 <= s <= k:
                    w[t, s - 1] += 1.0 - alpha
                if 1 <= s + 1 <= k:
                    w[t, s] += alpha
                break
    return w


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', required=True, help='starting FlyWire CommonStudent checkpoint')
    p.add_argument('--out', type=Path, required=True, help='output .npz path for rescued pre-tanh trajectories')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cloud-unthrottled', action='store_true')
    p.add_argument('--templates-npz', type=Path, required=True)
    p.add_argument('--omni-dirs', nargs='*', default=[])
    p.add_argument('--syn-modes', type=int, default=16)
    p.add_argument('--worlds', type=int, default=512)
    p.add_argument('--window-ticks', type=int, default=120)
    p.add_argument('--max-shoves', type=int, default=84)
    p.add_argument('--cem-iters', type=int, default=4)
    p.add_argument('--elites', type=int, default=32)
    p.add_argument('--init-std', type=float, default=0.85)
    p.add_argument('--force-scale', type=float, default=1.02)
    p.add_argument('--seed', type=int, default=20261130)
    a = p.parse_args()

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

    import mujoco
    import torch
    from human_fly.common_evaluation import schedule as make_schedule
    from human_fly.common_students import TEMPORAL_DIM, TEMPORAL_MEM_DIM, causal_delta_episode_np, causal_delta_step
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.free_mocap import BODY, PREPARED
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.mocap_learning import rate_command
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_resident_reset import ResidentResetBank
    from scripts.gpu_dapg import load_graph_student
    from scripts.gpu_synergy_dapg import _chunked_pre_tanh
    from scripts.ppo_finetune import pre_tanh
    from scripts.review_sampler import training_case

    torch.set_num_threads(4)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    rng = np.random.default_rng(a.seed)

    student = load_graph_student(a.init, arithmetic=('dense' if cuda else 'sparse')).to(dev).eval()
    for q in student.parameters():
        q.requires_grad_(False)
    use_temporal = getattr(student, 'temporal_mode', None) == 'causal_delta_v1'
    gi = student.group_index.to(dev)

    # Build identical 28-mode anatomical + omni-SVD orthonormal basis
    syn_parts = []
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
    syn_parts.append(torch.tensor(np.asarray(anat_rows, dtype=np.float32), device=dev))

    if a.omni_dirs and a.syn_modes > 0:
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
                if sum(len(x) for x in ox) >= 4096:
                    break
        if ox:
            ox_sub = torch.from_numpy(np.concatenate(ox)[:3072]).to(dev)
            oy_sub = torch.from_numpy(np.concatenate(oy)[:3072]).to(dev)
            otd_sub = torch.from_numpy(np.concatenate(otd)[:3072]).to(dev) if (use_temporal and otd) else None
            with torch.no_grad():
                pm_o = _chunked_pre_tanh(student, ox_sub, temporal=otd_sub)
                diff_o = torch.atanh(oy_sub.clamp(-0.985, 0.985)) - pm_o
                diff_o[:, [112, 113, 136, 137]] = 0.0
                diff_o = diff_o - diff_o.mean(dim=0, keepdim=True)
                _, _, vh_o = torch.linalg.svd(diff_o, full_matrices=False)
                syn_parts.append(vh_o[:min(a.syn_modes, len(vh_o))].contiguous())

    q_syn, _ = torch.linalg.qr(torch.cat(syn_parts, dim=0).T, mode='reduced')
    syn_basis = q_syn.T.contiguous()  # (K, 138)
    k_modes = int(syn_basis.shape[0])

    # Load templates & build WarpFastBackend (matching scripts/gpu_synergy_dapg.py)
    model = mujoco.MjModel.from_binary_path(str(BODY))
    key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
    cmd_vec = rate_command('walk_forward', (1.0, 0.0), 1.0)
    helper = BalanceFeatures(model)
    wm, _pinned = put_pinned_model(model, mjw, wp)
    zt = np.load(a.templates_npz)
    n_tpl = len(zt['qpos'])
    template_arrays, first = None, None
    for k_i in range(n_tpl):
        d = mujoco.MjData(model)
        d.qpos[:] = zt['qpos'][k_i]
        d.qvel[:] = zt['qvel'][k_i]
        d.act[:] = zt['act'][k_i] if zt['act'].ndim == 2 else zt['act']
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
    hz = a.window_ticks
    wd = mjw.put_data(model, first, nworld=n, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=512_000_000)
    bank.reset(torch.arange(n, device=dev), torch.arange(n, device=dev) % n_tpl)

    body_id = {model.body(i).name: i for i in range(model.nbody)}
    target_tpl = torch.zeros(n, dtype=torch.int64, device=dev)
    target_force = torch.zeros((n, hz + 10, 3), dtype=torch.float32, device=dev)
    target_body = torch.full((n, hz + 10), body_id['thoracic1'], dtype=torch.int64, device=dev)

    def choose_tpl(indices):
        return target_tpl[indices]

    def choose_sched(indices):
        return target_force[indices].clone(), target_body[indices].clone()

    commands = torch.tensor(np.repeat(np.asarray(cmd_vec, np.float32)[None], n, 0), device=dev)
    pacer = GentleGpuPacer(torch, wp, enabled=(cuda and not a.cloud_unthrottled), pause_ms=9.0, substep_pause_ms=3.5)
    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=key_ids, pelvis=helper.root, upper=helper.upper,
        floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=commands,
        horizons=torch.full((n,), hz + 50, dtype=torch.int64, device=dev),
        choose_templates=choose_tpl, force=target_force.clone(), force_body=target_body.clone(),
        choose_schedules=choose_sched, use_cuda_graph=bool(cuda and a.cloud_unthrottled), pacer=pacer,
    )

    floor_z = float(first.geom_xpos[model.geom('floor').id, 2])
    toes_r_id, calcn_r_id = body_id['toes_r'], body_id['calcn_r']
    toes_l_id, calcn_l_id = body_id['toes_l'], body_id['calcn_l']
    hand_r_id, hand_l_id = body_id['proximal_row_r'], body_id['proximal_row_l']
    pelv_id = body_id['pelvis']
    xpos_live = wp.to_torch(wd.xpos)

    # Stage 1: Screen 512 candidate training shoves (TRAIN_SOURCES 10..39 ONLY)
    t_screen0 = time.monotonic()
    cand_meta = []
    cand_forces = np.zeros((n, hz + 10, 3), dtype=np.float32)
    cand_bodies = np.full((n, hz + 10), body_id['thoracic1'], dtype=np.int64)
    cand_tpls = rng.integers(0, n_tpl, size=n, dtype=np.int64)
    for i in range(n):
        cond = str(rng.choice(['mixed', 'back', 'lateral'], p=[0.76, 0.12, 0.12]))
        tc = training_case(rng, cond)
        f_full, b_full = make_schedule(tc)
        f_full = f_full * float(a.force_scale)
        p_k = tc['pulses'][int(rng.integers(len(tc['pulses'])))]
        off = max(0, int(p_k['start_tick']) - 20)
        seg_f = f_full[off:off + hz + 10]
        seg_b = b_full[off:off + hz + 10]
        cand_forces[i, :len(seg_f)] = seg_f
        cand_bodies[i, :len(seg_b)] = [body_id[bn] for bn in seg_b]
        cand_meta.append(dict(cond=cond, seed=int(tc['rng_seed']), tpl=int(cand_tpls[i]), off=off))

    target_tpl[:] = torch.from_numpy(cand_tpls).to(dev)
    target_force[:] = torch.from_numpy(cand_forces).to(dev)
    target_body[:] = torch.from_numpy(cand_bodies).to(dev)
    backend.needs_reset.fill_(True)
    backend.reset(torch.arange(n, device=dev))

    mem = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev) if use_temporal else None
    fall_tick = torch.full((n,), 9999, dtype=torch.int64, device=dev)
    with torch.no_grad():
        for t in range(hz):
            raw = backend.observation
            if use_temporal:
                d_feat, mem = causal_delta_step(student.normalize(raw), mem)
                u = pre_tanh(student, raw, temporal=d_feat)
            else:
                u = pre_tanh(student, raw)
            _, _, term, trunc = backend.step(torch.tanh(u)[:, gi])
            newly_fallen = term & (fall_tick == 9999)
            fall_tick = torch.where(newly_fallen, torch.full_like(fall_tick, t + 1), fall_tick)
            done_idx = torch.nonzero(term | trunc).flatten()
            if len(done_idx) > 0:
                backend.reset(done_idx)
                if use_temporal:
                    mem[done_idx] = 0.0

    ft_cpu = fall_tick.cpu().numpy()
    fatal_indices = [
        i for i in range(n)
        if 28 <= int(ft_cpu[i]) <= (hz - 8)
    ]
    # Prioritize mixed falls centered around 58 ticks (~0.76s post-shove), then back/lateral
    fatal_indices.sort(key=lambda i: (0 if cand_meta[i]['cond'] == 'mixed' else 1, abs(int(ft_cpu[i]) - 58)))
    selected = fatal_indices[:a.max_shoves]
    print(json.dumps(dict(
        screen_s=round(time.monotonic() - t_screen0, 2),
        total_falls=int((ft_cpu <= hz).sum()),
        selected_shoves=len(selected),
        by_cond={c: sum(cand_meta[i]['cond'] == c for i in selected) for c in ('mixed', 'back', 'lateral')},
    )), flush=True)

    # Stage 2: 512-world Smooth 4-Knot Strictly Causal Synergy-CEM + 44-tick Unassisted Closed-Loop Handoff
    knot_w_np = build_knot_weights(horizon=hz, t_start=21, knots=(24, 36, 50, 66), t_end=76)
    knot_w = torch.from_numpy(knot_w_np).to(dev)  # (hz, 4)
    n_knots = int(knot_w.shape[1])
    rec_start, rec_end = 21, 78

    saved_raw, saved_td, saved_u = [], [], []
    rescued_by_cond = {'mixed': 0, 'back': 0, 'lateral': 0}
    rescued_backward = 0
    rescued_arm_yaw = 0
    arm_ids = {body_id['humerus_l'], body_id['humerus_r']}
    min_foot_xs, max_spans = [], []
    t_cem0 = time.monotonic()

    all_worlds = torch.arange(n, device=dev)
    for si, cand_i in enumerate(selected):
        meta = cand_meta[cand_i]
        target_tpl.fill_(int(meta['tpl']))
        target_force[:] = torch.from_numpy(cand_forces[cand_i])[None].to(dev)
        target_body[:] = torch.from_numpy(cand_bodies[cand_i])[None].to(dev)

        mu = torch.zeros((n_knots, k_modes), device=dev)
        std = torch.full((n_knots, k_modes), float(a.init_std), device=dev)

        best_valid = False
        best_raw_ep = best_td_ep = best_u_ep = None
        best_min_fx, best_max_sp = 999.0, 0.0

        for cem_it in range(a.cem_iters):
            is_last = (cem_it == a.cem_iters - 1)
            z_knots = mu[None] + std[None] * torch.randn((n, n_knots, k_modes), device=dev)
            z_knots[0] = mu  # World 0 always evaluates noiseless elite mean
            z_knots = z_knots.clamp(-2.8, 2.8)
            # Precompute smooth (hz, n, 138) residual trajectory on GPU!
            # z_t: (hz, n, k_modes) = einsum('tk,wnk->twn')
            z_traj = torch.einsum('tk,wkm->twm', knot_w, z_knots)
            u_res_traj = torch.matmul(z_traj, syn_basis)  # (hz, n, 138)

            backend.needs_reset.fill_(True)
            backend.reset(all_worlds)
            mem = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev) if use_temporal else None
            ever_fallen = torch.zeros(n, dtype=torch.bool, device=dev)
            first_ft = torch.full((n,), float(hz), device=dev)
            cum_quality = torch.zeros(n, device=dev)
            min_fx_w = torch.full((n,), 999.0, device=dev)
            max_sp_w = torch.zeros(n, device=dev)

            buf_raw = [] if is_last else None
            buf_td = [] if (is_last and use_temporal) else None
            buf_u = [] if is_last else None

            with torch.no_grad():
                for t in range(hz):
                    raw = backend.observation
                    if use_temporal:
                        d_feat, mem = causal_delta_step(student.normalize(raw), mem)
                        u_base = pre_tanh(student, raw, temporal=d_feat)
                    else:
                        d_feat = None
                        u_base = pre_tanh(student, raw)
                    u_tot = u_base + u_res_traj[t]
                    if is_last and rec_start <= t < rec_end:
                        buf_raw.append(raw.clone())
                        if use_temporal:
                            buf_td.append(d_feat.clone())
                        buf_u.append(u_tot.clone())

                    obs_next, _, term, trunc = backend.step(torch.tanh(u_tot)[:, gi])
                    newly = term & (~ever_fallen)
                    first_ft = torch.where(newly, torch.full_like(first_ft, float(t + 1)), first_ft)
                    ever_fallen = ever_fallen | term
                    alive = (~ever_fallen).float()

                    # Biomechanical recovery quality on alive worlds
                    com_xy = backend.mechanics['com'][:, :2]
                    v_xy = backend.mechanics['com_velocity'][:, :2]
                    p_cap = com_xy + v_xy / 3.132
                    cur_tr, cur_tl = xpos_live[:, toes_r_id], xpos_live[:, toes_l_id]
                    cur_cr, cur_cl = xpos_live[:, calcn_r_id], xpos_live[:, calcn_l_id]
                    cur_hr, cur_hl = xpos_live[:, hand_r_id], xpos_live[:, hand_l_id]
                    cur_pv = xpos_live[:, pelv_id]
                    sup_r = 0.5 * (cur_tr[:, :2] + cur_cr[:, :2])
                    sup_l = 0.5 * (cur_tl[:, :2] + cur_cl[:, :2])
                    d_cap = torch.minimum(
                        torch.linalg.vector_norm(p_cap - sup_r, dim=1),
                        torch.linalg.vector_norm(p_cap - sup_l, dim=1),
                    )
                    hn = torch.hypot(obs_next[:, 1], obs_next[:, 3]).clamp_min(1e-6)
                    c_h, s_h = obs_next[:, 1] / hn, obs_next[:, 3] / hn
                    yaw_abs = s_h.abs()
                    dhr, dhl = cur_hr - cur_pv, cur_hl - cur_pv
                    out_hr = -(-s_h * dhr[:, 0] + c_h * dhr[:, 1])
                    out_hl = (-s_h * dhl[:, 0] + c_h * dhl[:, 1])
                    span_now = out_hr + out_hl
                    arm_sp = (out_hr - 0.24).clamp(0.0, 0.45) + (out_hl - 0.24).clamp(0.0, 0.45)
                    bal_lost = ((d_cap > 0.20) | (backend.mechanics['upright'] < 0.92) | (yaw_abs > 0.30)).float()
                    step_q = (
                        backend.mechanics['upright']
                        - 1.15 * d_cap
                        - 0.75 * yaw_abs
                        + 0.45 * bal_lost * arm_sp
                    )
                    cum_quality = cum_quality + alive * step_q

                    # Track min foot x and max arm span on alive worlds
                    fx_r = c_h * (cur_tr[:, 0] - cur_pv[:, 0]) + s_h * (cur_tr[:, 1] - cur_pv[:, 1])
                    fx_l = c_h * (cur_tl[:, 0] - cur_pv[:, 0]) + s_h * (cur_tl[:, 1] - cur_pv[:, 1])
                    min_fx_w = torch.where(~ever_fallen, torch.minimum(min_fx_w, torch.minimum(fx_r, fx_l)), min_fx_w)
                    max_sp_w = torch.where(~ever_fallen, torch.maximum(max_sp_w, span_now), max_sp_w)

                    done_idx = torch.nonzero(term | trunc).flatten()
                    if len(done_idx) > 0:
                        backend.reset(done_idx)
                        if use_temporal:
                            mem[done_idx] = 0.0

                end_ok = (~ever_fallen) & (backend.mechanics['upright'] > 0.88) & (backend.mechanics['pelvis_height'] > 0.78)
                reg_pen = 0.08 * z_knots.square().mean(dim=(1, 2))
                scores = torch.where(end_ok, 2000.0 + cum_quality - reg_pen, 5.0 * first_ft + 0.2 * cum_quality - reg_pen)
                top_idx = torch.topk(scores, k=min(a.elites, n)).indices
                mu = z_knots[top_idx].mean(dim=0)
                std = z_knots[top_idx].std(dim=0).clamp_min(0.10)

                if is_last and bool(end_ok.any()):
                    best_w = int(torch.argmax(scores).item())
                    if bool(end_ok[best_w].item()):
                        best_valid = True
                        best_raw_ep = torch.stack([x[best_w] for x in buf_raw], dim=0).cpu().numpy()
                        if use_temporal:
                            best_td_ep = torch.stack([x[best_w] for x in buf_td], dim=0).cpu().numpy()
                        best_u_ep = torch.stack([x[best_w] for x in buf_u], dim=0).cpu().numpy()
                        best_min_fx = float(min_fx_w[best_w].item())
                        best_max_sp = float(max_sp_w[best_w].item())

        if best_valid:
            saved_raw.append(best_raw_ep)
            if use_temporal:
                saved_td.append(best_td_ep)
            saved_u.append(best_u_ep)
            rescued_by_cond[meta['cond']] += 1
            if float(cand_forces[cand_i, 20, 0]) < -40.0:
                rescued_backward += 1
            if int(cand_bodies[cand_i, 20]) in arm_ids:
                rescued_arm_yaw += 1
            min_foot_xs.append(best_min_fx)
            max_spans.append(best_max_sp)
        if (si + 1) % 8 == 0 or (si + 1) == len(selected):
            print(json.dumps(dict(
                processed=si + 1, total=len(selected),
                rescued=sum(rescued_by_cond.values()), by_cond=rescued_by_cond,
                rescued_backward=rescued_backward, rescued_arm_yaw=rescued_arm_yaw,
                wall_s=round(time.monotonic() - t_cem0, 1),
            )), flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    if saved_raw:
        raw_cat = np.concatenate(saved_raw, axis=0).astype(np.float32)
        u_cat = np.concatenate(saved_u, axis=0).astype(np.float32)
        save_kw = dict(raw=raw_cat, u_target=u_cat)
        if use_temporal and saved_td:
            save_kw['temporal'] = np.concatenate(saved_td, axis=0).astype(np.float16)
        np.savez_compressed(a.out, **save_kw)
    else:
        np.savez_compressed(
            a.out,
            raw=np.zeros((0, 2304), dtype=np.float32),
            u_target=np.zeros((0, 138), dtype=np.float32),
            temporal=np.zeros((0, TEMPORAL_DIM), dtype=np.float16),
        )

    rep = dict(
        selected_shoves=len(selected),
        rescued_shoves=sum(rescued_by_cond.values()),
        rescued_by_cond=rescued_by_cond,
        rescued_backward=rescued_backward,
        rescued_arm_yaw=rescued_arm_yaw,
        saved_frames=int(sum(len(x) for x in saved_raw)),
        mean_min_foot_rel_x=(None if not min_foot_xs else round(float(np.mean(min_foot_xs)), 3)),
        mean_max_hand_span=(None if not max_spans else round(float(np.mean(max_spans)), 3)),
        elapsed_s=round(time.monotonic() - t_cem0, 1),
    )
    a.out.with_suffix('.report.json').write_text(json.dumps(rep, indent=2))
    print('DONE CEM HARVEST:', json.dumps(rep), flush=True)


if __name__ == '__main__':
    main()
