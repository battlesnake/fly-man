"""GPU-Parallel Pure-Additive 31-D CEM Rescue Library -> BC -> Closed-Loop PPO Polish.

Uses pure additive 31-D skeletal moment-arm synergies (`MomentArmSynergyTeacher`, zero alpha damping):
1. `--mode cem`     : Runs 8 parallel 1.0x recovery cases x 64 CEM candidates/case = 512 Warp worlds
                      across 8-knot smooth splines in 31-D (`pre=10, rescue=120, handback=30`),
                      rewarding arrest/arm-fling/back-step early and velocity/heading return late,
                      harvesting verified survival trajectories to `cem_library.pt`.
2. `--mode bc`      : Trains `MomentArmSynergyTeacher` (`2338 -> 512 -> 512 -> 256 -> 31`) via
                      supervised BC on `cem_library.pt` -> `teacher-bc.pt`.
3. `--mode ppo`     : Closed-loop 31-D Semi-MDP PPO polish (`hold_ticks=3`) from `teacher-bc.pt`.
4. `--mode eval-v2` : Fast deterministic MuJoCo evaluation (`nstep=10`, 8 threads) on all 100 `v2`
                      selection cases + 10 Heavy/Head-Punch Showcase cases.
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.gpu_cem_rescue', *sys.argv[1:]], _env)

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
    StandalonePrivCritic,
    _build_heavy_showcase_cases,
    _schedule_aux_v3,
    parse_mix_v3,
)
from scripts.train_synergy_teacher import (
    CompactPrivCritic,
    NUM_SYNERGIES,
    MomentArmSynergyTeacher,
    _run_batched_synergy_eval,
    advance_act_shadow,
    build_moment_arm_basis,
    initial_synergy_std,
    shield_base_obs,
    step_macro_hold,
    synergy_ppo_update,
)


def project_u_tensor(
    u_base: torch.Tensor,
    z: torch.Tensor,
    basis: torch.Tensor,
    control_space: str = 'u',
) -> torch.Tensor:
    """Apply 31-D moment-arm synergy delta matching `MomentArmSynergyTeacher.project_u`."""
    dz = 5.0 * torch.tanh((z @ basis) / 5.0)
    if control_space == 'u_clip':
        u_c = u_base.clamp(-1.25, 1.55)
        gate = torch.tanh(dz.abs() / 0.6)
        return u_base + gate * (u_c - u_base) + dz
    return u_base + dz


def interp_cem_knots(knots: torch.Tensor, horizon: int) -> torch.Tensor:
    """Linearly interpolate (N, K, 31) splines to (N, horizon, 31) with pinned zero end knot."""
    n, k, d = knots.shape
    end_knot = knots.new_zeros((n, 1, d))
    full_knots = torch.cat((knots, end_knot), dim=1)
    t_pos = torch.linspace(0.0, float(k), horizon, device=knots.device, dtype=knots.dtype)
    i0 = t_pos.floor().long().clamp(max=k - 1)
    w = (t_pos - i0.to(knots.dtype)).view(1, horizon, 1)
    return (1.0 - w) * full_knots[:, i0] + w * full_knots[:, i0 + 1]


def compute_bc_loss(
    teacher: MomentArmSynergyTeacher,
    obs_b: torch.Tensor,
    ub_b: torch.Tensor,
    z_b: torch.Tensor,
    *,
    anc_obs_b: torch.Tensor | None = None,
    anc_ub_b: torch.Tensor | None = None,
    anc_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Supervised BC loss matching 31-D synergies and excitations, with optional z=0 anchors."""
    mz_pred, _ = teacher.dist_params(obs_b)
    z_loss = 0.5 * (mz_pred - z_b).square().mean()
    u_pred = teacher.project_u(ub_b, mz_pred)
    u_targ = teacher.project_u(ub_b, z_b)
    c_pred = torch.sigmoid(5.0 * (torch.tanh(u_pred) - 0.5))
    c_targ = torch.sigmoid(5.0 * (torch.tanh(u_targ) - 0.5))
    c_loss = 1.5 * (c_pred - c_targ).square().mean()
    loss = z_loss + c_loss
    anc_mse = 0.0
    if anc_weight > 0.0 and anc_obs_b is not None and anc_ub_b is not None and len(anc_obs_b) > 0:
        mz_anc, _ = teacher.dist_params(anc_obs_b)
        anc_z = 0.5 * mz_anc.square().mean()
        u_anc_pred = teacher.project_u(anc_ub_b, mz_anc)
        c_anc_pred = torch.sigmoid(5.0 * (torch.tanh(u_anc_pred) - 0.5))
        c_anc_targ = torch.sigmoid(5.0 * (torch.tanh(anc_ub_b) - 0.5))
        anc_c = 1.5 * (c_anc_pred - c_anc_targ).square().mean()
        loss = loss + anc_weight * (anc_z + anc_c)
        anc_mse = float(anc_z.detach())
    return loss, dict(
        z_mse=float(z_loss.detach()),
        c_mse=float(c_loss.detach()),
        anc_mse=anc_mse,
        loss=float(loss.detach()),
    )


def _init_warp_backend_env(a, horizon: int):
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
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.free_mocap import BODY, PREPARED
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.mocap_learning import rate_command
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_resident_reset import ResidentResetBank
    from scripts.gpu_dapg import load_graph_student

    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    arith = 'dense' if cuda else 'sparse'

    best_j = load_graph_student(a.init, arithmetic=arith).to(dev).eval()
    for q in best_j.parameters():
        q.requires_grad_(False)
    if getattr(best_j, 'temporal_mode', None) != 'causal_delta_v1':
        raise ValueError('CEM rescue expects causal_delta_v1 best_j init')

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

    basis_cpu = build_moment_arm_basis(model, best_j.group_index, states_list=pose_states)
    templates = {nm: torch.cat(v) for nm, v in template_arrays.items()}
    wd = mjw.put_data(model, first, nworld=a.worlds, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=512_000_000)
    bank.reset(torch.arange(a.worlds, device=dev), torch.arange(a.worlds, device=dev) % a.templates)
    pacer = GentleGpuPacer(torch, wp, enabled=(cuda and not a.cloud_unthrottled), pause_ms=a.pause_ms, substep_pause_ms=a.substep_pause_ms)

    return dict(
        wp=wp, mjw=mjw, versions=versions, dev=dev, cuda=cuda, best_j=best_j,
        basis_cpu=basis_cpu, model=model, wd=wd, wm=wm, bank=bank, key_ids=key_ids,
        cmd_vec=cmd_vec, helper=helper, pacer=pacer, heartbeat=heartbeat, guard=guard,
        first=first, horizon=horizon,
    )


def build_cem_case_spec(rng: np.random.Generator, n_templates: int, sched_len: int, body_id: dict[str, int]):
    """Generate a synthetic 1.0x medium-to-hard mixed/heavy disturbance starting at tick 10."""
    tmpl = int(rng.integers(0, n_templates))
    force = np.zeros((sched_len, 3), dtype=np.float64)
    bodies = ['thoracic1'] * sched_len
    r = float(rng.random())
    t_p = 10
    if r < 0.35:
        kind = 'mixed_mid'
        ang = float(rng.uniform(-np.pi, np.pi))
        dur = int(rng.integers(6, 35))
        strength = float(rng.uniform(45.0, 115.0))
        body = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r')))
    elif r < 0.60:
        kind = 'back_hard'
        ang = float(rng.uniform(np.pi - 0.65, np.pi + 0.65))
        dur = int(rng.integers(10, 29))
        strength = float(rng.uniform(75.0, 145.0))
        body = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r')))
    elif r < 0.85:
        kind = 'shoulder_spin'
        ang = float(rng.uniform(-np.pi, np.pi))
        dur = int(rng.integers(10, 40))
        strength = float(rng.uniform(65.0, 165.0))
        body = str(rng.choice(('humerus_l', 'humerus_r')))
    else:
        kind = 'head_heavy'
        ang = float(rng.uniform(-np.pi, np.pi))
        if rng.random() < 0.50:
            dur = int(rng.integers(4, 9))
            strength = float(rng.uniform(140.0, 270.0))
            body = 'head_neck'
        else:
            dur = int(rng.integers(8, 22))
            strength = float(rng.uniform(125.0, 230.0))
            body = 'thoracic1'

    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
    bodies[t_p:t_p + dur] = [body] * dur
    rimp, _, boh = _schedule_aux_v3(force, bodies, dt=0.02)
    b_ids = [body_id[b] for b in bodies]
    return tmpl, force, b_ids, rimp, boh, kind


def _cem_main(a):
    from human_fly.common_students import TEMPORAL_MEM_DIM, causal_delta_step
    from human_fly.warp_fast_backend import WarpFastBackend
    from scripts.ppo_finetune import pre_tanh

    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED') == '1':
        os.environ['HUMAN_FLY_GPU_PACING_READY'] = '1'

    n_cases = int(a.cases_per_batch)
    pop = int(a.pop)
    if n_cases * pop != a.worlds:
        a.worlds = n_cases * pop

    pre_ticks = 10
    rescue_ticks = int(a.rescue_ticks)
    handback_ticks = 30
    rollout_ticks = pre_ticks + rescue_ticks + handback_ticks
    cem_horizon = rollout_ticks + 70
    sched_len = cem_horizon + 75

    ctx = _init_warp_backend_env(a, cem_horizon)
    wp, mjw, dev, cuda = ctx['wp'], ctx['mjw'], ctx['dev'], ctx['cuda']
    best_j, model, wd, wm, bank = ctx['best_j'], ctx['model'], ctx['wd'], ctx['wm'], ctx['bank']
    gi = best_j.group_index.to(dev)
    basis_dev = ctx['basis_cpu'].to(dev)
    body_id = {model.body(i).name: i for i in range(model.nbody)}
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(int(rng.integers(2**62)))

    n = a.worlds
    case_map_host = torch.arange(n, device=dev, dtype=torch.int64) // pop
    batch_tmpls = torch.zeros((n_cases,), device=dev, dtype=torch.int64)
    batch_forces = torch.zeros((n_cases, sched_len, 3), device=dev, dtype=torch.float32)
    batch_bodies = torch.zeros((n_cases, sched_len), device=dev, dtype=torch.int64)
    batch_rimp = torch.zeros((n_cases, sched_len, 3), device=dev, dtype=torch.float32)
    batch_boh = torch.zeros((n_cases, sched_len, 4), device=dev, dtype=torch.float32)

    def choose(indices):
        return batch_tmpls[case_map_host[indices]]

    def schedules(indices, offsets=None):
        cmap = case_map_host[indices]
        return batch_forces[cmap], batch_bodies[cmap]

    commands = torch.tensor(np.repeat(np.asarray(ctx['cmd_vec'], np.float32)[None], n, 0), device=dev)
    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=ctx['key_ids'], pelvis=ctx['helper'].root, upper=ctx['helper'].upper,
        floor=ctx['helper'].floor, mass=ctx['helper'].mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=commands,
        horizons=torch.full((n,), cem_horizon, device=dev, dtype=torch.int64),
        choose_templates=choose,
        force=torch.zeros((n, sched_len, 3), dtype=torch.float32, device=dev),
        force_body=torch.zeros((n, sched_len), dtype=torch.int64, device=dev),
        choose_schedules=schedules,
        use_cuda_graph=bool(cuda and a.cloud_unthrottled),
        pacer=ctx['pacer'],
        substep_chunk=a.substep_chunk,
    )

    toes_r_id, calcn_r_id = body_id['toes_r'], body_id['calcn_r']
    toes_l_id, calcn_l_id = body_id['toes_l'], body_id['calcn_l']
    hand_r_id, hand_l_id = body_id['proximal_row_r'], body_id['proximal_row_l']
    pelv_id = body_id['pelvis']
    xpos_live = wp.to_torch(wd.xpos)
    all_idx = torch.arange(n, device=dev, dtype=torch.int64)

    def make_priv_obs(raw, w_idx):
        t_clamp = backend.ticks.clamp_max(sched_len - 1)
        frc = backend.force[backend.rows, t_clamp]
        imp = batch_rimp[w_idx, t_clamp]
        boh = batch_boh[w_idx, t_clamp]
        return torch.cat((raw, frc, imp, boh), dim=1)

    def run_cem_rollout(seq_knots: torch.Tensor, record: bool = False):
        backend.needs_reset.fill_(True)
        raw = backend.reset(all_idx)
        mem = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)
        act_valid = torch.zeros((n,), device=dev, dtype=torch.float32)
        act_shadow = torch.zeros((n, 700), device=dev, dtype=torch.float32)
        ever_fell = torch.zeros((n,), device=dev, dtype=torch.bool)
        fell_120 = torch.zeros((n,), device=dev, dtype=torch.bool)
        alive_ticks = torch.zeros((n,), device=dev, dtype=torch.int64)
        final_up_120 = torch.zeros((n,), device=dev, dtype=torch.float32)
        scores = torch.zeros((n,), device=dev, dtype=torch.float32)
        seq = interp_cem_knots(seq_knots, rescue_ticks)

        max_spans = torch.zeros((n,), device=dev, dtype=torch.float32)
        min_foot_xs = torch.full((n,), 999.0, device=dev, dtype=torch.float32)

        rec_obs, rec_ub, rec_z, rec_flag = [], [], [], []
        rec_t_end = pre_ticks + rescue_ticks + 5

        for t in range(rollout_ticks):
            obs_2314 = make_priv_obs(raw, case_map_host)
            is_rec_now = is_recovery_state_v3(obs_2314)
            with torch.no_grad():
                if a.shield_base:
                    raw_j, cur_shadow = shield_base_obs(raw, is_rec_now, act_shadow, act_valid, best_j)
                else:
                    raw_j = raw
                    cur_shadow = raw[:, 171:871]
                d_feat, next_mem = causal_delta_step(best_j.normalize(raw_j), mem)
                u_base = pre_tanh(best_j, raw_j, temporal=d_feat)
                act_shadow = advance_act_shadow(cur_shadow, u_base, gi)
                act_valid = torch.ones_like(act_valid)
                if pre_ticks <= t < pre_ticks + rescue_ticks:
                    z_t = seq[:, t - pre_ticks]
                    u_exec = project_u_tensor(u_base, z_t, basis_dev, a.control_space)
                else:
                    z_t = seq.new_zeros((n, NUM_SYNERGIES))
                    u_exec = u_base

            if record and pre_ticks <= t < rec_t_end:
                rec_obs.append(obs_2314.half().cpu())
                rec_ub.append(u_base.float().cpu())
                rec_z.append(z_t.float().cpu())
                rec_flag.append(is_rec_now.cpu())

            obs_next, _, term, trunc = backend.step(torch.tanh(u_exec)[:, gi])
            ever_fell |= term
            if t < pre_ticks + rescue_ticks:
                fell_120 |= term

            live = ~ever_fell
            alive_ticks += live.to(torch.int64)
            if bool(live.any()):
                com_x = backend.mechanics['com'][:, 0]
                v_com_xy = backend.mechanics['com_velocity'][:, :2]
                up = backend.mechanics['upright']
                pz = backend.mechanics['pelvis_height']
                cur_pelv = xpos_live[:, pelv_id]
                cur_hr = xpos_live[:, hand_r_id]
                cur_hl = xpos_live[:, hand_l_id]
                cur_tr = xpos_live[:, toes_r_id]
                cur_tl = xpos_live[:, toes_l_id]
                cur_cr = xpos_live[:, calcn_r_id]
                cur_cl = xpos_live[:, calcn_l_id]

                hn = torch.hypot(obs_next[:, 1], obs_next[:, 3]).clamp_min(1e-6)
                c_h, s_h = obs_next[:, 1] / hn, obs_next[:, 3] / hn
                dhr, dhl = cur_hr - cur_pelv, cur_hl - cur_pelv
                out_hr = -(-s_h * dhr[:, 0] + c_h * dhr[:, 1])
                out_hl = -s_h * dhl[:, 0] + c_h * dhl[:, 1]
                span_now = out_hr + out_hl
                arm_spr = (out_hr - 0.25).clamp(0.0, 0.45) + (out_hl - 0.25).clamp(0.0, 0.45)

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
                sup_min_x = torch.minimum(
                    0.5 * (cur_tr[:, 0] + cur_cr[:, 0]),
                    0.5 * (cur_tl[:, 0] + cur_cl[:, 0]),
                )
                bk_step = ((v_com_xy[:, 0] < 0.1) & live).float() * (com_x - sup_min_x - 0.06).clamp(0.0, 0.40)

                lat_fr = -s_h * (cur_cr[:, 0] - cur_pelv[:, 0]) + c_h * (cur_cr[:, 1] - cur_pelv[:, 1])
                lat_fl = -s_h * (cur_cl[:, 0] - cur_pelv[:, 0]) + c_h * (cur_cl[:, 1] - cur_pelv[:, 1])
                xover_rew = ((s_h.abs() > 0.22) | (v_com_xy[:, 1].abs() > 0.45)).float() * (lat_fr - lat_fl).clamp(0.0, 0.35)

                step_sc = 1.0 + 0.5 * up + 0.3 * (pz > 0.75).float()
                if pre_ticks <= t < 55:
                    eff = -0.02 * seq[:, t - pre_ticks].square().mean(dim=-1)
                    step_sc = step_sc + 0.65 * arm_spr + 0.45 * bk_step + 0.45 * xover_rew + eff
                elif 55 <= t < pre_ticks + rescue_ticks:
                    v_fwd = c_h * v_com_xy[:, 0] + s_h * v_com_xy[:, 1]
                    vy = -s_h * v_com_xy[:, 0] + c_h * v_com_xy[:, 1]
                    vel_ret = 0.65 * torch.exp(-((v_fwd - 1.0) / 0.6).square()) + 0.40 * torch.exp(-(vy / 0.5).square())
                    hdg_ret = 0.50 * (1.0 - s_h.abs())
                    eff = -0.02 * seq[:, t - pre_ticks].square().mean(dim=-1)
                    step_sc = step_sc + 0.30 * arm_spr + 0.30 * xover_rew + vel_ret + hdg_ret + eff

                scores = scores + torch.where(live, step_sc, torch.zeros_like(step_sc))
                max_spans = torch.where(live, torch.maximum(max_spans, span_now), max_spans)
                min_foot_xs = torch.where(live, torch.minimum(min_foot_xs, fx_min), min_foot_xs)

            if t == pre_ticks + rescue_ticks - 1:
                final_up_120 = torch.where(~fell_120, backend.mechanics['upright'], torch.zeros_like(final_up_120))
                scores = scores + (~fell_120).float() * 80.0

            done_idx = torch.nonzero(term | trunc).flatten()
            if len(done_idx):
                next_mem[done_idx] = 0.0
                act_valid[done_idx] = 0.0
                act_shadow[done_idx] = 0.0
                obs_next = backend.reset(done_idx)
                raw_next = backend.observation
            else:
                raw_next = obs_next
            raw = raw_next
            mem = next_mem

        scores = scores + (~ever_fell).float() * 150.0 - 12.0 * seq_knots[:, -2:].square().mean(dim=(1, 2))
        traj_dict = None
        if record:
            traj_dict = dict(
                obs=torch.stack(rec_obs, dim=1),     # (N, T_rec, 2314) float16
                ub=torch.stack(rec_ub, dim=1),       # (N, T_rec, 138)
                z=torch.stack(rec_z, dim=1),         # (N, T_rec, 31)
                is_rec=torch.stack(rec_flag, dim=1), # (N, T_rec)
            )
        return scores, fell_120, ever_fell, alive_ticks, final_up_120, max_spans, min_foot_xs, traj_dict

    lib_obs, lib_ub, lib_z, lib_rec, lib_kinds, lib_traj_id = [], [], [], [], [], []
    batch_stats = []
    traj_counter = 0
    lib_path = a.out / 'cem_library.pt'

    try:
        # Harvest up to 8,192 surviving strictly-calm (~is_rec) best_j z=0 anchor rows BEFORE CEM batches
        from human_fly.common_evaluation import schedule as make_schedule
        from scripts.review_sampler import training_case

        anc_steps = 220
        orig_choose_t = backend.choose_templates
        orig_choose_s = backend.choose_schedules
        backend.horizons.fill_(max(cem_horizon, anc_steps + 10))
        anc_conds = ('calm', 'wind')
        anc_probs = (0.45, 0.55)
        anc_tmpls = torch.zeros((n,), device=dev, dtype=torch.int64)
        anc_forces = torch.zeros((n, sched_len, 3), device=dev, dtype=torch.float32)
        anc_bodies = torch.zeros((n, sched_len), device=dev, dtype=torch.int64)
        anc_rimp = torch.zeros((n, sched_len, 3), device=dev, dtype=torch.float32)
        anc_boh = torch.zeros((n, sched_len, 4), device=dev, dtype=torch.float32)

        for i in range(n):
            cond = str(rng.choice(anc_conds, p=anc_probs))
            tc = training_case(rng, cond)
            f_full, b_full = make_schedule(tc)
            if cond in ('back', 'lateral') and tc['pulses']:
                off = max(0, int(tc['pulses'][0]['start_tick']) - int(rng.integers(15, 45)))
            else:
                off = int(rng.integers(0, 500))
            f_sl = f_full[off:off + sched_len]
            b_sl = list(b_full[off:off + sched_len])
            if len(f_sl) < sched_len:
                pad_n = sched_len - len(f_sl)
                f_sl = np.concatenate((f_sl, np.zeros((pad_n, 3), dtype=f_sl.dtype)), axis=0)
                b_sl = b_sl + ['thoracic1'] * pad_n
            rimp_i, _, boh_i = _schedule_aux_v3(f_sl, b_sl, dt=0.02)
            anc_tmpls[i] = int(rng.integers(0, a.templates))
            anc_forces[i] = torch.from_numpy(f_sl).to(dev)
            anc_bodies[i] = torch.tensor([body_id[b] for b in b_sl], device=dev, dtype=torch.int64)
            anc_rimp[i] = torch.from_numpy(rimp_i).to(dev)
            anc_boh[i] = torch.from_numpy(boh_i).to(dev)

        backend.choose_templates = lambda indices: anc_tmpls[indices]
        backend.choose_schedules = lambda indices, offsets=None: (anc_forces[indices], anc_bodies[indices])
        backend.needs_reset.fill_(True)
        backend.reset(all_idx)
        raw = backend.observation
        mem = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)
        ever_fell = torch.zeros((n,), device=dev, dtype=torch.bool)
        anc_obs_list, anc_ub_list, anc_rec_list = [], [], []

        for t in range(anc_steps):
            t_clamp = backend.ticks.clamp_max(sched_len - 1)
            obs_2314 = torch.cat((
                raw,
                backend.force[backend.rows, t_clamp],
                anc_rimp[backend.rows, t_clamp],
                anc_boh[backend.rows, t_clamp],
            ), dim=1)
            with torch.no_grad():
                d_feat, next_mem = causal_delta_step(best_j.normalize(raw), mem)
                u_base = pre_tanh(best_j, raw, temporal=d_feat)
            if t >= 10:
                anc_obs_list.append(obs_2314.half().cpu())
                anc_ub_list.append(u_base.float().cpu())
                anc_rec_list.append(is_recovery_state_v3(obs_2314).cpu())
            obs_next, _, term, trunc = backend.step(torch.tanh(u_base)[:, gi])
            ever_fell |= term
            done_idx = torch.nonzero(term | trunc).flatten()
            if len(done_idx):
                next_mem[done_idx] = 0.0
                backend.reset(done_idx)
                raw = backend.observation
            else:
                raw = obs_next
            mem = next_mem
        if ctx['heartbeat'] is not None:
            ctx['heartbeat'].beat()

        surv_w = torch.nonzero(~ever_fell).flatten().cpu()
        anchor_obs_half = torch.zeros((0, PRIV_OBS_RAW_DIM), dtype=torch.float16)
        anchor_ub = torch.zeros((0, 138), dtype=torch.float32)
        anchor_rec = torch.zeros((0,), dtype=torch.bool)
        if len(surv_w) > 0 and anc_obs_list:
            s_obs = torch.stack(anc_obs_list, dim=1)[surv_w].reshape(-1, PRIV_OBS_RAW_DIM)
            s_ub = torch.stack(anc_ub_list, dim=1)[surv_w].reshape(-1, 138)
            s_rec = torch.stack(anc_rec_list, dim=1)[surv_w].reshape(-1)
            idx_c = torch.nonzero(~s_rec, as_tuple=False).flatten()
            if len(idx_c) > 8192:
                idx_c = idx_c[torch.randperm(len(idx_c))[:8192]]
            pick = idx_c[torch.randperm(len(idx_c))] if len(idx_c) > 0 else idx_c
            anchor_obs_half = s_obs[pick]
            anchor_ub = s_ub[pick]
            anchor_rec = s_rec[pick]

        print(json.dumps(dict(
            anchor_surv_worlds=int(len(surv_w)),
            anchor_rows=int(len(anchor_obs_half)),
            anchor_rec_rows=int(anchor_rec.sum()),
            wall=round(time.monotonic() - started, 1),
        )), flush=True)

        backend.choose_templates = orig_choose_t
        backend.choose_schedules = orig_choose_s
        backend.horizons.fill_(cem_horizon)
        del anc_tmpls, anc_forces, anc_bodies, anc_rimp, anc_boh, anc_obs_list, anc_ub_list, anc_rec_list

        for b in range(a.batches):
            t_b = time.monotonic()
            kinds_b = []
            for c in range(n_cases):
                tmpl, frc, b_ids, rimp, boh, kind = build_cem_case_spec(rng, a.templates, sched_len, body_id)
                batch_tmpls[c] = tmpl
                batch_forces[c] = torch.from_numpy(frc).to(dev)
                batch_bodies[c] = torch.tensor(b_ids, device=dev, dtype=torch.int64)
                batch_rimp[c] = torch.from_numpy(rimp).to(dev)
                batch_boh[c] = torch.from_numpy(boh).to(dev)
                kinds_b.append(kind)

            mu = torch.zeros((n_cases, a.knots, NUM_SYNERGIES), device=dev, dtype=torch.float32)
            sig = torch.full((n_cases, a.knots, NUM_SYNERGIES), 1.4, device=dev, dtype=torch.float32)

            tier1_pool: list[list[tuple[float, torch.Tensor]]] = [[] for _ in range(n_cases)]
            tier2_pool: list[list[tuple[float, torch.Tensor]]] = [[] for _ in range(n_cases)]

            for gen in range(a.gens):
                t_g = time.monotonic()
                cands = mu[:, None] + sig[:, None] * torch.randn((n_cases, pop, a.knots, NUM_SYNERGIES), device=dev)
                cands[:, 0] = mu
                cands = cands.clamp(-4.8, 4.8)

                scores, fell_120, fell_full, alive_t, up120, _, _, _ = run_cem_rollout(
                    cands.reshape(n, a.knots, NUM_SYNERGIES), record=False,
                )
                if ctx['heartbeat'] is not None:
                    ctx['heartbeat'].beat()

                sc_c = scores.reshape(n_cases, pop)
                f120_c = fell_120.reshape(n_cases, pop)
                ffull_c = fell_full.reshape(n_cases, pop)
                up120_c = up120.reshape(n_cases, pop)
                alive_c = alive_t.reshape(n_cases, pop)
                order = torch.argsort(sc_c, dim=1, descending=True)

                for c in range(n_cases):
                    el_idx = order[c, :a.elite]
                    el = cands[c, el_idx]
                    mu[c] = 0.7 * el.mean(dim=0) + 0.3 * mu[c]
                    sig[c] = (0.7 * el.std(dim=0) + 0.3 * sig[c]).clamp(0.15, 2.5)
                    for idx_p in order[c].tolist():
                        sc_v = float(sc_c[c, idx_p])
                        k_cand = cands[c, idx_p].detach().clone()
                        if not bool(ffull_c[c, idx_p]):
                            if all(float((k_cand - prev_k).norm()) > 1.5 for _, prev_k in tier1_pool[c]):
                                tier1_pool[c].append((sc_v, k_cand))
                                tier1_pool[c].sort(key=lambda x: x[0], reverse=True)
                                tier1_pool[c] = tier1_pool[c][:3]
                        elif (not bool(f120_c[c, idx_p])) and float(up120_c[c, idx_p]) > 0.80:
                            if all(float((k_cand - prev_k).norm()) > 1.5 for _, prev_k in tier2_pool[c]):
                                tier2_pool[c].append((sc_v, k_cand))
                                tier2_pool[c].sort(key=lambda x: x[0], reverse=True)
                                tier2_pool[c] = tier2_pool[c][:2]

                solved_120 = sum(1 for c in range(n_cases) if len(tier1_pool[c]) > 0 or len(tier2_pool[c]) > 0)
                solved_full = sum(1 for c in range(n_cases) if len(tier1_pool[c]) > 0)
                best_ticks_mean = round(float(alive_c.max(dim=1).values.float().mean()), 1)
                gen_log = dict(
                    batch=b,
                    gen=gen,
                    solved_120=solved_120,
                    solved_full=solved_full,
                    cases=n_cases,
                    best_ticks_mean=best_ticks_mean,
                    max_sc=round(float(sc_c.max()), 1),
                    gen_s=round(time.monotonic() - t_g, 1),
                    wall=round(time.monotonic() - started, 1),
                )
                print(json.dumps(gen_log), flush=True)

            # Replay verified Tier-1 (160-tick) or fallback Tier-2 (120-tick upright>0.80) elites
            replay_slots = []
            replay_knots = torch.zeros((n, a.knots, NUM_SYNERGIES), device=dev, dtype=torch.float32)
            replay_case_map = case_map_host.clone()
            for c in range(n_cases):
                picks = [(True, k) for _, k in tier1_pool[c]] if tier1_pool[c] else [(False, k) for _, k in tier2_pool[c]]
                for is_tier1, k_surv in picks:
                    slot = len(replay_slots)
                    if slot < n:
                        replay_knots[slot] = k_surv
                        replay_case_map[slot] = c
                        replay_slots.append((c, kinds_b[c], is_tier1))

            kept_trajs = 0
            span_vals, fx_vals = [], []
            if replay_slots:
                saved_cmap = case_map_host.clone()
                case_map_host.copy_(replay_case_map)
                _, fell_120_r, fell_r, _, _, spans_r, fxs_r, traj = run_cem_rollout(replay_knots, record=True)
                case_map_host.copy_(saved_cmap)

                for slot, (c, kind, is_tier1) in enumerate(replay_slots):
                    if is_tier1 and bool(fell_r[slot]):
                        continue
                    if (not is_tier1) and bool(fell_120_r[slot]):
                        continue
                    t_slice = (pre_ticks + rescue_ticks + 5) - pre_ticks if is_tier1 else rescue_ticks
                    kept_trajs += 1
                    span_vals.append(float(spans_r[slot]))
                    fx_vals.append(float(fxs_r[slot]))
                    lib_obs.append(traj['obs'][slot, :t_slice])
                    lib_ub.append(traj['ub'][slot, :t_slice])
                    lib_z.append(traj['z'][slot, :t_slice])
                    lib_rec.append(traj['is_rec'][slot, :t_slice])
                    lib_traj_id.append(torch.full((t_slice,), traj_counter, dtype=torch.int64))
                    traj_counter += 1
                    lib_kinds.append(kind)

            total_rows = int(sum(x.shape[0] for x in lib_obs))
            st = dict(
                batch=b,
                solved_120=sum(1 for c in range(n_cases) if len(tier1_pool[c]) > 0 or len(tier2_pool[c]) > 0),
                solved_full=sum(1 for c in range(n_cases) if len(tier1_pool[c]) > 0),
                cases=n_cases,
                kept_trajs=kept_trajs,
                total_trajs=len(lib_obs),
                total_rows=total_rows,
                mean_span=(None if not span_vals else round(float(np.mean(span_vals)), 3)),
                mean_foot_x=(None if not fx_vals else round(float(np.mean(fx_vals)), 3)),
                batch_s=round(time.monotonic() - t_b, 1),
                wall=round(time.monotonic() - started, 1),
            )
            batch_stats.append(st)
            print(json.dumps(st), flush=True)

            if lib_obs or b == a.batches - 1:
                payload = dict(
                    obs_half=(torch.cat(lib_obs, dim=0) if lib_obs else torch.zeros((0, PRIV_OBS_RAW_DIM), dtype=torch.float16)),
                    u_base=(torch.cat(lib_ub, dim=0) if lib_ub else torch.zeros((0, 138), dtype=torch.float32)),
                    z_31=(torch.cat(lib_z, dim=0) if lib_z else torch.zeros((0, NUM_SYNERGIES), dtype=torch.float32)),
                    is_rec=(torch.cat(lib_rec, dim=0) if lib_rec else torch.zeros((0,), dtype=torch.bool)),
                    traj_id=(torch.cat(lib_traj_id, dim=0) if lib_traj_id else torch.zeros((0,), dtype=torch.int64)),
                    control_space=a.control_space,
                    shield_base=bool(a.shield_base),
                    anchor_obs_half=anchor_obs_half,
                    anchor_ub=anchor_ub,
                    anchor_rec=anchor_rec,
                    kinds=list(lib_kinds),
                    basis=ctx['basis_cpu'],
                    mean=best_j.mean.detach().cpu(),
                    scale=best_j.scale.detach().cpu(),
                    group_index=best_j.group_index.detach().cpu(),
                    stats=batch_stats,
                )
                tmp_path = lib_path.with_suffix('.tmp')
                torch.save(payload, tmp_path, _use_new_zipfile_serialization=False)
                tmp_path.replace(lib_path)

        print(f'Saved CEM library ({len(lib_obs)} trajectories, {sum(x.shape[0] for x in lib_obs)} rows) -> {lib_path}', flush=True)
    finally:
        if ctx['heartbeat'] is not None:
            ctx['heartbeat'].close()


def _bc_main(a):
    t0 = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')

    lib = torch.load(a.library, map_location='cpu', weights_only=False)
    ctrl_space = lib.get('control_space', a.control_space)
    sh_flag = bool(lib.get('shield_base', a.shield_base))
    obs_mode = a.obs_mode
    is_rec = lib['is_rec']
    keep = is_rec | (torch.rand(len(is_rec)) < 0.20)
    obs_keep = lib['obs_half'][keep]
    ub_keep = lib['u_base'][keep]
    z_keep = lib['z_31'][keep]

    if 'traj_id' in lib and len(lib['traj_id']) == len(is_rec):
        tid_keep = lib['traj_id'][keep]
        uniq_tid = torch.unique(tid_keep)
    else:
        tid_keep = None
        uniq_tid = torch.empty((0,), dtype=torch.int64)

    if len(uniq_tid) >= 10:
        perm_t = uniq_tid[torch.randperm(len(uniq_tid))]
        n_val_t = max(1, len(uniq_tid) // 10)
        val_mask = torch.isin(tid_keep, perm_t[:n_val_t])
    else:
        n_val_r = max(1, len(obs_keep) // 10)
        val_mask = torch.zeros(len(obs_keep), dtype=torch.bool)
        val_mask[-n_val_r:] = True

    train_mask = ~val_mask
    obs_all = obs_keep[train_mask].to(dev)
    ub_all = ub_keep[train_mask].to(dev)
    z_all = z_keep[train_mask].to(dev)
    val_obs = obs_keep[val_mask].to(dev)
    val_ub = ub_keep[val_mask].to(dev)
    val_z = z_keep[val_mask].to(dev)

    anc_obs = lib['anchor_obs_half'].to(dev) if ('anchor_obs_half' in lib and len(lib['anchor_obs_half']) > 0) else None
    anc_ub = lib['anchor_ub'].to(dev) if ('anchor_ub' in lib and len(lib['anchor_ub']) > 0) else None

    teacher = MomentArmSynergyTeacher(
        lib['mean'], lib['scale'], lib['basis'], control_space=ctrl_space, obs_mode=obs_mode,
    ).to(dev)
    opt = torch.optim.AdamW(teacher.parameters(), lr=1e-3, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.bc_steps, eta_min=5e-5)

    n_rows = len(obs_all)
    n_anc = 0 if anc_obs is None else len(anc_obs)
    best_val_score = float('inf')
    best_state = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}

    teacher.train()
    for step in range(1, a.bc_steps + 1):
        idx = torch.randint(0, n_rows, (a.bc_batch,), device=dev)
        obs_jit = obs_all[idx].float().clone()
        obs_jit[:, :171] += 0.03 * torch.randn_like(obs_jit[:, :171]) * teacher.scale[:171]
        obs_jit[:, 2271:2289] += 0.03 * torch.randn_like(obs_jit[:, 2271:2289]) * teacher.scale[2271:2289]
        if n_anc > 0 and a.anc_weight > 0.0:
            a_idx = torch.randint(0, n_anc, (min(a.bc_batch, n_anc),), device=dev)
            loss, st = compute_bc_loss(
                teacher, obs_jit, ub_all[idx], z_all[idx],
                anc_obs_b=anc_obs[a_idx].float(), anc_ub_b=anc_ub[a_idx], anc_weight=a.anc_weight,
            )
        else:
            loss, st = compute_bc_loss(teacher, obs_jit, ub_all[idx], z_all[idx])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == a.bc_steps:
            teacher.eval()
            with torch.no_grad():
                _, vst = compute_bc_loss(teacher, val_obs.float(), val_ub, val_z)
                vmz, _ = teacher.dist_params(val_obs.float())
                val_z_abs_mean = float(vmz.abs().mean())
            teacher.train()
            val_score = vst['z_mse'] + vst['c_mse']
            if val_score < best_val_score:
                best_val_score = val_score
                best_state = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}
            print(json.dumps(dict(
                bc_step=step, rows=n_rows, val_rows=len(val_obs), anc_rows=n_anc, **st,
                val_z_mse=round(vst['z_mse'], 5), val_c_mse=round(vst['c_mse'], 6),
                val_z_abs_mean=round(val_z_abs_mean, 4), wall=round(time.monotonic() - t0, 1),
            )), flush=True)

    teacher.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    with torch.no_grad():
        teacher.log_std.data.copy_(initial_synergy_std(dev, control_space=ctrl_space).log())

    payload = dict(
        teacher_state_dict={k: v.detach().cpu() for k, v in teacher.state_dict().items()},
        group_index=lib['group_index'],
        control_space=ctrl_space,
        obs_mode=obs_mode,
        shield_base=sh_flag,
        hold_ticks=1,
        iteration=0,
        steps=a.bc_steps,
        mixed_scale=1.0,
        config={k: str(v) for k, v in vars(a).items()},
    )
    out_ckpt = a.out / 'teacher-bc.pt'
    torch.save(payload, out_ckpt, _use_new_zipfile_serialization=False)
    print(f'Saved BC teacher (best_val={best_val_score:.5f}) -> {out_ckpt}', flush=True)


def _ppo_main(a):
    from human_fly.batched_collector import Frontier, PolicyOutput, collect
    from human_fly.common_evaluation import schedule as make_schedule
    from human_fly.common_students import TEMPORAL_MEM_DIM, causal_delta_step
    from human_fly.warp_fast_backend import WarpFastBackend
    from scripts.ppo_finetune import pre_tanh
    from scripts.review_sampler import CONDITIONS, training_case

    started = time.monotonic()
    mix = parse_mix_v3(a.mix_v3)
    a.out.mkdir(parents=True, exist_ok=True)
    if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED') == '1':
        os.environ['HUMAN_FLY_GPU_PACING_READY'] = '1'

    ctx = _init_warp_backend_env(a, a.horizon)
    wp, mjw, dev, cuda = ctx['wp'], ctx['mjw'], ctx['dev'], ctx['cuda']
    best_j, model, wd, wm, bank = ctx['best_j'], ctx['model'], ctx['wd'], ctx['wm'], ctx['bank']
    mean_buf = best_j.mean.detach().clone()
    scale_buf = best_j.scale.detach().clone()
    gi = best_j.group_index.to(dev)
    basis_dev = ctx['basis_cpu'].to(dev)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(int(rng.integers(2**62)))
    n = a.worlds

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
        world_focus_mixed[i] = False
        sc = float(cur_mixed_scale[0])
        cond = str(rng.choice(V3_CONDITIONS, p=mix))
        if init_stagger is not None and init_stagger > 0:
            tc = training_case(rng, 'mixed' if cond == 'heavy' else cond)
            force, bodies = make_schedule(tc)
            off = int(init_stagger)
            hz = max(64, a.horizon - off)
            staggered[i] = True
        elif cond == 'heavy':
            heavy_sc = min(1.0, sc * 0.90)
            force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            t_p = int(rng.integers(8, 16))
            if rng.random() < 0.45:
                hz = 180
                ang = float(rng.uniform(-np.pi, np.pi))
                dur = int(rng.integers(4, 9))
                strength = float(rng.uniform(160.0, 290.0)) * heavy_sc
                force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                bodies[t_p:t_p + dur] = ['head_neck'] * dur
            else:
                hz = 190
                ang = float(rng.uniform(np.pi - 0.65, np.pi + 0.65)) if rng.random() < 0.50 else float(rng.uniform(-np.pi, np.pi))
                body = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r')))
                dur = int(rng.integers(10, 26))
                strength = float(rng.uniform(130.0, 260.0)) * heavy_sc
                force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                bodies[t_p:t_p + dur] = [body] * dur
            off = 0
            staggered[i] = True
        elif cond == 'mixed' and rng.random() < 0.80:
            force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            n_p = 1 if sc < 0.75 else (2 if sc < 0.95 else 3)
            hz = 175 if n_p == 1 else (320 if n_p == 2 else 450)
            t_p = int(rng.integers(8, 16))
            for _ in range(n_p):
                ang = float(rng.uniform(np.pi - 0.65, np.pi + 0.65)) if rng.random() < 0.40 else float(rng.uniform(-np.pi, np.pi))
                body = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r')))
                dur = int(rng.integers(6, 38))
                strength = float(rng.uniform(35.0, 175.0)) * sc
                if t_p + dur <= a.horizon:
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                    bodies[t_p:t_p + dur] = [body] * dur
                t_p += dur + int(rng.integers(95, 165))
            off = 0
            staggered[i] = True
            world_focus_mixed[i] = True
        else:
            assert cond in CONDITIONS
            tc = training_case(rng, cond)
            force, bodies = make_schedule(tc)
            if tc['pulses'] and rng.random() < 0.85:
                p0 = int(tc['pulses'][0]['start_tick'])
                off = max(0, p0 - int(rng.integers(8, 16)))
                hz = min(a.horizon - off, 420 if cond == 'mixed' else 180)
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
            f, b = make_world_schedule(i, init_stagger=(None if offsets is None else int(offsets[j])))
            forces.append(f)
            bodies.append(b)
        if backend_holder[0] is not None:
            backend_holder[0].horizons[indices] = torch.tensor(next_horizons[idx_list], device=dev, dtype=torch.int64)
        return (
            torch.tensor(np.asarray(forces), dtype=torch.float32, device=dev),
            torch.tensor(np.asarray(bodies), dtype=torch.int64, device=dev),
        )

    f0, b0 = schedules(torch.arange(n))
    commands = torch.tensor(np.repeat(np.asarray(ctx['cmd_vec'], np.float32)[None], n, 0), device=dev)

    def choose(indices):
        return torch.randint(0, a.templates, indices.shape, device=dev)

    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=ctx['key_ids'], pelvis=ctx['helper'].root, upper=ctx['helper'].upper,
        floor=ctx['helper'].floor, mass=ctx['helper'].mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=commands,
        horizons=torch.tensor(next_horizons.copy(), device=dev, dtype=torch.int64),
        choose_templates=choose, force=f0, force_body=b0, choose_schedules=schedules,
        use_cuda_graph=bool(cuda and a.cloud_unthrottled),
        pacer=ctx['pacer'], substep_chunk=a.substep_chunk,
    )
    backend_holder[0] = backend

    ctrl_space = a.control_space
    obs_mode = a.obs_mode
    sh_flag = bool(a.shield_base)
    ck = None
    if a.resume_ckpt is not None:
        ck = torch.load(a.resume_ckpt, map_location='cpu', weights_only=False)
        ctrl_space = ck.get('control_space', ctrl_space)
        obs_mode = ck.get('obs_mode', obs_mode)
        sh_flag = bool(ck.get('shield_base', sh_flag))
    teacher = MomentArmSynergyTeacher(
        mean_buf, scale_buf, basis_dev, control_space=ctrl_space, obs_mode=obs_mode,
    ).to(dev)
    critic = (CompactPrivCritic(mean_buf, scale_buf) if obs_mode == 'compact238' else StandalonePrivCritic(mean_buf, scale_buf)).to(dev)
    if ck is not None:
        teacher.load_state_dict(ck['teacher_state_dict'])
        if 'critic_state_dict' in ck:
            critic.load_state_dict(ck['critic_state_dict'])

    anc_obs = cem_obs = cem_z = None
    if a.library is not None and a.library.exists():
        lib_ppo = torch.load(a.library, map_location='cpu', weights_only=False)
        if 'anchor_obs_half' in lib_ppo and len(lib_ppo['anchor_obs_half']) > 0:
            anc_obs = lib_ppo['anchor_obs_half'].to(dev)
        if 'obs_half' in lib_ppo and len(lib_ppo['obs_half']) > 0:
            rec_m = lib_ppo['is_rec']
            if bool(rec_m.any()):
                cem_obs = lib_ppo['obs_half'][rec_m].to(dev)
                cem_z = lib_ppo['z_31'][rec_m].to(dev)
            else:
                cem_obs = lib_ppo['obs_half'].to(dev)
                cem_z = lib_ppo['z_31'].to(dev)
        del lib_ppo

    finished = []
    extra_fall_pen = float(a.fall_penalty - 10.0)

    class Wrapped:
        def _obs(self, raw):
            t_clamp = backend.ticks.clamp_max(backend.force.shape[1] - 1)
            frc = backend.force[backend.rows, t_clamp]
            imp = recent_imp_sched[backend.rows, t_clamp]
            boh = body_oh_sched[backend.rows, t_clamp]
            return torch.cat((raw, frc, imp, boh), dim=1)

        def step(self, u):
            obs, r, term, trunc = backend.step(torch.tanh(u)[:, gi])
            upright_ok = (backend.mechanics['upright'] > 0.45) & (backend.mechanics['pelvis_height'] > 0.56) & (~term)
            if a.alive_bonus > 0.0:
                r = torch.where(upright_ok, r + a.alive_bonus, r)
            if extra_fall_pen != 0.0:
                r = torch.where(term, r - extra_fall_pen, r)
            for i in torch.nonzero(term | trunc).flatten().tolist():
                finished.append((world_kind[i], bool(term[i]), staggered[i], world_focus_mixed[i]))
            return self._obs(obs), r, term, trunc

        def reset(self, indices):
            backend.reset(indices)
            return self._obs(backend.observation)[indices]

    env = Wrapped()
    backend.needs_reset.fill_(True)
    init_obs_ppo = env.reset(torch.arange(n, device=dev))
    finished.clear()

    popt = torch.optim.Adam(teacher.parameters(), lr=a.lr)
    copt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    frontier = Frontier(
        init_obs_ppo,
        backend.ticks.clone(),
        torch.zeros(n, device=dev, dtype=torch.int64),
        memory=torch.zeros((n, TEMPORAL_MEM_DIM + 1 + NUM_SYNERGIES + 1 + 700), device=dev, dtype=torch.float32),
    )

    rollout_z, rollout_dec = [], []

    def act(obs, memory=None):
        with torch.no_grad():
            raw = obs[:, :2304]
            mem_j = memory[:, :TEMPORAL_MEM_DIM]
            hold_rem = memory[:, TEMPORAL_MEM_DIM]
            held_z = memory[:, TEMPORAL_MEM_DIM + 1:TEMPORAL_MEM_DIM + 1 + NUM_SYNERGIES]
            act_valid = memory[:, TEMPORAL_MEM_DIM + 1 + NUM_SYNERGIES]
            act_shadow = memory[:, TEMPORAL_MEM_DIM + 2 + NUM_SYNERGIES:]

            is_rec = is_recovery_state_v3(obs)
            if sh_flag:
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
            u_out = torch.where(is_rec.unsqueeze(-1), teacher.project_u(u_base, z_use), u_base)
            v = critic(obs)
            next_memory = torch.cat(
                (next_mem_j, next_rem.unsqueeze(-1), next_hz, next_valid.unsqueeze(-1), next_shadow),
                dim=1,
            )
            rollout_z.append(z_use.detach())
            rollout_dec.append(is_dec.detach())
        return PolicyOutput(u_out, lp, v, memory=next_memory)

    def value_fn(obs):
        with torch.no_grad():
            return critic(obs)

    log = (a.out / 'metrics_ppo.jsonl').open('a')
    lr_mult, reverted, it, total = 1.0, 0, 0, 0
    mf_n, mf_surv = 0, 0
    last_mf_rate = None
    best_scale_seen = float(a.mixed_scale_start)
    best_mf_rate = -1.0

    def save(tag: str):
        if ctx['heartbeat'] is not None:
            ctx['heartbeat'].beat()
        payload = dict(
            teacher_state_dict={k: v.detach().cpu() for k, v in teacher.state_dict().items()},
            critic_state_dict={k: v.detach().cpu() for k, v in critic.state_dict().items()},
            group_index=gi.detach().cpu(),
            control_space=ctrl_space,
            obs_mode=obs_mode,
            shield_base=sh_flag,
            hold_ticks=int(a.hold_ticks),
            iteration=it,
            steps=total,
            mixed_scale=round(float(cur_mixed_scale[0]), 3),
            config={k: str(v) for k, v in vars(a).items()},
        )
        torch.save(payload, a.out / f'teacher-{tag}.pt', _use_new_zipfile_serialization=False)

    try:
        while it < a.iterations and time.monotonic() - started < a.seconds:
            t0 = time.monotonic()
            finished.clear()
            rollout_z.clear()
            rollout_dec.clear()
            teacher.eval()
            rollout = collect(
                frontier, steps=a.steps, action_size=138, max_retained_bytes=8_000_000_000,
                policy=act, value_fn=value_fn, backend=env, gamma=a.gamma, lam=a.lam,
            )
            frontier = rollout.frontier
            if cuda:
                torch.cuda.synchronize()
            collect_s = time.monotonic() - t0

            d = rollout.data
            obs = d['observation'].reshape(-1, PRIV_OBS_RAW_DIM)
            old_lp = d['log_prob'].reshape(-1)
            adv, ret = d['advantage'].reshape(-1), d['return'].reshape(-1)
            z_flat = torch.stack(rollout_z, dim=0).reshape(-1, NUM_SYNERGIES)
            dec_flat = torch.stack(rollout_dec, dim=0).reshape(-1)
            rollout_z.clear()
            rollout_dec.clear()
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
                for s0 in range(0, m_total, c_mb):
                    idx = order[s0:s0 + c_mb]
                    vloss = 0.5 * ((critic(obs[idx]) - ret[idx]) / 100.0).square().mean()
                    copt.zero_grad()
                    vloss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    copt.step()
                    vl_sum += float(vloss.detach())
                    c_cnt += 1

            act_stats = dict(
                actor_steps=0, kl=0.0, pl=0.0, clipfrac=0.0, reverted=0,
                lr_mult=lr_mult, z_std=0.0, z_maxabs=0.0, dec_frac=float(dec_flat.float().mean()),
            )
            if it >= a.critic_warmup:
                act_stats = synergy_ppo_update(
                    teacher, popt, obs, z_flat, old_lp, adv, dec_flat,
                    epochs=a.epochs, minibatch=a.minibatch, clip=a.clip,
                    target_kl=a.target_kl, lr_mult=lr_mult, base_lr=a.lr,
                    anchor_obs=anc_obs, z_anchor=a.z_anchor,
                    cem_obs=cem_obs, cem_z=cem_z, cem_bc_weight=a.cem_bc_weight,
                    heartbeat=ctx['heartbeat'],
                )
                lr_mult = act_stats['lr_mult']
                reverted += act_stats['reverted']

            it += 1
            by = {c: dict(n=0, fell=0, survived=0) for c in (*V3_CONDITIONS, 'mixed_focus', 'stagger')}
            for kind, fell, stag, fmix in finished:
                key = 'mixed_focus' if fmix else ('stagger' if (stag and kind != 'heavy') else kind)
                by[key]['n'] += 1
                by[key]['fell'] += fell
                by[key]['survived'] += not fell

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

            row = dict(
                iteration=it,
                steps=total,
                decisions_per_s=round(m_total / collect_s, 1),
                update_s=round(time.monotonic() - t1, 2),
                mean_ret=round(float(ret.mean()), 2),
                episodes={k: v for k, v in by.items() if v['n']},
                mixed_scale=round(float(cur_mixed_scale[0]), 3),
                mixed_focus_rate=(None if last_mf_rate is None else last_mf_rate),
                heavy_rate=(None if by['heavy']['n'] == 0 else round(by['heavy']['survived'] / by['heavy']['n'], 4)),
                reverted=reverted,
                **{k: round(act_stats[k], 4) for k in ('kl', 'clipfrac', 'z_std', 'z_maxabs', 'dec_frac', 'lr_mult')},
                vl=round(vl_sum / max(1, c_cnt), 5),
                wall=round(time.monotonic() - started),
            )
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)
            if it >= a.critic_warmup and float(cur_mixed_scale[0]) > best_scale_seen + 1e-4:
                best_scale_seen = float(cur_mixed_scale[0])
                save('best_scale')
            if it >= 15 and window_mf_rate is not None and window_mf_rate > best_mf_rate + 1e-4:
                best_mf_rate = window_mf_rate
                save('best_rate')
            if a.save_every > 0 and it >= a.critic_warmup and it % a.save_every == 0:
                save(f'{it:05d}')
    finally:
        save('ppo')
        if ctx['heartbeat'] is not None:
            ctx['heartbeat'].close()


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
                hold_ticks=ht,
                eval_s=round(dt_s, 1),
                total_survived=tot_surv,
                total_cases=len(rows),
                summary=summary,
                rows=rows,
            )

            print(f"\n=== {name} (it={ck.get('iteration')} hold={ht} | {dt_s:.1f}s) | TOTAL {tot_surv}/{len(rows)} ===", flush=True)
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
    p.add_argument('--mode', choices=('cem', 'bc', 'ppo', 'eval-v2'), required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cloud-unthrottled', action='store_true')
    p.add_argument('--init', type=Path)
    p.add_argument('--resume-ckpt', type=Path, default=None)
    p.add_argument('--templates-npz', type=Path, default=None)
    p.add_argument('--templates', type=int, default=64)
    p.add_argument('--out', type=Path)
    p.add_argument('--worlds', type=int, default=512)
    p.add_argument('--control-space', choices=('u', 'u_clip'), default='u_clip')
    p.add_argument('--obs-mode', choices=('full2338', 'compact238'), default='compact238')
    p.add_argument('--shield-base', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=82112855)
    p.add_argument('--pause-ms', type=float, default=9.0)
    p.add_argument('--substep-pause-ms', type=float, default=3.5)
    p.add_argument('--substep-chunk', type=int, default=5)
    p.add_argument('--warp-limit', type=float, default=4.2e9)

    # CEM args
    p.add_argument('--batches', type=int, default=6)
    p.add_argument('--cases-per-batch', type=int, default=8)
    p.add_argument('--pop', type=int, default=64)
    p.add_argument('--elite', type=int, default=10)
    p.add_argument('--gens', type=int, default=10)
    p.add_argument('--knots', type=int, default=8)
    p.add_argument('--rescue-ticks', type=int, default=120)

    # BC args
    p.add_argument('--library', type=Path, default=None)
    p.add_argument('--bc-steps', type=int, default=2500)
    p.add_argument('--bc-batch', type=int, default=512)
    p.add_argument('--anc-weight', type=float, default=0.08)

    # PPO args
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--horizon', type=int, default=1500)
    p.add_argument('--hold-ticks', type=int, default=3)
    p.add_argument('--mix-v3', default='calm:0.05,wind:0.06,lateral:0.09,back:0.10,mixed:0.55,heavy:0.15')
    p.add_argument('--iterations', type=int, default=100)
    p.add_argument('--seconds', type=float, default=1200.0)
    p.add_argument('--critic-warmup', type=int, default=5)
    p.add_argument('--lr', type=float, default=8e-5)
    p.add_argument('--critic-lr', type=float, default=5e-4)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=512)
    p.add_argument('--target-kl', type=float, default=0.035)
    p.add_argument('--clip', type=float, default=0.20)
    p.add_argument('--z-anchor', type=float, default=0.02)
    p.add_argument('--cem-bc-weight', type=float, default=0.25)
    p.add_argument('--mixed-scale-start', type=float, default=0.60)
    p.add_argument('--mixed-scale-end', type=float, default=1.10)
    p.add_argument('--curriculum-up', type=float, default=0.55)
    p.add_argument('--curriculum-down', type=float, default=0.25)
    p.add_argument('--curriculum-step', type=float, default=0.10)
    p.add_argument('--gamma', type=float, default=0.995)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--alive-bonus', type=float, default=0.50)
    p.add_argument('--fall-penalty', type=float, default=60.0)
    p.add_argument('--save-every', type=int, default=25)

    # Eval args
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
    if a.mode == 'cem':
        if a.init is None or a.out is None:
            raise ValueError('--init and --out are required for --mode cem')
        _cem_main(a)
    elif a.mode == 'bc':
        if a.library is None or a.out is None:
            raise ValueError('--library and --out are required for --mode bc')
        _bc_main(a)
    elif a.mode == 'ppo':
        if a.init is None or a.out is None:
            raise ValueError('--init and --out are required for --mode ppo')
        _ppo_main(a)
    else:
        if any(x is None for x in (a.best_j, a.teacher_ckpt, a.cases_json, a.selection_report, a.init_states_npz, a.out_json)):
            raise ValueError('eval-v2 requires --best-j, --teacher-ckpt, --cases-json, --selection-report, --init-states-npz, --out-json')
        _eval_v2_main(a)


if __name__ == '__main__':
    main()
