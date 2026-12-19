"""Dedicated Bridge Stand-Up-and-Walk Teacher & Composite Recovery Controller.

Architecture:
1. Frozen `73/80 skill-v3` on calm ticks (`mode == 0`, 0.0 delta).
2. Frozen Stage 3 `r5` (`82/100 + 6/10 Heavy`) on crisis catch & arrest (`mode == 1`).
3. Dedicated `bridge_walk` 37-DOF `LatticeActor` initialized from `teacher_walk380.npz`
   BC and trained on harvested `r5` post-recovery RSI states to stand upright cleanly
   and resume relaxed normal walking (`mode == 2`), optionally handing back to `skill-v3`.

Modes:
- `harvest-rsi`: Run `r5` on heavy/back/lateral/mixed hits and save diverse post-recovery
  `(qpos, qvel, act)` states prepended with clean `teacher_walk380.npz` frames.
- `train`: Walk-BC init + PPO on harvested `r5` post-recovery RSI states with pure-walk AMP.
- `eval-v2`: Evaluate `CompositeRecoveryController` on `v2 selection` + `Heavy Showcase`.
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.train_bridge_walk_teacher', *sys.argv[1:]], _env)

import argparse
from concurrent.futures import ThreadPoolExecutor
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
from scripts.train_gated_amp_teacher import (
    AMP_FEAT_DIM,
    AMPDiscriminator,
    AMPReplayRing,
    GatedHierRecoveryController,
    compute_gate_signals,
    load_mocap_amp_and_bc_data,
    parse_mix_gated,
    update_amp_discriminator,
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


def _setup_warp(device_str: str, cloud_unthrottled: bool, warp_limit: float):
    """Initialize Warp + MJWarp on Linux datacenter VM or paced WSL2 host."""
    if cloud_unthrottled:
        if Path('/dev/dxg').exists() or 'microsoft' in os.uname().release.lower():
            raise RuntimeError('Refusing --cloud-unthrottled on WSL2/WDDM host!')
        import importlib.metadata
        import warp as wp
        import mujoco_warp as mjw
        wp.init()
        wp.set_device(device_str)
        versions = {name: importlib.metadata.version(name) for name in ('mujoco', 'mujoco-warp', 'warp-lang')}
        from scripts.mjwarp_tools import put_pinned_model
    else:
        from scripts.mjwarp_tools import load_warp, put_pinned_model
        wp, mjw, versions = load_warp(device_str)

    cuda = device_str.startswith('cuda')
    heartbeat = guard = None
    if cuda:
        from human_fly.vram_heartbeat import Heartbeat
        from scripts.benchmark_mjwarp import AllocationBudget
        heartbeat = Heartbeat(torch)
        wdev = wp.get_device(device_str)
        guard = AllocationBudget(
            wdev.get_allocator(),
            int(max(warp_limit, 14e9)) if cloud_unthrottled else int(warp_limit),
        )
        wp.set_device_allocator(wdev, guard)
    return wp, mjw, put_pinned_model, versions, heartbeat


class CompositeRecoveryController:
    """Three-mode gated controller: `skill-v3` (0) -> `r5` crisis (1) -> `bridge_walk` (2)."""

    def __init__(
        self,
        n_worlds: int,
        base_student: nn.Module | None,
        r5_actor: LatticeActor,
        r5_obs_norm: RunningObsNorm,
        bridge_actor: LatticeActor,
        bridge_obs_norm: RunningObsNorm,
        mapper: MuscleMapper,
        struct: SkeletonStructure,
        *,
        alpha_smooth: float = 0.65,
        bridge_entry_ticks: int = 12,
        bridge_blend_ticks: int = 10,
        min_r5_ticks: int = 25,
        clean_exit_ticks: int = 12,
        ramp_ticks: int = 12,
        allow_skill_v3_handback: bool = False,
        device: torch.device = torch.device('cpu'),
    ):
        self.n_worlds = int(n_worlds)
        self.base_student = base_student
        self.r5_actor = r5_actor
        self.r5_obs_norm = r5_obs_norm
        self.bridge_actor = bridge_actor
        self.bridge_obs_norm = bridge_obs_norm
        self.mapper = mapper
        self.struct = struct
        self.alpha = float(alpha_smooth)
        self.bridge_entry_ticks = int(bridge_entry_ticks)
        self.bridge_blend_ticks = int(bridge_blend_ticks)
        self.min_r5_ticks = int(min_r5_ticks)
        self.clean_exit_ticks = int(clean_exit_ticks)
        self.ramp_ticks = int(ramp_ticks)
        self.allow_skill_v3_handback = bool(allow_skill_v3_handback)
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

        self.mode = torch.zeros((self.n_worlds,), device=device, dtype=torch.int64)
        self.ticks_in_r5 = torch.zeros((self.n_worlds,), device=device, dtype=torch.int64)
        self.bridge_streak = torch.zeros((self.n_worlds,), device=device, dtype=torch.int64)
        self.bridge_blend = torch.zeros((self.n_worlds,), device=device, dtype=torch.int64)
        self.calm_streak = torch.zeros((self.n_worlds,), device=device, dtype=torch.int64)
        self.ramp_step = torch.zeros((self.n_worlds,), device=device, dtype=torch.int64)
        self.a_filt_r5 = torch.zeros((self.n_worlds, ACT_DIM), device=device, dtype=torch.float32)
        self.a_filt_bridge = torch.zeros((self.n_worlds, ACT_DIM), device=device, dtype=torch.float32)
        self.stud_state = None

    def reset_worlds(self, idx: torch.Tensor | list[int]) -> None:
        idx_t = torch.as_tensor(idx, device=self.device, dtype=torch.long)
        if len(idx_t) == 0:
            return
        self.mode[idx_t] = 0
        self.ticks_in_r5[idx_t] = 0
        self.bridge_streak[idx_t] = 0
        self.bridge_blend[idx_t] = 0
        self.calm_streak[idx_t] = 0
        self.ramp_step[idx_t] = 0
        self.a_filt_r5[idx_t] = 0.0
        self.a_filt_bridge[idx_t] = 0.0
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
        del sample_dist
        dev = self.device
        idx = torch.arange(self.n_worlds, device=dev, dtype=torch.long) if active_idx is None else active_idx
        bsz = len(idx)

        if self.base_student is not None:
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

        trigger_now, clean_now = compute_gate_signals(raw_2314, settle_clean=True)
        if force_trigger is not None:
            trigger_now = trigger_now | force_trigger.to(dev).bool()

        raw = raw_2314[:, :2304]
        frc = raw_2314[:, 2304:2307]
        imp = raw_2314[:, 2307:2310]
        boh = raw_2314[:, 2310:2314]
        f_xy = torch.linalg.vector_norm(frc[:, :2], dim=-1)
        imp_xy = torch.linalg.vector_norm(imp[:, :2], dim=-1)
        arm_hit = ((boh[:, 1] > 0.5) | (boh[:, 2] > 0.5)) & ((f_xy >= 115.0) | (imp_xy >= 22.0))
        head_hit = boh[:, 3] > 0.5
        hn = torch.hypot(raw[:, 1], raw[:, 3]).clamp_min(1e-6)
        c_h = raw[:, 1] / hn
        s_h = raw[:, 3] / hn
        v_fwd = c_h * raw[:, 86] + s_h * raw[:, 87]
        v_lat = -s_h * raw[:, 86] + c_h * raw[:, 87]
        w_yaw = raw[:, 91]
        pz = raw[:, 0]
        up_r = raw[:, 6]

        crisis_hold = (
            (f_xy >= 25.0) | (imp_xy >= 12.0) | head_hit | arm_hit
            | (up_r < 0.89) | (pz < 0.80) | (v_fwd < 0.30)
            | (v_lat.abs() > 0.90) | (c_h < 0.35) | (w_yaw.abs() > 3.2)
        )
        re_crisis = (
            (f_xy >= 90.0) | (imp_xy >= 25.0) | head_hit | arm_hit
            | (up_r < 0.86) | (pz < 0.77) | (v_fwd < 0.15)
            | (v_lat.abs() > 1.15) | (c_h < 0.20) | (w_yaw.abs() > 4.0)
        )
        if force_trigger is not None:
            re_crisis = re_crisis | force_trigger.to(dev).bool()

        prev_mode = self.mode[idx]
        prev_tr5 = self.ticks_in_r5[idx]
        prev_bs = self.bridge_streak[idx]
        prev_bb = self.bridge_blend[idx]
        prev_cs = self.calm_streak[idx]
        prev_rs = self.ramp_step[idx]

        enter_r5_from_calm = (prev_mode == 0) & trigger_now
        enter_r5_from_bridge = (prev_mode == 2) & re_crisis
        enter_r5 = enter_r5_from_calm | enter_r5_from_bridge

        in_r5_cur = (prev_mode == 1)
        tr5_next = torch.where(in_r5_cur, prev_tr5 + 1, torch.zeros_like(prev_tr5))
        bs_cand = torch.where((~crisis_hold) & (tr5_next >= self.min_r5_ticks), prev_bs + 1, torch.zeros_like(prev_bs))
        bs_next = torch.where(in_r5_cur, bs_cand, torch.zeros_like(prev_bs))
        enter_bridge = in_r5_cur & (bs_next >= self.bridge_entry_ticks)

        stay_bridge = (prev_mode == 2) & (~re_crisis)
        next_mode_pre_hb = torch.where(
            enter_r5,
            torch.ones_like(prev_mode),
            torch.where(
                enter_bridge | stay_bridge,
                torch.full_like(prev_mode, 2),
                torch.where(in_r5_cur, torch.ones_like(prev_mode), torch.zeros_like(prev_mode)),
            ),
        )
        tr5_next = torch.where(next_mode_pre_hb == 1, tr5_next, torch.zeros_like(tr5_next))
        bs_next = torch.where(next_mode_pre_hb == 1, bs_next, torch.zeros_like(bs_next))

        bb_next = torch.where(
            enter_bridge,
            torch.ones_like(prev_bb),
            torch.where(
                stay_bridge,
                (prev_bb + 1).clamp_max(self.bridge_blend_ticks + 1),
                torch.zeros_like(prev_bb),
            ),
        )

        if self.allow_skill_v3_handback:
            can_hb = stay_bridge & (bb_next > self.bridge_blend_ticks)
            cs_next = torch.where(
                can_hb & clean_now & (~trigger_now),
                prev_cs + 1,
                torch.zeros_like(prev_cs),
            )
            start_ramp = can_hb & (~trigger_now) & (cs_next >= self.clean_exit_ticks)
            rs_next = torch.where(
                can_hb & (~trigger_now) & (start_ramp | (prev_rs > 0)),
                prev_rs + 1,
                torch.zeros_like(prev_rs),
            )
            just_hb = can_hb & (~trigger_now) & (rs_next > self.ramp_ticks)
        else:
            cs_next = torch.zeros_like(prev_cs)
            rs_next = torch.zeros_like(prev_rs)
            just_hb = torch.zeros_like(stay_bridge)

        next_mode = torch.where(just_hb, torch.zeros_like(next_mode_pre_hb), next_mode_pre_hb)
        bb_next = torch.where(next_mode == 2, bb_next, torch.zeros_like(bb_next))
        cs_next = torch.where(next_mode == 2, cs_next, torch.zeros_like(cs_next))
        rs_next = torch.where(next_mode == 2, rs_next, torch.zeros_like(rs_next))

        u_bb = (bb_next.float() / float(max(1, self.bridge_blend_ticks))).clamp(0.0, 1.0)
        w_br = torch.where(
            next_mode == 2,
            0.5 * (1.0 - torch.cos(math.pi * u_bb)),
            torch.zeros((bsz,), device=dev, dtype=torch.float32),
        )
        u_hb = (rs_next.float() / float(max(1, self.ramp_ticks))).clamp(0.0, 1.0)
        w_rec = torch.where(
            next_mode > 0,
            0.5 * (1.0 + torch.cos(math.pi * u_hb)),
            torch.zeros((bsz,), device=dev, dtype=torch.float32),
        )

        need_r5 = (next_mode == 1) | ((next_mode == 2) & (bb_next <= self.bridge_blend_ticks))
        need_br = next_mode == 2

        q_cur_a = None
        if bool((enter_r5 | enter_bridge).any()):
            q_cur_a = qdes_to_actions(qpos[:, self.indep_q_t].float(), self.q_def_t, self.pos_span_t, self.neg_span_t)

        a_r5_prev = self.a_filt_r5[idx]
        if bool(enter_r5.any()):
            a_r5_prev = torch.where(enter_r5.unsqueeze(-1), q_cur_a, a_r5_prev)
        a_br_prev = self.a_filt_bridge[idx]
        if bool(enter_bridge.any()):
            a_br_prev = torch.where(enter_bridge.unsqueeze(-1), q_cur_a, a_br_prev)

        act_out = act_base.clone()
        act_r5 = torch.zeros((bsz, 700), device=dev, dtype=torch.float32)
        act_br = torch.zeros((bsz, 700), device=dev, dtype=torch.float32)
        cue_ones = torch.ones((bsz,), device=dev, dtype=torch.float32)
        vel_cmds = self.vel_cmd_fix.unsqueeze(0).expand(bsz, -1)

        if bool(need_r5.any()):
            r5_loc = torch.nonzero(need_r5, as_tuple=False).flatten()
            obs_r5, _, _ = compute_hier_obs(
                raw_2314[r5_loc], qpos[r5_loc], qvel[r5_loc], self.indep_q_t, self.indep_d_t,
                self.q_def_t, self.half_rng_t, foot_clr_4[r5_loc], a_r5_prev[r5_loc], vel_cmds[r5_loc], cue_ones[r5_loc],
            )
            a_r5_cmd = self.r5_actor.mean_only(self.r5_obs_norm(obs_r5)).clamp(-1.0, 1.0)
            a_r5_nxt = (1.0 - self.alpha) * a_r5_prev[r5_loc] + self.alpha * a_r5_cmd
            a_r5_prev = a_r5_prev.clone()
            a_r5_prev[r5_loc] = a_r5_nxt
            q_des_r5 = actions_to_qdes(a_r5_nxt, self.q_def_t, self.pos_span_t, self.neg_span_t, self.jnt_lo_t, self.jnt_hi_t)
            act_r5[r5_loc] = self.mapper.pd_targets_to_actions(
                qpos[r5_loc], qvel[r5_loc], act_len[r5_loc], act_vel[r5_loc], J_m[r5_loc], q_des_r5,
            )

        if bool(need_br.any()):
            br_loc = torch.nonzero(need_br, as_tuple=False).flatten()
            obs_br, _, _ = compute_hier_obs(
                raw_2314[br_loc], qpos[br_loc], qvel[br_loc], self.indep_q_t, self.indep_d_t,
                self.q_def_t, self.half_rng_t, foot_clr_4[br_loc], a_br_prev[br_loc], vel_cmds[br_loc], cue_ones[br_loc],
            )
            a_br_cmd = self.bridge_actor.mean_only(self.bridge_obs_norm(obs_br)).clamp(-1.0, 1.0)
            a_br_nxt = (1.0 - self.alpha) * a_br_prev[br_loc] + self.alpha * a_br_cmd
            a_br_prev = a_br_prev.clone()
            a_br_prev[br_loc] = a_br_nxt
            q_des_br = actions_to_qdes(a_br_nxt, self.q_def_t, self.pos_span_t, self.neg_span_t, self.jnt_lo_t, self.jnt_hi_t)
            act_br[br_loc] = self.mapper.pd_targets_to_actions(
                qpos[br_loc], qvel[br_loc], act_len[br_loc], act_vel[br_loc], J_m[br_loc], q_des_br,
            )

        self.a_filt_r5[idx] = torch.where(need_r5.unsqueeze(-1), a_r5_prev, torch.zeros_like(a_r5_prev))
        self.a_filt_bridge[idx] = torch.where(need_br.unsqueeze(-1), a_br_prev, torch.zeros_like(a_br_prev))
        self.mode[idx] = next_mode
        self.ticks_in_r5[idx] = tr5_next
        self.bridge_streak[idx] = bs_next
        self.bridge_blend[idx] = bb_next
        self.calm_streak[idx] = cs_next
        self.ramp_step[idx] = rs_next

        rec_loc = torch.nonzero(next_mode > 0, as_tuple=False).flatten()
        if len(rec_loc):
            wb = w_br[rec_loc].unsqueeze(-1)
            wr = w_rec[rec_loc].unsqueeze(-1)
            act_rec = (1.0 - wb) * act_r5[rec_loc] + wb * act_br[rec_loc]
            act_out[rec_loc] = ((1.0 - wr) * act_base[rec_loc] + wr * act_rec).clamp(-1.0, 1.0)

        return dict(
            actions=act_out,
            in_rec=(next_mode > 0),
            mode=next_mode,
            w_rec=w_rec,
            just_handed_back=just_hb,
        )


def _harvest_rsi_main(a):
    """Harvest diverse `r5` post-recovery physical states for `bridge_walk` RSI training."""
    import mujoco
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

    a.out_rsi_npz.parent.mkdir(parents=True, exist_ok=True)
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
    wm, _ = put_pinned_model(model, mjw, wp)

    zt = np.load(a.templates_npz, allow_pickle=False)
    n_tpl = min(64, len(zt['qpos']))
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
    ck_r5 = torch.load(a.r5_ckpt, map_location='cpu', weights_only=False)
    r5_obs_norm = RunningObsNorm(OBS_DIM).to(dev).eval()
    r5_obs_norm.load_state_dict(ck_r5['obs_norm_state_dict'])
    r5_actor = LatticeActor().to(dev).eval()
    r5_actor.load_state_dict(ck_r5['actor_state_dict'])

    mix_names, mix_probs = parse_mix_gated(a.mix_harvest)
    hz_eval = 720
    sched_len = hz_eval + 75
    recent_imp_sched = torch.zeros((n, sched_len, 3), dtype=torch.float32, device=dev)
    body_oh_sched = torch.zeros((n, sched_len, 4), dtype=torch.float32, device=dev)
    next_horizons = np.full(n, hz_eval, dtype=np.int64)

    def make_world_schedule(i: int):
        cond = str(rng.choice(mix_names, p=mix_probs))
        off = 0
        if cond in ('back', 'lateral'):
            tc = training_case(rng, cond)
            force, bodies = make_schedule(tc)
            p0 = int(tc['pulses'][0]['start_tick']) if tc['pulses'] else 100
            off = max(0, p0 - int(rng.integers(12, 24)))
        elif cond == 'heavy':
            force = np.zeros((sched_len, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            t_p = int(rng.integers(12, 24))
            rh = rng.random()
            if rh < 0.45:
                bname, dur, strength = 'head_neck', int(rng.integers(4, 9)), float(rng.uniform(160.0, 320.0))
            elif rh < 0.78:
                bname, dur, strength = str(rng.choice(('humerus_l', 'humerus_r'))), int(rng.integers(15, 35)), float(rng.uniform(95.0, 170.0))
            else:
                bname, dur, strength = 'thoracic1', int(rng.integers(20, 45)), float(rng.uniform(110.0, 290.0))
            ang = float(rng.uniform(-math.pi, math.pi))
            force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
            bodies[t_p:t_p + dur] = [bname] * dur
        else:
            force = np.zeros((sched_len, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            n_p = int(rng.choice((1, 2)))
            t_p = int(rng.integers(12, 24))
            for _ in range(n_p):
                bname = str(rng.choice(('humerus_r', 'humerus_l', 'thoracic1')))
                dur = int(rng.integers(6, 32))
                strength = float(rng.uniform(45.0, 175.0))
                ang = float(rng.uniform(-math.pi, math.pi))
                if t_p + dur <= hz_eval:
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                    bodies[t_p:t_p + dur] = [bname] * dur
                t_p += dur + int(rng.integers(90, 150))
        if off > 0:
            force = np.vstack((force[off:], np.zeros((off, 3), dtype=np.float64)))
            bodies = bodies[off:] + ['thoracic1'] * off
        if len(force) < sched_len:
            pad = sched_len - len(force)
            force = np.vstack((force, np.zeros((pad, 3), dtype=np.float64)))
            bodies = bodies + ['thoracic1'] * pad
        else:
            force = force[:sched_len]
            bodies = bodies[:sched_len]
        rimp, _, boh = _schedule_aux_v3(force, bodies)
        recent_imp_sched[i] = torch.from_numpy(rimp).to(dev)
        body_oh_sched[i] = torch.from_numpy(boh).to(dev)
        bids = np.asarray([body_id[b] for b in bodies], dtype=np.int64)
        return torch.from_numpy(force).to(dev, dtype=torch.float32), torch.from_numpy(bids).to(dev)

    f_list, b_list = zip(*[make_world_schedule(i) for i in range(n)])
    backend_holder = [None]

    def schedules(indices):
        fs, bs = zip(*[make_world_schedule(i) for i in indices.tolist()])
        return torch.stack(fs), torch.stack(bs)

    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=key_ids, pelvis=helper.root, upper=helper.upper, floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=torch.as_tensor(cmd_vec, device=dev, dtype=torch.float32).unsqueeze(0).expand(n, -1).contiguous(),
        horizons=torch.tensor(next_horizons.copy(), device=dev, dtype=torch.int64),
        choose_templates=lambda indices: torch.randint(0, n_tpl, indices.shape, device=dev),
        force=torch.stack(f_list), force_body=torch.stack(b_list), choose_schedules=schedules,
        use_cuda_graph=bool(cuda and a.cloud_unthrottled),
        pacer=GentleGpuPacer(torch, wp, enabled=(cuda and not a.cloud_unthrottled), pause_ms=a.pause_ms, substep_pause_ms=a.substep_pause_ms),
        substep_chunk=5,
    )
    backend_holder[0] = backend

    qpos_live = wp.to_torch(wd.qpos)
    qvel_live = wp.to_torch(wd.qvel)
    act_live = wp.to_torch(wd.act)
    actlen_live = wp.to_torch(wd.actuator_length)
    actvel_live = wp.to_torch(wd.actuator_velocity)
    xpos_live = wp.to_torch(wd.xpos)
    floor_z = float(first.geom_xpos[model.geom('floor').id, 2])
    tr_id, cr_id, tl_id, cl_id = body_id['toes_r'], body_id['calcn_r'], body_id['toes_l'], body_id['calcn_l']

    ctrl = GatedHierRecoveryController(
        n, base_student, r5_actor, r5_obs_norm, mapper, struct,
        alpha_smooth=float(ck_r5.get('alpha_smooth', 0.65)),
        clean_exit_ticks=int(ck_r5.get('clean_exit_ticks', 18)),
        ramp_ticks=int(ck_r5.get('ramp_ticks', 15)),
        yaw_compass=bool(ck_r5.get('yaw_compass', True)),
        settle_clean=bool(ck_r5.get('settle_clean', False)),
        device=dev,
    )

    all_idx = torch.arange(n, device=dev, dtype=torch.int64)
    backend.needs_reset.fill_(True)
    raw_cur = backend.reset(all_idx)
    ctrl.reset_worlds(all_idx)
    since_pulse_ticks = torch.full((n,), 999.0, device=dev, dtype=torch.float32)
    last_sample_tick = torch.full((n,), -100, device=dev, dtype=torch.int64)

    qpos_list, qvel_list, act_list, stats_rows = [], [], [], []
    target_n = int(a.harvest_count)

    try:
        for _ in range(10):
            for _ in range(64):
                t_clamp = backend.ticks.clamp_max(backend.force.shape[1] - 1)
                raw2314 = torch.cat((raw_cur, backend.force[backend.rows, t_clamp], recent_imp_sched[backend.rows, t_clamp], body_oh_sched[backend.rows, t_clamp]), dim=1)
                jm = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                fc4 = torch.stack((
                    xpos_live[:, tr_id, 2] - floor_z, xpos_live[:, cr_id, 2] - floor_z,
                    xpos_live[:, tl_id, 2] - floor_z, xpos_live[:, cl_id, 2] - floor_z,
                ), dim=-1)
                step_res = ctrl.step_batch(raw2314, qpos_live, qvel_live, actlen_live, actvel_live, jm, fc4, sample_dist=False)
                obs_next, _, term, trunc = backend.step(step_res['actions'])

                t_c = (backend.ticks - 1).clamp(0, backend.force.shape[1] - 1)
                frc_now = backend.force[backend.rows, t_c].norm(dim=-1) > 25.0
                since_pulse_ticks = torch.where(frc_now, torch.zeros_like(since_pulse_ticks), (since_pulse_ticks + 1.0).clamp_max(999.0))

                up_r = backend.mechanics['upright']
                pz = backend.mechanics['pelvis_height']
                v_com = backend.mechanics['com_velocity']
                hn = torch.hypot(obs_next[:, 1], obs_next[:, 3]).clamp_min(1e-6)
                c_h, s_h = obs_next[:, 1] / hn, obs_next[:, 3] / hn
                v_fwd = c_h * v_com[:, 0] + s_h * v_com[:, 1]
                v_lat = -s_h * v_com[:, 0] + c_h * v_com[:, 1]
                hd_f = c_h * obs_next[:, 2274] + s_h * obs_next[:, 2275]

                elig = (
                    step_res['in_rec']
                    & (since_pulse_ticks >= 35.0)
                    & (backend.force[backend.rows, t_c].norm(dim=-1) < 5.0)
                    & (~term) & (~trunc)
                    & (up_r > 0.87) & (pz > 0.78)
                    & (v_fwd > 0.25) & (v_lat.abs() < 1.0) & (c_h > 0.55)
                    & ((backend.ticks - last_sample_tick) >= 25)
                )
                if bool(elig.any()) and len(qpos_list) < target_n:
                    e_idx = torch.nonzero(elig, as_tuple=False).flatten()
                    e_idx = e_idx[torch.randperm(len(e_idx), device=dev)][:min(16, target_n - len(qpos_list))]
                    last_sample_tick[e_idx] = backend.ticks[e_idx]
                    qpos_list.append(qpos_live[e_idx].detach().cpu().numpy())
                    qvel_list.append(qvel_live[e_idx].detach().cpu().numpy())
                    act_list.append(act_live[e_idx].detach().cpu().numpy())
                    for j in e_idx.tolist():
                        stats_rows.append((float(up_r[j]), float(pz[j]), float(v_fwd[j]), float(hd_f[j])))

                done_idx = torch.nonzero(term | trunc, as_tuple=False).flatten()
                if len(done_idx):
                    raw_cur = backend.reset(done_idx)
                    if len(done_idx) != n:
                        raw_cur = backend.observation
                    ctrl.reset_worlds(done_idx)
                    since_pulse_ticks[done_idx] = 999.0
                    last_sample_tick[done_idx] = -100
                else:
                    raw_cur = obs_next
                if len(stats_rows) >= target_n:
                    break
            if len(stats_rows) >= target_n:
                break
            if heartbeat is not None:
                heartbeat.beat()
    finally:
        if heartbeat is not None:
            heartbeat.close()

    q_rsi = np.concatenate(qpos_list, axis=0)[:target_n]
    v_rsi = np.concatenate(qvel_list, axis=0)[:target_n]
    act_rsi = np.concatenate(act_list, axis=0)[:target_n]

    zw = np.load(a.walk_clip_npz, allow_pickle=False)
    n_walk = min(64, len(zw['qpos']))
    w_idx = np.linspace(0, len(zw['qpos']) - 1, n_walk, dtype=np.int64)
    q_w = zw['qpos'][w_idx].astype(np.float32)
    v_w = zw['qvel'][w_idx].astype(np.float32)
    if 'act' in zw.files:
        act_w = zw['act'][w_idx].astype(np.float32) if zw['act'].ndim == 2 else np.broadcast_to(zw['act'].astype(np.float32), (n_walk, model.nu)).copy()
    else:
        act_w = np.full((n_walk, model.nu), 0.05, dtype=np.float32)

    q_all = np.concatenate((q_w, q_rsi.astype(np.float32)), axis=0)
    v_all = np.concatenate((v_w, v_rsi.astype(np.float32)), axis=0)
    act_all = np.concatenate((act_w, act_rsi.astype(np.float32)), axis=0)
    np.savez(a.out_rsi_npz, qpos=q_all, qvel=v_all, act=act_all, n_walk=np.int64(n_walk))

    st_arr = np.asarray(stats_rows, dtype=np.float64)
    print(
        f'Harvested {len(q_rsi)} r5 post-recovery states (+{n_walk} walk -> {len(q_all)} total) -> {a.out_rsi_npz} | '
        f'up_r={st_arr[:,0].mean():.3f} pz={st_arr[:,1].mean():.3f} v_fwd={st_arr[:,2].mean():.2f} hd_f={st_arr[:,3].mean():+.3f}',
        flush=True,
    )


DEFAULT_NATURAL_GAIT_TARGETS = {
    'hdf': -0.055,
    'elb': 0.50,
    'hand_z': -0.025,
    'hand_fwd': 0.06,
    'sh_elv': 0.48,
}


def natural_gait_indices(struct: SkeletonStructure, helper, body_id: dict[str, int]) -> dict[str, int]:
    """Return body, shoulder, and elbow joint indices for natural-gait shaping & metrics."""
    return dict(
        pelv_id=int(helper.root),
        tr_id=int(body_id['toes_r']),
        cr_id=int(body_id['calcn_r']),
        tl_id=int(body_id['toes_l']),
        cl_id=int(body_id['calcn_l']),
        hum_r_id=int(body_id['humerus_r']),
        hum_l_id=int(body_id['humerus_l']),
        uln_r_id=int(body_id['ulna_r']),
        uln_l_id=int(body_id['ulna_l']),
        hr_id=int(body_id['hand_r']),
        hl_id=int(body_id['hand_l']),
        sh_elv_r_q=int(struct.indep_qpos_idx[struct.indep_names.index('shoulder_elv_r')]),
        sh_elv_l_q=int(struct.indep_qpos_idx[struct.indep_names.index('shoulder_elv_l')]),
        elb_r_q=int(struct.indep_qpos_idx[struct.indep_names.index('elbow_flexion_r')]),
        elb_l_q=int(struct.indep_qpos_idx[struct.indep_names.index('elbow_flexion_l')]),
    )


def compute_heading_rel_kinematics(
    xpos_live: torch.Tensor,
    qpos_live: torch.Tensor,
    obs: torch.Tensor,
    floor_z: float,
    g_idx: dict[str, int],
) -> dict[str, torch.Tensor]:
    """Compute heading-aligned foot/hand positions, head lean, shoulder pitch/abduction, and elbow angles."""
    from scripts.train_hier_omni_teacher import pelvis_heading_cs

    c_h, s_h = pelvis_heading_cs(obs)
    hd_f = c_h * obs[:, 2274] + s_h * obs[:, 2275]
    hd_l = -s_h * obs[:, 2274] + c_h * obs[:, 2275]
    yaw_ang2 = torch.atan2(s_h, c_h).square()

    pelv = xpos_live[:, g_idx['pelv_id']]
    cur_tr = xpos_live[:, g_idx['tr_id']]
    cur_tl = xpos_live[:, g_idx['tl_id']]
    cur_cr = xpos_live[:, g_idx['cr_id']]
    cur_cl = xpos_live[:, g_idx['cl_id']]
    cur_hr = xpos_live[:, g_idx['hr_id']]
    cur_hl = xpos_live[:, g_idx['hl_id']]
    sh_r_vec = xpos_live[:, g_idx['uln_r_id']] - xpos_live[:, g_idx['hum_r_id']]
    sh_l_vec = xpos_live[:, g_idx['uln_l_id']] - xpos_live[:, g_idx['hum_l_id']]
    sh_pitch_r = torch.rad2deg(torch.atan2(c_h * sh_r_vec[:, 0] + s_h * sh_r_vec[:, 1], (-sh_r_vec[:, 2]).clamp_min(1e-4)))
    sh_pitch_l = torch.rad2deg(torch.atan2(c_h * sh_l_vec[:, 0] + s_h * sh_l_vec[:, 1], (-sh_l_vec[:, 2]).clamp_min(1e-4)))
    out_r = -(-s_h * sh_r_vec[:, 0] + c_h * sh_r_vec[:, 1])
    out_l = -s_h * sh_l_vec[:, 0] + c_h * sh_l_vec[:, 1]
    sh_abd_r = torch.rad2deg(torch.atan2(out_r, (-sh_r_vec[:, 2]).clamp_min(1e-4)))
    sh_abd_l = torch.rad2deg(torch.atan2(out_l, (-sh_l_vec[:, 2]).clamp_min(1e-4)))

    tr_rel, tl_rel = cur_tr - pelv, cur_tl - pelv
    hr_rel, hl_rel = cur_hr - pelv, cur_hl - pelv
    return dict(
        c_h=c_h,
        s_h=s_h,
        hd_f=hd_f,
        hd_l=hd_l,
        yaw_ang2=yaw_ang2,
        cur_tr=cur_tr,
        cur_tl=cur_tl,
        hr_toe=cur_tr[:, 2] - floor_z,
        hl_toe=cur_tl[:, 2] - floor_z,
        hc_r=cur_cr[:, 2] - floor_z,
        hc_l=cur_cl[:, 2] - floor_z,
        tr_fwd=c_h * tr_rel[:, 0] + s_h * tr_rel[:, 1],
        tl_fwd=c_h * tl_rel[:, 0] + s_h * tl_rel[:, 1],
        hr_fwd=c_h * hr_rel[:, 0] + s_h * hr_rel[:, 1],
        hl_fwd=c_h * hl_rel[:, 0] + s_h * hl_rel[:, 1],
        hr_z=hr_rel[:, 2],
        hl_z=hl_rel[:, 2],
        sh_elv_r=qpos_live[:, g_idx['sh_elv_r_q']].float(),
        sh_elv_l=qpos_live[:, g_idx['sh_elv_l_q']].float(),
        sh_pitch_r=sh_pitch_r,
        sh_pitch_l=sh_pitch_l,
        sh_abd_r=sh_abd_r,
        sh_abd_l=sh_abd_l,
        elb_r=qpos_live[:, g_idx['elb_r_q']].float(),
        elb_l=qpos_live[:, g_idx['elb_l_q']].float(),
    )


class NaturalGaitSymTracker:
    """Rolling per-world left/right stride-span, hand-swing, shoulder-abduction, stance-duty, and cadence rewards."""

    def __init__(self, n: int, dev: torch.device):
        self.tr_max_fwd = torch.zeros((n,), device=dev, dtype=torch.float32)
        self.tr_min_fwd = torch.zeros((n,), device=dev, dtype=torch.float32)
        self.tl_max_fwd = torch.zeros((n,), device=dev, dtype=torch.float32)
        self.tl_min_fwd = torch.zeros((n,), device=dev, dtype=torch.float32)
        self.hr_lift_pk = torch.zeros((n,), device=dev, dtype=torch.float32)
        self.hl_lift_pk = torch.zeros((n,), device=dev, dtype=torch.float32)
        self.hr_max_fwd = torch.zeros((n,), device=dev, dtype=torch.float32)
        self.hr_min_fwd = torch.zeros((n,), device=dev, dtype=torch.float32)
        self.hl_max_fwd = torch.zeros((n,), device=dev, dtype=torch.float32)
        self.hl_min_fwd = torch.zeros((n,), device=dev, dtype=torch.float32)
        self.r_st_ema = torch.full((n,), 0.76, device=dev, dtype=torch.float32)
        self.l_st_ema = torch.full((n,), 0.76, device=dev, dtype=torch.float32)
        self.r_heel_ema = torch.full((n,), 0.65, device=dev, dtype=torch.float32)
        self.l_heel_ema = torch.full((n,), 0.65, device=dev, dtype=torch.float32)
        self.td_sign = torch.zeros((n,), device=dev, dtype=torch.int8)
        self.last_cross_tick = torch.zeros((n,), device=dev, dtype=torch.float32)
        self.half_stride_ema = torch.full((n,), 29.0, device=dev, dtype=torch.float32)

    def reset(self, idx: torch.Tensor, kin: dict[str, torch.Tensor]) -> None:
        self.tr_max_fwd[idx] = kin['tr_fwd'][idx]
        self.tr_min_fwd[idx] = kin['tr_fwd'][idx]
        self.tl_max_fwd[idx] = kin['tl_fwd'][idx]
        self.tl_min_fwd[idx] = kin['tl_fwd'][idx]
        self.hr_lift_pk[idx] = kin['hr_toe'][idx]
        self.hl_lift_pk[idx] = kin['hl_toe'][idx]
        self.hr_max_fwd[idx] = kin['hr_fwd'][idx]
        self.hr_min_fwd[idx] = kin['hr_fwd'][idx]
        self.hl_max_fwd[idx] = kin['hl_fwd'][idx]
        self.hl_min_fwd[idx] = kin['hl_fwd'][idx]
        self.r_st_ema[idx] = 0.76
        self.l_st_ema[idx] = 0.76
        self.r_heel_ema[idx] = 0.65
        self.l_heel_ema[idx] = 0.65
        td_r = kin['tr_fwd'][idx] - kin['tl_fwd'][idx]
        self.td_sign[idx] = torch.where(
            td_r > 0.06, torch.ones_like(td_r, dtype=torch.int8),
            torch.where(td_r < -0.06, -torch.ones_like(td_r, dtype=torch.int8), torch.zeros_like(td_r, dtype=torch.int8)),
        )
        self.last_cross_tick[idx] = 0.0
        self.half_stride_ema[idx] = 29.0

    def update_and_reward(
        self,
        kin: dict[str, torch.Tensor],
        ticks: torch.Tensor,
        gait_targets: dict[str, float],
    ) -> dict[str, torch.Tensor]:
        tr_fwd, tl_fwd = kin['tr_fwd'], kin['tl_fwd']
        hr_fwd, hl_fwd = kin['hr_fwd'], kin['hl_fwd']
        hr_toe, hl_toe = kin['hr_toe'], kin['hl_toe']
        self.tr_max_fwd.copy_(torch.maximum(tr_fwd, self.tr_max_fwd * 0.992 + tr_fwd * 0.008))
        self.tr_min_fwd.copy_(torch.minimum(tr_fwd, self.tr_min_fwd * 0.992 + tr_fwd * 0.008))
        self.tl_max_fwd.copy_(torch.maximum(tl_fwd, self.tl_max_fwd * 0.992 + tl_fwd * 0.008))
        self.tl_min_fwd.copy_(torch.minimum(tl_fwd, self.tl_min_fwd * 0.992 + tl_fwd * 0.008))
        self.hr_lift_pk.copy_(torch.maximum(hr_toe, self.hr_lift_pk * 0.992 + hr_toe * 0.008))
        self.hl_lift_pk.copy_(torch.maximum(hl_toe, self.hl_lift_pk * 0.992 + hl_toe * 0.008))
        self.hr_max_fwd.copy_(torch.maximum(hr_fwd, self.hr_max_fwd * 0.992 + hr_fwd * 0.008))
        self.hr_min_fwd.copy_(torch.minimum(hr_fwd, self.hr_min_fwd * 0.992 + hr_fwd * 0.008))
        self.hl_max_fwd.copy_(torch.maximum(hl_fwd, self.hl_max_fwd * 0.992 + hl_fwd * 0.008))
        self.hl_min_fwd.copy_(torch.minimum(hl_fwd, self.hl_min_fwd * 0.992 + hl_fwd * 0.008))

        r_st = (torch.minimum(hr_toe, kin['hc_r']) < 0.038).float()
        l_st = (torch.minimum(hl_toe, kin['hc_l']) < 0.038).float()
        self.r_st_ema.lerp_(r_st, 0.02)
        self.l_st_ema.lerp_(l_st, 0.02)
        r_heel = (kin['hc_r'] < 0.048).float()
        l_heel = (kin['hc_l'] < 0.048).float()
        self.r_heel_ema.lerp_(r_heel, 0.02)
        self.l_heel_ema.lerp_(l_heel, 0.02)

        td = tr_fwd - tl_fwd
        tf = ticks.float()
        init_pos = (self.td_sign == 0) & (td > 0.06)
        init_neg = (self.td_sign == 0) & (td < -0.06)
        if bool((init_pos | init_neg).any()):
            self.td_sign = torch.where(init_pos, torch.ones_like(self.td_sign), torch.where(init_neg, -torch.ones_like(self.td_sign), self.td_sign))
            self.last_cross_tick = torch.where(init_pos | init_neg, tf, self.last_cross_tick)
        flip = ((self.td_sign > 0) & (td < -0.06)) | ((self.td_sign < 0) & (td > 0.06))
        if bool(flip.any()):
            dt_t = (tf - self.last_cross_tick).clamp(8.0, 60.0)
            upd = flip & (self.last_cross_tick > 0.5)
            self.half_stride_ema = torch.where(upd, 0.70 * self.half_stride_ema + 0.30 * dt_t, self.half_stride_ema)
            self.last_cross_tick = torch.where(flip, tf, self.last_cross_tick)
            self.td_sign = torch.where(flip, -self.td_sign, self.td_sign)

        hdf_tgt = float(gait_targets['hdf'])
        elb_tgt = max(float(gait_targets['elb']), 0.30)
        hz_tgt = float(gait_targets['hand_z'])
        hf_tgt = float(gait_targets['hand_fwd'])
        sh_tgt = max(float(gait_targets.get('sh_elv', 0.48)), 0.42)

        r_hdf_s = (
            1.00 * (1.0 - (kin['hd_f'] - hdf_tgt).abs() / 0.20).clamp(0.0, 1.0)
            + 1.20 * torch.exp(-((kin['hd_f'] - hdf_tgt) / 0.040).square())
        )
        r_elb_q = 0.40 * (
            (1.0 - (kin['elb_r'] - elb_tgt).abs() / 0.35).clamp(0.0, 1.0)
            + (1.0 - (kin['elb_l'] - elb_tgt).abs() / 0.35).clamp(0.0, 1.0)
        ) + 0.45 * (
            torch.exp(-((kin['elb_r'] - elb_tgt) / 0.18).square())
            + torch.exp(-((kin['elb_l'] - elb_tgt) / 0.18).square())
        )
        r_sh_elv = 0.65 * (
            (1.0 - (kin['sh_elv_r'] - sh_tgt).abs() / 0.45).clamp(0.0, 1.0)
            + (1.0 - (kin['sh_elv_l'] - sh_tgt).abs() / 0.45).clamp(0.0, 1.0)
        ) + 0.65 * (
            torch.exp(-((kin['sh_elv_r'] - sh_tgt) / 0.18).square())
            + torch.exp(-((kin['sh_elv_l'] - sh_tgt) / 0.18).square())
        )
        r_hand_z = 0.40 * (
            (1.0 - (kin['hr_z'] - hz_tgt).abs() / 0.08).clamp(0.0, 1.0)
            + (1.0 - (kin['hl_z'] - hz_tgt).abs() / 0.08).clamp(0.0, 1.0)
        ) + 0.45 * (
            torch.exp(-((kin['hr_z'] - hz_tgt) / 0.040).square())
            + torch.exp(-((kin['hl_z'] - hz_tgt) / 0.040).square())
        )
        r_hand_center = 0.40 * torch.exp(-((0.5 * (hr_fwd + hl_fwd) - hf_tgt) / 0.08).square())
        swing_prod = (hr_fwd - hl_fwd) * (tl_fwd - tr_fwd)
        r_arm_swing = 1.20 * (swing_prod / 0.15).clamp(-0.5, 1.0)

        sym_active = (ticks >= 50).float()
        arm_span_r = (self.hr_max_fwd - self.hr_min_fwd).clamp(0.0, 0.8)
        arm_span_l = (self.hl_max_fwd - self.hl_min_fwd).clamp(0.0, 0.8)
        arm_min_span = torch.minimum(arm_span_r, arm_span_l)
        arm_span_asym = (arm_span_r - arm_span_l).abs()
        r_arm_amp = sym_active * (
            1.00 * (arm_min_span / 0.34).clamp(0.0, 1.0)
            + 0.45 * torch.exp(-(arm_span_asym / 0.08).square())
            + 0.40 * ((-self.hr_min_fwd / 0.08).clamp(0.0, 1.0) + (-self.hl_min_fwd / 0.08).clamp(0.0, 1.0))
        )

        span_r = (self.tr_max_fwd - self.tr_min_fwd).clamp(0.0, 1.2)
        span_l = (self.tl_max_fwd - self.tl_min_fwd).clamp(0.0, 1.2)
        span_min = torch.minimum(span_r, span_l)
        span_asym = (span_r - span_l).abs()
        lift_asym = (self.hr_lift_pk - self.hl_lift_pk).abs()
        r_sym = sym_active * (
            0.90 * torch.exp(-(span_asym / 0.08).square())
            + 1.60 * (span_min / 0.75).clamp(0.0, 1.0)
            + 0.45 * torch.exp(-(lift_asym / 0.040).square())
        )
        r_stance_sym = sym_active * (
            1.80 * torch.exp(-((self.r_st_ema - self.l_st_ema) / 0.040).square())
            + 0.90 * torch.exp(-((0.5 * (self.r_st_ema + self.l_st_ema) - 0.76) / 0.07).square())
        )
        heel_min = torch.minimum(self.r_heel_ema, self.l_heel_ema)
        r_heel_sym = sym_active * (
            2.40 * torch.exp(-((self.r_heel_ema - self.l_heel_ema) / 0.055).square())
            + 2.20 * (heel_min / 0.58).clamp(0.0, 1.0)
            - 1.80 * (0.45 - heel_min).clamp_min(0.0) / 0.30
        )
        r_land = (tr_fwd >= -0.02) & (torch.minimum(hr_toe, kin['hc_r']) < 0.055)
        l_land = (tl_fwd >= -0.02) & (torch.minimum(hl_toe, kin['hc_l']) < 0.055)
        r_tiptoe = (kin['hc_r'] - hr_toe - 0.008).clamp_min(0.0).clamp_max(0.14)
        l_tiptoe = (kin['hc_l'] - hl_toe - 0.008).clamp_min(0.0).clamp_max(0.14)
        r_hs = ((tr_fwd >= 0.05) & (kin['hc_r'] < 0.050) & (kin['hc_r'] <= hr_toe + 0.008)).float()
        l_hs = ((tl_fwd >= 0.05) & (kin['hc_l'] < 0.050) & (kin['hc_l'] <= hl_toe + 0.008)).float()
        r_flat_foot = -18.0 * (r_land.float() * r_tiptoe + l_land.float() * l_tiptoe) + 1.00 * (r_hs + l_hs)
        min_lift_pk = torch.minimum(self.hr_lift_pk, self.hl_lift_pk)
        r_swing_clear = sym_active * (
            1.80 * ((min_lift_pk - 0.055) / 0.065).clamp(0.0, 1.0)
            - 1.50 * (0.090 - min_lift_pk).clamp_min(0.0) / 0.050
        )
        stride_t_ema = 0.04 * self.half_stride_ema
        r_cadence = sym_active * (
            3.60 * torch.exp(-((stride_t_ema - 1.15) / 0.18).square())
            - 1.60 * ((1.05 - stride_t_ema).clamp_min(0.0) / 0.30)
        )
        return dict(
            r_hdf_s=r_hdf_s,
            r_elb_q=r_elb_q,
            r_sh_elv=r_sh_elv,
            r_hand_z=r_hand_z,
            r_hand_center=r_hand_center,
            r_arm_swing=r_arm_swing,
            r_arm_amp=r_arm_amp,
            r_sym=r_sym,
            r_stance_sym=r_stance_sym,
            r_heel_sym=r_heel_sym,
            r_flat_foot=r_flat_foot,
            r_swing_clear=r_swing_clear,
            r_cadence=r_cadence,
        )


def summarize_det_gait_metrics(
    tr_hist_l: list[torch.Tensor],
    tl_hist_l: list[torch.Tensor],
    hr_hist_l: list[torch.Tensor],
    hl_hist_l: list[torch.Tensor],
    hz_hist_l: list[torch.Tensor],
    elb_hist_l: list[torch.Tensor],
    surv_m: torch.Tensor,
    sh_r_hist_l: list[torch.Tensor] | None = None,
    sh_l_hist_l: list[torch.Tensor] | None = None,
    shp_r_hist_l: list[torch.Tensor] | None = None,
    shp_l_hist_l: list[torch.Tensor] | None = None,
    r_st_hist_l: list[torch.Tensor] | None = None,
    l_st_hist_l: list[torch.Tensor] | None = None,
    r_heel_hist_l: list[torch.Tensor] | None = None,
    l_heel_hist_l: list[torch.Tensor] | None = None,
    r_hc_diff_hist_l: list[torch.Tensor] | None = None,
    l_hc_diff_hist_l: list[torch.Tensor] | None = None,
    r_drag_hist_l: list[torch.Tensor] | None = None,
    l_drag_hist_l: list[torch.Tensor] | None = None,
    hr_toe_hist_l: list[torch.Tensor] | None = None,
    hl_toe_hist_l: list[torch.Tensor] | None = None,
) -> dict[str, float]:
    """Summarize post-recovery stride symmetry, hand swing amplitude, shoulder elevation/pitch, cadence, stance duty, heel contact, and drag/clearance."""
    if not tr_hist_l or not bool(surv_m.any()):
        return dict(
            det_toe_r=0.0, det_toe_l=0.0, det_sym_ratio=0.0, det_hand_z=-0.1,
            det_elb=0.0, det_arm_corr=0.0, det_hand_diff_amp=0.0, det_sh_r=0.0, det_sh_l=0.0, det_sh_pitch_amp=0.0,
            det_r_st=0.0, det_l_st=0.0, det_st_asym=0.0,
            det_r_heel=0.0, det_l_heel=0.0, det_heel_asym=0.0, det_r_hc_p10=0.0, det_l_hc_p10=0.0,
            det_drag_r=0.0, det_drag_l=0.0, det_lift_r_p95=0.0, det_lift_l_p95=0.0,
            det_stride_T=0.0, det_cadence_hz=0.0,
        )
    tr_h = torch.stack(tr_hist_l, dim=0)[:, surv_m]
    tl_h = torch.stack(tl_hist_l, dim=0)[:, surv_m]
    hr_h = torch.stack(hr_hist_l, dim=0)[:, surv_m]
    hl_h = torch.stack(hl_hist_l, dim=0)[:, surv_m]
    hz_h = torch.stack(hz_hist_l, dim=0)[:, surv_m]
    elb_h = torch.stack(elb_hist_l, dim=0)[:, surv_m]

    det_toe_r = round(float((tr_h.max(dim=0).values - tr_h.min(dim=0).values).mean().item()), 3)
    det_toe_l = round(float((tl_h.max(dim=0).values - tl_h.min(dim=0).values).mean().item()), 3)
    det_sym_ratio = round(min(det_toe_r, det_toe_l) / max(det_toe_r, det_toe_l, 1e-6), 3)
    det_hand_z = round(float(hz_h.mean().item()), 3)
    det_elb = round(float(elb_h.mean().item()), 3)
    hd_diff = hr_h - hl_h
    td_diff = tl_h - tr_h
    det_hand_diff_amp = round(float((torch.quantile(hd_diff, 0.95, dim=0) - torch.quantile(hd_diff, 0.05, dim=0)).mean().item()), 3)
    hd_c = hd_diff - hd_diff.mean(dim=0, keepdim=True)
    td_c = td_diff - td_diff.mean(dim=0, keepdim=True)
    denom = (hd_c.square().sum(dim=0).sqrt() * td_c.square().sum(dim=0).sqrt()).clamp_min(1e-6)
    det_arm_corr = round(float(((hd_c * td_c).sum(dim=0) / denom).mean().item()), 3)
    det_sh_r = round(float(torch.stack(sh_r_hist_l, dim=0)[:, surv_m].mean().item()), 3) if sh_r_hist_l else 0.0
    det_sh_l = round(float(torch.stack(sh_l_hist_l, dim=0)[:, surv_m].mean().item()), 3) if sh_l_hist_l else 0.0
    if shp_r_hist_l and shp_l_hist_l:
        shp_r_h = torch.stack(shp_r_hist_l, dim=0)[:, surv_m]
        shp_l_h = torch.stack(shp_l_hist_l, dim=0)[:, surv_m]
        pr = torch.quantile(shp_r_h, 0.95, dim=0) - torch.quantile(shp_r_h, 0.05, dim=0)
        pl = torch.quantile(shp_l_h, 0.95, dim=0) - torch.quantile(shp_l_h, 0.05, dim=0)
        det_sh_pitch_amp = round(float((0.5 * (pr + pl)).mean().item()), 1)
    else:
        det_sh_pitch_amp = 0.0
    if r_st_hist_l and l_st_hist_l:
        det_r_st = round(float(torch.stack(r_st_hist_l, dim=0)[:, surv_m].float().mean().item()), 3)
        det_l_st = round(float(torch.stack(l_st_hist_l, dim=0)[:, surv_m].float().mean().item()), 3)
        det_st_asym = round(abs(det_r_st - det_l_st), 3)
    else:
        det_r_st = det_l_st = det_st_asym = 0.0
    if r_heel_hist_l and l_heel_hist_l:
        det_r_heel = round(float(torch.stack(r_heel_hist_l, dim=0)[:, surv_m].float().mean().item()), 3)
        det_l_heel = round(float(torch.stack(l_heel_hist_l, dim=0)[:, surv_m].float().mean().item()), 3)
        det_heel_asym = round(abs(det_r_heel - det_l_heel), 3)
    else:
        det_r_heel = det_l_heel = det_heel_asym = 0.0
    if r_hc_diff_hist_l and l_hc_diff_hist_l:
        r_hc_d = torch.stack(r_hc_diff_hist_l, dim=0)[:, surv_m].float()
        l_hc_d = torch.stack(l_hc_diff_hist_l, dim=0)[:, surv_m].float()
        det_r_hc_p10 = round(float(torch.quantile(r_hc_d, 0.10, dim=0).mean().item()), 4)
        det_l_hc_p10 = round(float(torch.quantile(l_hc_d, 0.10, dim=0).mean().item()), 4)
    else:
        det_r_hc_p10 = det_l_hc_p10 = 0.0
    if r_drag_hist_l and l_drag_hist_l:
        det_drag_r = round(float(torch.stack(r_drag_hist_l, dim=0)[:, surv_m].float().mean().item()), 3)
        det_drag_l = round(float(torch.stack(l_drag_hist_l, dim=0)[:, surv_m].float().mean().item()), 3)
    else:
        det_drag_r = det_drag_l = 0.0
    if hr_toe_hist_l and hl_toe_hist_l:
        hr_t_h = torch.stack(hr_toe_hist_l, dim=0)[:, surv_m].float()
        hl_t_h = torch.stack(hl_toe_hist_l, dim=0)[:, surv_m].float()
        det_lift_r_p95 = round(float(torch.quantile(hr_t_h, 0.95, dim=0).mean().item()), 4)
        det_lift_l_p95 = round(float(torch.quantile(hl_t_h, 0.95, dim=0).mean().item()), 4)
    else:
        det_lift_r_p95 = det_lift_l_p95 = 0.0

    td_np = (tr_h - tl_h).detach().cpu().numpy()
    stride_samples = []
    for j in range(td_np.shape[1]):
        col = td_np[:, j]
        state = 0
        crossings = []
        for tk in range(len(col)):
            v = col[tk]
            if state == 0:
                if v > 0.05:
                    state = 1
                elif v < -0.05:
                    state = -1
            elif state == 1 and v < -0.05:
                state = -1
                crossings.append(tk)
            elif state == -1 and v > 0.05:
                state = 1
                crossings.append(tk)
        if len(crossings) >= 3:
            for k in range(len(crossings) - 2):
                dt_s = 0.02 * (crossings[k + 2] - crossings[k])
                if 0.30 <= dt_s <= 2.50:
                    stride_samples.append(dt_s)
        elif len(crossings) == 2:
            dt_s = 0.04 * (crossings[1] - crossings[0])
            if 0.30 <= dt_s <= 2.50:
                stride_samples.append(dt_s)
    det_stride_T = round(float(np.median(stride_samples)), 3) if stride_samples else 0.0
    det_cadence_hz = round(1.0 / det_stride_T, 3) if det_stride_T > 0.1 else 0.0
    return dict(
        det_toe_r=det_toe_r,
        det_toe_l=det_toe_l,
        det_sym_ratio=det_sym_ratio,
        det_hand_z=det_hand_z,
        det_elb=det_elb,
        det_arm_corr=det_arm_corr,
        det_hand_diff_amp=det_hand_diff_amp,
        det_sh_r=det_sh_r,
        det_sh_l=det_sh_l,
        det_sh_pitch_amp=det_sh_pitch_amp,
        det_r_st=det_r_st,
        det_l_st=det_l_st,
        det_st_asym=det_st_asym,
        det_r_heel=det_r_heel,
        det_l_heel=det_l_heel,
        det_heel_asym=det_heel_asym,
        det_r_hc_p10=det_r_hc_p10,
        det_l_hc_p10=det_l_hc_p10,
        det_drag_r=det_drag_r,
        det_drag_l=det_drag_l,
        det_lift_r_p95=det_lift_r_p95,
        det_lift_l_p95=det_lift_l_p95,
        det_stride_T=det_stride_T,
        det_cadence_hz=det_cadence_hz,
    )


def compute_natural_gait_score(det_m: dict, gait_targets: dict[str, float]) -> float:
    """Scalar natural-gait quality score rewarding survival with 0.86 Hz cadence, stance/heel symmetry, flat-foot contact, anti-drag clearance, cruising speed, arm swing, and shoulder abduction."""
    sh_tgt = max(float(gait_targets.get('sh_elv', 0.48)), 0.42)
    st_t = float(det_m.get('det_stride_T', 0.0))
    cad_bonus = 0.70 * math.exp(-((st_t - 1.15) / 0.18) ** 2) if st_t > 0.1 else 0.0
    heel_bonus = 0.0
    r_h, l_h = float(det_m.get('det_r_heel', 0.0)), float(det_m.get('det_l_heel', 0.0))
    if r_h > 0.0 or l_h > 0.0:
        heel_bonus = (
            1.20 * min(1.0, min(r_h, l_h) / 0.55)
            - 2.5 * float(det_m.get('det_heel_asym', 0.0))
            - 8.0 * max(0.0, float(det_m.get('det_l_hc_p10', 0.0)) - 0.005)
            - 8.0 * max(0.0, float(det_m.get('det_r_hc_p10', 0.0)) - 0.005)
        )
    lift_bonus = 0.0
    lr_p95, ll_p95 = float(det_m.get('det_lift_r_p95', 0.0)), float(det_m.get('det_lift_l_p95', 0.0))
    if lr_p95 > 0.0 or ll_p95 > 0.0:
        lift_bonus = 0.60 * min(1.0, min(lr_p95, ll_p95) / 0.10)
    vf_val = float(det_m.get('det_vf', 1.02))
    return float(
        det_m['det_calm_frac']
        + 0.40 * det_m['det_sym_ratio']
        + 0.35 * max(-0.5, det_m['det_arm_corr'])
        + 0.80 * min(1.0, det_m.get('det_hand_diff_amp', 0.0) / 0.65)
        + 0.25 * min(1.0, min(det_m['det_toe_r'], det_m['det_toe_l']) / 0.65)
        + cad_bonus
        + heel_bonus
        + lift_bonus
        - 3.5 * (float(det_m.get('det_drag_r', 0.0)) + float(det_m.get('det_drag_l', 0.0)))
        - 2.5 * float(det_m.get('det_st_asym', 0.0))
        - 2.2 * abs(vf_val - 1.02)
        - 3.0 * max(0.0, 0.85 - vf_val)
        - 1.5 * (abs(det_m.get('det_sh_r', 0.0) - sh_tgt) + abs(det_m.get('det_sh_l', 0.0) - sh_tgt))
        - 2.0 * abs(det_m['det_hdf'] - float(gait_targets['hdf']))
        - 3.0 * abs(det_m['det_hand_z'] - float(gait_targets['hand_z']))
    )


def _train_bridge_main(a):
    """Step A: Closed-Loop `skill-v3` Walk-BC + 4s check -> Step B: RSI Stand-Up-and-Walk PPO."""
    import mujoco
    from human_fly.batched_task import advantages
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.free_mocap import BODY, PREPARED
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.mocap_learning import rate_command
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_resident_reset import ResidentResetBank
    from human_fly.warp_training_backend import controls_from_actions
    from scripts.gpu_dapg import load_graph_student

    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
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

    obs_norm = RunningObsNorm(OBS_DIM).to(dev)
    actor = LatticeActor().to(dev)
    critic = LatticeValueNet().to(dev)
    ck_bridge_resume = None
    if a.resume_bridge is not None:
        ck_bridge_resume = torch.load(a.resume_bridge, map_location='cpu', weights_only=False)
        obs_norm.load_state_dict(ck_bridge_resume['obs_norm_state_dict'])
        actor.load_state_dict(ck_bridge_resume['actor_state_dict'])
        if 'critic_state_dict' in ck_bridge_resume:
            critic.load_state_dict(ck_bridge_resume['critic_state_dict'])
        actor.log_std_h.data.clamp_(math.log(0.10), math.log(0.18))
        actor.log_std_a.data.clamp_(math.log(0.06), math.log(0.12))
    elif a.r5_ckpt is not None:
        ck_r5_init = torch.load(a.r5_ckpt, map_location='cpu', weights_only=False)
        obs_norm.load_state_dict(ck_r5_init['obs_norm_state_dict'])
        actor.load_state_dict(ck_r5_init['actor_state_dict'])
        actor.log_std_h.data.clamp_(math.log(0.10), math.log(0.18))
        actor.log_std_a.data.clamp_(math.log(0.06), math.log(0.12))
    else:
        mocap_tmp = load_mocap_amp_and_bc_data(model, struct, body_id, key_ids, a.walk_clip_npz, a.walk_clip_npz, dev)
        obs_norm.update(mocap_tmp['walk_obs'])
        obs_norm.var.clamp_min_(1e-2)
    obs_norm.eval()

    # Build backend & RSI templates before Step A closed-loop Walk-BC collection
    wm, _ = put_pinned_model(model, mjw, wp)
    zr = np.load(a.rsi_npz, allow_pickle=False)
    n_tpl = len(zr['qpos'])
    n_walk_tpl = int(zr['n_walk']) if 'n_walk' in zr.files else min(64, n_tpl)
    template_arrays, first = None, None
    for row_i in range(n_tpl):
        d = mujoco.MjData(model)
        d.qpos[:] = zr['qpos'][row_i]
        d.qvel[:] = zr['qvel'][row_i]
        d.act[:] = zr['act'][row_i]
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
    base_student = load_graph_student(a.base_ckpt, arithmetic=('dense' if cuda else 'sparse')).to(dev).eval()
    for prm in base_student.parameters():
        prm.requires_grad_(False)

    walk_frac_ref = [1.0]
    bumps_enabled = [int(a.walk_warmup_iters) <= 0]

    def choose_tpl(indices):
        m = len(indices)
        is_w = torch.rand((m,), device=dev) < walk_frac_ref[0]
        w_pick = torch.randint(0, max(1, n_walk_tpl), (m,), device=dev)
        r_pick = torch.randint(min(n_walk_tpl, n_tpl - 1), n_tpl, (m,), device=dev)
        return torch.where(is_w, w_pick, r_pick)

    recent_imp_sched = torch.zeros((n, a.horizon + 75, 3), dtype=torch.float32, device=dev)
    body_oh_sched = torch.zeros((n, a.horizon + 75, 4), dtype=torch.float32, device=dev)

    def make_sched(i: int):
        force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
        bodies = ['thoracic1'] * len(force)
        if bumps_enabled[0] and rng.random() < 0.20 and a.horizon > 150:
            t_p = int(rng.integers(60, min(141, a.horizon - 20)))
            dur = int(rng.integers(6, 16))
            bname = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r')))
            strength = float(rng.uniform(20.0, 45.0))
            ang = float(rng.uniform(-math.pi, math.pi))
            force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
            bodies[t_p:t_p + dur] = [bname] * dur
        rimp, _, boh = _schedule_aux_v3(force, bodies)
        recent_imp_sched[i] = torch.from_numpy(rimp).to(dev)
        body_oh_sched[i] = torch.from_numpy(boh).to(dev)
        bids = np.asarray([body_id[b] for b in bodies], dtype=np.int64)
        return torch.from_numpy(force).to(dev, dtype=torch.float32), torch.from_numpy(bids).to(dev)

    f_zero = torch.zeros((n, a.horizon + 75, 3), device=dev, dtype=torch.float32)
    b_zero = torch.full((n, a.horizon + 75), body_id['thoracic1'], device=dev, dtype=torch.int64)
    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=key_ids, pelvis=helper.root, upper=helper.upper, floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=torch.as_tensor(cmd_vec, device=dev, dtype=torch.float32).unsqueeze(0).expand(n, -1).contiguous(),
        horizons=torch.full((n,), a.horizon, device=dev, dtype=torch.int64),
        choose_templates=choose_tpl,
        force=f_zero, force_body=b_zero,
        choose_schedules=lambda indices: (
            lambda items: (torch.stack([x[0] for x in items]), torch.stack([x[1] for x in items]))
        )([make_sched(i) for i in indices.tolist()]),
        use_cuda_graph=bool(cuda and a.cloud_unthrottled),
        pacer=GentleGpuPacer(torch, wp, enabled=(cuda and not a.cloud_unthrottled), pause_ms=a.pause_ms, substep_pause_ms=a.substep_pause_ms),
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
    vel_cmd_fix = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float32).unsqueeze(0).expand(n, -1)
    cue_ones = torch.ones((n,), device=dev, dtype=torch.float32)

    qpos_live = wp.to_torch(wd.qpos)
    qvel_live = wp.to_torch(wd.qvel)
    actlen_live = wp.to_torch(wd.actuator_length)
    actvel_live = wp.to_torch(wd.actuator_velocity)
    xpos_live = wp.to_torch(wd.xpos)
    floor_z = float(first.geom_xpos[model.geom('floor').id, 2])
    tr_id, cr_id, tl_id, cl_id = body_id['toes_r'], body_id['calcn_r'], body_id['toes_l'], body_id['calcn_l']
    g_idx = natural_gait_indices(struct, helper, body_id)
    sym_tracker = NaturalGaitSymTracker(n, dev)

    prev_toes_r = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_toes_l = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    a_filt = torch.zeros((n, ACT_DIM), device=dev, dtype=torch.float32)

    def _fc4():
        return torch.stack((
            xpos_live[:, tr_id, 2] - floor_z, xpos_live[:, cr_id, 2] - floor_z,
            xpos_live[:, tl_id, 2] - floor_z, xpos_live[:, cl_id, 2] - floor_z,
        ), dim=-1)

    def _raw2314(raw):
        t_c = backend.ticks.clamp_max(backend.force.shape[1] - 1)
        return torch.cat((raw, backend.force[backend.rows, t_c], recent_imp_sched[backend.rows, t_c], body_oh_sched[backend.rows, t_c]), dim=1)

    def _reset_local(idx):
        a_filt[idx] = qdes_to_actions(qpos_live[idx][:, indep_q_t].float(), q_def_t, pos_span_t, neg_span_t)
        prev_toes_r[idx] = xpos_live[idx, tr_id]
        prev_toes_l[idx] = xpos_live[idx, tl_id]
        kin_r = compute_heading_rel_kinematics(xpos_live, qpos_live, backend.observation, floor_z, g_idx)
        sym_tracker.reset(idx, kin_r)

    # Step A1: Closed-loop skill-v3 torque-inverted Walk-BC transition collection
    all_idx = torch.arange(n, device=dev, dtype=torch.int64)
    backend.needs_reset.fill_(True)
    raw_cur = backend.reset(all_idx)
    _reset_local(all_idx)
    stud_state = None

    w_obs_l, w_act_l, w_phic_l, w_phin_l = [], [], [], []
    calm_hdf_l, calm_elb_l, calm_hz_l, calm_hf_l, calm_sh_l = [], [], [], [], []
    collect_ticks = 120 if (a.resume_bridge is None and a.r5_ckpt is None) else 80
    with torch.no_grad():
        for ct in range(collect_ticks):
            raw2314 = _raw2314(raw_cur)
            fc4 = _fc4()
            obs163, _, _ = compute_hier_obs(
                raw2314, qpos_live, qvel_live, indep_q_t, indep_d_t,
                q_def_t, half_rng_t, fc4, a_filt, vel_cmd_fix, cue_ones,
            )
            kin_c = compute_heading_rel_kinematics(xpos_live, qpos_live, raw_cur, floor_z, g_idx)
            act_s, stud_state = base_student.step(raw_cur, stud_state)
            act_s = act_s.clamp(-1.0, 1.0)
            c_s = controls_from_actions(act_s)
            jm = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
            a_mat, tau_pas = mapper.build_torque_matrix(qpos_live, actlen_live, actvel_live, jm)
            tau_pd = torch.bmm(a_mat, c_s.unsqueeze(-1)).squeeze(-1) + tau_pas.clamp(-400.0, 400.0)
            q_des_star = qpos_live[:, indep_q_t].float() + (tau_pd + mapper.kd_default * qvel_live[:, indep_d_t].float()) / mapper.kp_default
            a_star = qdes_to_actions(q_des_star.clamp(jnt_lo_t, jnt_hi_t), q_def_t, pos_span_t, neg_span_t)
            a_filt.copy_((1.0 - a.alpha_smooth) * a_filt + a.alpha_smooth * a_star)

            obs_next, _, term, trunc = backend.step(act_s)
            nxt2314 = _raw2314(obs_next)
            nxt_obs163, _, _ = compute_hier_obs(
                nxt2314, qpos_live, qvel_live, indep_q_t, indep_d_t,
                q_def_t, half_rng_t, _fc4(), a_filt, vel_cmd_fix, cue_ones,
            )
            alive_c = (~term) & (~trunc) & (raw_cur[:, 0] > 0.78) & (raw_cur[:, 6] > 0.90)
            if ct >= 5 and bool(alive_c.any()):
                w_obs_l.append(obs163[alive_c].float())
                w_act_l.append(a_star[alive_c].float())
                w_phic_l.append(obs163[alive_c, :AMP_FEAT_DIM].float())
                w_phin_l.append(nxt_obs163[alive_c, :AMP_FEAT_DIM].float())
                calm_hdf_l.append(kin_c['hd_f'][alive_c].mean())
                calm_elb_l.append((0.5 * (kin_c['elb_r'] + kin_c['elb_l']))[alive_c].mean())
                calm_hz_l.append((0.5 * (kin_c['hr_z'] + kin_c['hl_z']))[alive_c].mean())
                calm_hf_l.append((0.5 * (kin_c['hr_fwd'] + kin_c['hl_fwd']))[alive_c].mean())
                calm_sh_l.append((0.5 * (kin_c['sh_elv_r'] + kin_c['sh_elv_l']))[alive_c].mean())

            done_idx = torch.nonzero(term | trunc, as_tuple=False).flatten()
            if len(done_idx):
                raw_cur = backend.reset(done_idx)
                if len(done_idx) != n:
                    raw_cur = backend.observation
                _reset_local(done_idx)
                if stud_state is not None:
                    stud_state[done_idx] = 0.0
            else:
                raw_cur = obs_next

    w_obs = torch.cat(w_obs_l, dim=0)
    w_act = torch.cat(w_act_l, dim=0)
    walk_phi_curr = torch.cat(w_phic_l, dim=0)
    walk_phi_next = torch.cat(w_phin_l, dim=0)
    if len(w_obs) > 60_000:
        keep = torch.randperm(len(w_obs), device=dev)[:60_000]
        w_obs = w_obs[keep]
        w_act = w_act[keep]
        walk_phi_curr = walk_phi_curr[keep]
        walk_phi_next = walk_phi_next[keep]
    del w_obs_l, w_act_l, w_phic_l, w_phin_l, stud_state
    n_w = len(w_obs)
    gait_targets = (
        dict(
            hdf=round(float(torch.stack(calm_hdf_l).mean().item()), 4),
            elb=round(float(torch.stack(calm_elb_l).mean().item()), 4),
            hand_z=round(float(torch.stack(calm_hz_l).mean().item()), 4),
            hand_fwd=round(float(torch.stack(calm_hf_l).mean().item()), 4),
            sh_elv=round(float(torch.stack(calm_sh_l).mean().item()), 4),
        )
        if calm_hdf_l
        else dict(DEFAULT_NATURAL_GAIT_TARGETS)
    )
    print(f'[Bridge Closed-Loop Collect] {n_w} transitions collected | [Bridge Calm Targets] {json.dumps(gait_targets)}', flush=True)

    walk_amp_disc = AMPDiscriminator(AMP_FEAT_DIM).to(dev)
    walk_amp_disc.fit_normalizer(walk_phi_curr)
    if ck_bridge_resume is not None and 'walk_amp_disc_state_dict' in ck_bridge_resume:
        walk_amp_disc.load_state_dict(ck_bridge_resume['walk_amp_disc_state_dict'])
    walk_amp_opt = torch.optim.AdamW(walk_amp_disc.parameters(), lr=1.5e-5, weight_decay=1e-4)
    walk_fake_ring = AMPReplayRing(200_000, AMP_FEAT_DIM, dev)

    if a.resume_bridge is None and a.r5_ckpt is None:
        obs_norm.update(w_obs)
        obs_norm.var.clamp_min_(1e-2)
        obs_norm.eval()

    with torch.no_grad():
        wn_all = obs_norm(w_obs)

    if a.resume_bridge is not None:
        print(f'[Bridge Resume] Initialized actor/critic/obs_norm from {a.resume_bridge.name} (skipped scratch Walk-BC)', flush=True)
    elif a.r5_ckpt is None:
        # Step A2: Walk-BC on closed-loop skill-v3 torque-inverted targets (only when training from scratch)
        bc_opt = torch.optim.AdamW(actor.parameters(), lr=1e-3, weight_decay=1e-4)
        bc_sched = torch.optim.lr_scheduler.CosineAnnealingLR(bc_opt, T_max=40, eta_min=1e-4)
        steps_ep = min(120, max(40, n_w // 512))
        for ep in range(1, 41):
            actor.train()
            for _ in range(steps_ep):
                wi = torch.randint(0, n_w, (512,), device=dev)
                pred = actor.mean_only(wn_all[wi])
                loss = 0.5 * F.mse_loss(pred, w_act[wi]) + 0.5 * F.smooth_l1_loss(pred, w_act[wi], beta=0.1)
                bc_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                bc_opt.step()
            bc_sched.step()
            if ep in (1, 20, 40):
                actor.eval()
                with torch.no_grad():
                    wm_loss = float(F.mse_loss(actor.mean_only(wn_all), w_act).item())
                print(f'[Bridge Walk-BC ep {ep:2d}/40] walk_mse={wm_loss:.5f}', flush=True)

        actor.log_std_h.data.fill_(math.log(0.16))
        actor.log_std_a.data.fill_(math.log(0.12))
    else:
        print(f'[Bridge Warm-Start] Initialized actor + frozen obs_norm from {a.r5_ckpt.name} (skipped scratch Walk-BC)', flush=True)

    torch.save(
        dict(
            algo='bridge_walk', phase='init', obs_dim=OBS_DIM, act_dim=ACT_DIM, alpha_smooth=float(a.alpha_smooth),
            actor_state_dict={k: v.detach().cpu() for k, v in actor.state_dict().items()},
            obs_norm_state_dict={k: v.detach().cpu() for k, v in obs_norm.state_dict().items()},
        ),
        a.out / 'bridge-init.pt',
        _use_new_zipfile_serialization=False,
    )

    def _run_det_eval(walk_frac_val: float, n_ticks: int = 200, eval_start_tick: int = 75, reset_train: bool = True):
        prev_wf = walk_frac_ref[0]
        walk_frac_ref[0] = float(walk_frac_val)
        backend.force.zero_()
        recent_imp_sched.zero_()
        body_oh_sched.zero_()
        backend.needs_reset.fill_(True)
        raw_ev = backend.reset(all_idx)
        _reset_local(all_idx)
        actor.eval()
        ever_fell_ev = torch.zeros((n,), device=dev, dtype=torch.bool)
        ev_up, ev_pz, ev_vf, ev_hdf, ev_ub, ev_ch, ev_calm = [], [], [], [], [], [], []
        tr_hist_l, tl_hist_l, hr_hist_l, hl_hist_l, hz_hist_l, elb_hist_l = [], [], [], [], [], []
        sh_r_hist_l, sh_l_hist_l, shp_r_hist_l, shp_l_hist_l = [], [], [], []
        r_st_hist_l, l_st_hist_l = [], []
        r_heel_hist_l, l_heel_hist_l, r_hc_diff_hist_l, l_hc_diff_hist_l = [], [], [], []
        r_drag_hist_l, l_drag_hist_l, hr_toe_hist_l, hl_toe_hist_l = [], [], [], []
        prev_tr_ev = xpos_live[:, tr_id, :2].clone()
        prev_tl_ev = xpos_live[:, tl_id, :2].clone()
        with torch.no_grad():
            for ck_t in range(n_ticks):
                obs163_ev, _, _ = compute_hier_obs(
                    _raw2314(raw_ev), qpos_live, qvel_live, indep_q_t, indep_d_t,
                    q_def_t, half_rng_t, _fc4(), a_filt, vel_cmd_fix, cue_ones,
                )
                a_cmd_ev = actor.mean_only(obs_norm(obs163_ev)).clamp(-1.0, 1.0)
                a_filt.copy_((1.0 - a.alpha_smooth) * a_filt + a.alpha_smooth * a_cmd_ev)
                q_des_ev = actions_to_qdes(a_filt, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                jm_ev = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                act_700_ev = mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm_ev, q_des_ev)
                obs_next_ev, _, term_ev, trunc_ev = backend.step(act_700_ev)
                ever_fell_ev |= term_ev
                ok_m_ev = (~ever_fell_ev) & (~term_ev)
                if ck_t >= eval_start_tick:
                    kin_ev = compute_heading_rel_kinematics(xpos_live, qpos_live, obs_next_ev, floor_z, g_idx)
                    vr_ev = torch.linalg.vector_norm((kin_ev['cur_tr'][:, :2] - prev_tr_ev) * 50.0, dim=1)
                    vl_ev = torch.linalg.vector_norm((kin_ev['cur_tl'][:, :2] - prev_tl_ev) * 50.0, dim=1)
                    tr_hist_l.append(kin_ev['tr_fwd'].clone())
                    tl_hist_l.append(kin_ev['tl_fwd'].clone())
                    hr_hist_l.append(kin_ev['hr_fwd'].clone())
                    hl_hist_l.append(kin_ev['hl_fwd'].clone())
                    hz_hist_l.append((0.5 * (kin_ev['hr_z'] + kin_ev['hl_z'])).clone())
                    elb_hist_l.append((0.5 * (kin_ev['elb_r'] + kin_ev['elb_l'])).clone())
                    sh_r_hist_l.append(kin_ev['sh_elv_r'].clone())
                    sh_l_hist_l.append(kin_ev['sh_elv_l'].clone())
                    shp_r_hist_l.append(kin_ev['sh_pitch_r'].clone())
                    shp_l_hist_l.append(kin_ev['sh_pitch_l'].clone())
                    r_st_hist_l.append(torch.minimum(kin_ev['hr_toe'], kin_ev['hc_r']) < 0.038)
                    l_st_hist_l.append(torch.minimum(kin_ev['hl_toe'], kin_ev['hc_l']) < 0.038)
                    r_heel_hist_l.append(kin_ev['hc_r'] < 0.048)
                    l_heel_hist_l.append(kin_ev['hc_l'] < 0.048)
                    r_hc_diff_hist_l.append((kin_ev['hc_r'] - kin_ev['hr_toe']).clone())
                    l_hc_diff_hist_l.append((kin_ev['hc_l'] - kin_ev['hl_toe']).clone())
                    r_drag_hist_l.append((kin_ev['hr_toe'] < 0.040) & (vr_ev > 0.45))
                    l_drag_hist_l.append((kin_ev['hl_toe'] < 0.040) & (vl_ev > 0.45))
                    hr_toe_hist_l.append(kin_ev['hr_toe'].clone())
                    hl_toe_hist_l.append(kin_ev['hl_toe'].clone())
                prev_tr_ev.copy_(xpos_live[:, tr_id, :2])
                prev_tl_ev.copy_(xpos_live[:, tl_id, :2])
                if ck_t >= eval_start_tick and bool(ok_m_ev.any()):
                    up_c = backend.mechanics['upright'][ok_m_ev]
                    pz_c = backend.mechanics['pelvis_height'][ok_m_ev]
                    vc_c = backend.mechanics['com_velocity'][ok_m_ev]
                    hn_c = torch.hypot(obs_next_ev[ok_m_ev, 1], obs_next_ev[ok_m_ev, 3]).clamp_min(1e-6)
                    ch_c, sh_c = obs_next_ev[ok_m_ev, 1] / hn_c, obs_next_ev[ok_m_ev, 3] / hn_c
                    vf_c = ch_c * vc_c[:, 0] + sh_c * vc_c[:, 1]
                    hdf_c = ch_c * obs_next_ev[ok_m_ev, 2274] + sh_c * obs_next_ev[ok_m_ev, 2275]
                    hdl_c = -sh_c * obs_next_ev[ok_m_ev, 2274] + ch_c * obs_next_ev[ok_m_ev, 2275]
                    ub_c = torch.linalg.vector_norm(base_student.normalize(obs_next_ev[ok_m_ev])[:, 122:171], dim=-1)
                    calm_c = (up_c > 0.96) & (hdf_c > -0.13) & (hdf_c < 0.04) & (hdl_c.abs() < 0.055) & (ub_c < 13.5) & (pz_c > 0.86)
                    ev_up.append(float(up_c.mean())); ev_pz.append(float(pz_c.mean()))
                    ev_vf.append(float(vf_c.mean())); ev_hdf.append(float(hdf_c.mean()))
                    ev_ub.append(float(ub_c.mean())); ev_ch.append(float(ch_c.mean()))
                    ev_calm.append(float(calm_c.float().mean()))
                done_idx_ev = torch.nonzero(term_ev | trunc_ev, as_tuple=False).flatten()
                if len(done_idx_ev):
                    raw_ev = backend.reset(done_idx_ev)
                    if len(done_idx_ev) != n:
                        raw_ev = backend.observation
                    _reset_local(done_idx_ev)
                    prev_tr_ev[done_idx_ev] = xpos_live[done_idx_ev, tr_id, :2]
                    prev_tl_ev[done_idx_ev] = xpos_live[done_idx_ev, tl_id, :2]
                else:
                    raw_ev = obs_next_ev
        n_surv_ev = int((~ever_fell_ev).sum().item())
        gait_m = summarize_det_gait_metrics(
            tr_hist_l, tl_hist_l, hr_hist_l, hl_hist_l, hz_hist_l, elb_hist_l, ~ever_fell_ev,
            sh_r_hist_l, sh_l_hist_l, shp_r_hist_l, shp_l_hist_l, r_st_hist_l, l_st_hist_l,
            r_heel_hist_l, l_heel_hist_l, r_hc_diff_hist_l, l_hc_diff_hist_l,
            r_drag_hist_l, l_drag_hist_l, hr_toe_hist_l, hl_toe_hist_l,
        )
        raw_reset = None
        if reset_train:
            walk_frac_ref[0] = prev_wf
            f_l, b_l = zip(*[make_sched(i) for i in range(n)])
            backend.force.copy_(torch.stack(f_l))
            backend.force_body.copy_(torch.stack(b_l))
            backend.needs_reset.fill_(True)
            raw_reset = backend.reset(all_idx)
            _reset_local(all_idx)
        return dict(
            det_surv=round(n_surv_ev / float(n), 4),
            n_surv=n_surv_ev,
            det_up=round(float(np.mean(ev_up)), 3) if ev_up else 0.0,
            det_pz=round(float(np.mean(ev_pz)), 3) if ev_pz else 0.0,
            det_vf=round(float(np.mean(ev_vf)), 2) if ev_vf else 0.0,
            det_hdf=round(float(np.mean(ev_hdf)), 3) if ev_hdf else 0.0,
            det_ub=round(float(np.mean(ev_ub)), 1) if ev_ub else 0.0,
            det_ch=round(float(np.mean(ev_ch)), 3) if ev_ch else 0.0,
            det_calm_frac=round(float(np.mean(ev_calm)), 3) if ev_calm else 0.0,
            **gait_m,
            raw_cur=raw_reset,
        )

    # Step A3: Mandatory 4-second closed-loop Walk-BC sanity check before PPO
    chk_res = _run_det_eval(walk_frac_val=1.0, n_ticks=200, eval_start_tick=50, reset_train=False)
    n_surv_chk = chk_res['n_surv']
    pct_chk = 100.0 * chk_res['det_surv']
    print(
        f"[Bridge Init Closed-Loop 4s Check] surv={n_surv_chk}/{n} ({pct_chk:.1f}%) "
        f"up={chk_res['det_up']:.3f} pz={chk_res['det_pz']:.3f} "
        f"vf={chk_res['det_vf']:.2f} hdf={chk_res['det_hdf']:+.3f} "
        f"ub={chk_res['det_ub']:.1f}",
        flush=True,
    )
    if chk_res['det_surv'] < 0.70 and int(a.walk_warmup_iters) <= 0:
        raise RuntimeError(f'Bridge Init Closed-Loop 4s Check failed: surv={n_surv_chk}/{n} ({pct_chk:.1f}% < 70%)')

    # Step B: RSI Stand-Up-and-Walk PPO from harvested post-recovery states (with optional pure-walk warmup)
    walk_frac_ref[0] = 1.0 if int(a.walk_warmup_iters) > 0 else float(a.walk_frac)
    bumps_enabled[0] = (int(a.walk_warmup_iters) <= 0)
    f_list, b_list = zip(*[make_sched(i) for i in range(n)])
    backend.force.copy_(torch.stack(f_list))
    backend.force_body.copy_(torch.stack(b_list))
    backend.needs_reset.fill_(True)
    raw_cur = backend.reset(all_idx)
    _reset_local(all_idx)

    a_opt = torch.optim.Adam(actor.parameters(), lr=a.lr)
    c_opt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    roll_steps = a.steps
    nobs_buf = torch.empty((roll_steps, n, OBS_DIM), device=dev, dtype=torch.float32)
    act_buf = torch.empty((roll_steps, n, ACT_DIM), device=dev, dtype=torch.float32)
    lp_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
    val_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
    nval_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
    rew_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
    term_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.bool)
    trunc_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.bool)
    dec_buf = torch.ones((roll_steps, n), device=dev, dtype=torch.bool)

    log = (a.out / 'metrics.jsonl').open('a')
    win_surv = [0, 0]
    best_det_key = (-999.0, -999.0, -999.0) if a.natural_gait else (-1.0, -999.0, -999.0)
    saved_best = False
    lr_mult, reverted = 1.0, 0
    it = total_steps = saved_last = 0

    def save_ckpt(tag: str, it_num: int):
        nonlocal saved_last
        saved_last = it_num
        payload = dict(
            algo='bridge_walk', phase='ppo', obs_dim=OBS_DIM, act_dim=ACT_DIM,
            alpha_smooth=float(a.alpha_smooth), mapper_iters=int(a.mapper_iters),
            iteration=int(it_num), steps=int(total_steps),
            natural_gait=bool(a.natural_gait),
            natural_gait_targets=dict(gait_targets),
            actor_state_dict={k: v.detach().cpu() for k, v in actor.state_dict().items()},
            critic_state_dict={k: v.detach().cpu() for k, v in critic.state_dict().items()},
            obs_norm_state_dict={k: v.detach().cpu() for k, v in obs_norm.state_dict().items()},
            walk_amp_disc_state_dict={k: v.detach().cpu() for k, v in walk_amp_disc.state_dict().items()},
            config={k: str(v) for k, v in vars(a).items()},
        )
        torch.save(payload, a.out / f'bridge-{tag}.pt', _use_new_zipfile_serialization=False)

    try:
        while time.monotonic() - started < a.seconds and it < a.iterations and not (a.out / 'STOP').exists():
            t0 = time.monotonic()
            pc_up_v, pc_hdf_v, pc_ub_v, pc_pz_v, pc_vf_v, pc_ch_v, pc_calm_v, wamp_v = [], [], [], [], [], [], [], []
            actor.eval(); critic.eval(); walk_amp_disc.eval()

            for t in range(roll_steps):
                raw2314 = _raw2314(raw_cur)
                jm = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                fc4 = _fc4()
                with torch.no_grad():
                    obs163, _, _ = compute_hier_obs(
                        raw2314, qpos_live, qvel_live, indep_q_t, indep_d_t,
                        q_def_t, half_rng_t, fc4, a_filt, vel_cmd_fix, cue_ones,
                    )
                    nobs = obs_norm(obs163)
                    dist = actor.dist(nobs)
                    a_cmd = dist.sample().clamp(-1.0, 1.0)
                    lp = dist.log_prob(a_cmd)
                    v = critic(nobs)
                    af_nxt = (1.0 - a.alpha_smooth) * a_filt + a.alpha_smooth * a_cmd
                    q_des = actions_to_qdes(af_nxt, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                    act_700 = mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm, q_des)
                a_prev_step = a_filt.clone()
                a_filt.copy_(af_nxt)

                obs_next, _, term, trunc = backend.step(act_700)
                ctrl_700 = backend.controls
                up_r = backend.mechanics['upright']
                pz = backend.mechanics['pelvis_height']
                v_com = backend.mechanics['com_velocity']
                nxt2314 = _raw2314(obs_next)
                fc4_n = _fc4()
                with torch.no_grad():
                    nxt_obs163, _, _ = compute_hier_obs(
                        nxt2314, qpos_live, qvel_live, indep_q_t, indep_d_t,
                        q_def_t, half_rng_t, fc4_n, a_filt, vel_cmd_fix, cue_ones,
                    )
                    nv = critic(obs_norm(nxt_obs163))
                phi_c, phi_n = obs163[:, :AMP_FEAT_DIM], nxt_obs163[:, :AMP_FEAT_DIM]
                alive_m = (~term) & (~trunc)
                if bool(alive_m.any()):
                    walk_fake_ring.add_batch(phi_c[alive_m], phi_n[alive_m])
                r_walk_amp = walk_amp_disc.style_reward(phi_c, phi_n)

                kin_p = compute_heading_rel_kinematics(xpos_live, qpos_live, obs_next, floor_z, g_idx)
                c_h, s_h = kin_p['c_h'], kin_p['s_h']
                v_wx, v_wy = v_com[:, 0], v_com[:, 1]
                v_fwd = c_h * v_wx + s_h * v_wy
                v_lat = -s_h * v_wx + c_h * v_wy
                yaw_ang2 = kin_p['yaw_ang2']
                with torch.no_grad():
                    ub_vel = torch.linalg.vector_norm(base_student.normalize(obs_next)[:, 122:171], dim=-1)
                hd_f, hd_l = kin_p['hd_f'], kin_p['hd_l']

                cur_tr, cur_tl = kin_p['cur_tr'], kin_p['cur_tl']
                hr_toe, hl_toe = kin_p['hr_toe'], kin_p['hl_toe']
                r_low = ((hr_toe < 0.040) | (kin_p['hc_r'] < 0.040)) & (kin_p['tr_fwd'] > -0.12)
                l_low = ((hl_toe < 0.040) | (kin_p['hc_l'] < 0.040)) & (kin_p['tl_fwd'] > -0.12)
                vr_spd = torch.linalg.vector_norm((cur_tr[:, :2] - prev_toes_r[:, :2]) * 50.0, dim=1)
                vl_spd = torch.linalg.vector_norm((cur_tl[:, :2] - prev_toes_l[:, :2]) * 50.0, dim=1)
                drag_pen = -3.20 * (
                    r_low.float() * (vr_spd - 0.25).clamp(0.0, 2.5)
                    + l_low.float() * (vl_spd - 0.25).clamp(0.0, 2.5)
                )
                high_kick_pen = -0.50 * ((hl_toe - 0.30).clamp_min(0.0) + (hr_toe - 0.30).clamp_min(0.0))
                smooth_eff = -0.03 * (a_filt - a_prev_step).square().mean(dim=1) - 0.04 * ctrl_700.square().mean(dim=1)

                r_alive = 1.0 + 0.8 * up_r.clamp(0.0, 1.0).square() + 0.5 * torch.exp(-((pz - 0.92) / 0.10).square())
                r_up_s = 0.50 * ((up_r - 0.88) / 0.10).clamp(0.0, 1.0) + 0.80 * torch.exp(-((1.0 - up_r).clamp_min(0.0) / 0.030).square())
                r_hdl_s = 0.35 * (1.0 - hd_l.abs() / 0.14).clamp(0.0, 1.0) + 0.35 * torch.exp(-(hd_l / 0.030).square())
                r_pz_s = 0.35 * ((pz - 0.80) / 0.12).clamp(0.0, 1.0) + 0.45 * torch.exp(-((pz - 0.92) / 0.045).square())
                r_vf_s = (
                    2.40 * torch.exp(-((v_fwd - 1.02) / 0.22).square()) * torch.exp(-(v_lat / 0.22).square())
                    + 2.60 * torch.exp(-((v_wx - 1.02) / 0.24).square()) * torch.exp(-(v_wy / 0.25).square())
                    - 3.50 * (backend.ticks >= 60).float() * ((0.88 - v_fwd).clamp_min(0.0) / 0.40)
                )
                r_yaw_s = 0.80 * (0.5 * (1.0 + c_h)) + 1.00 * torch.exp(-yaw_ang2 / 0.16)
                r_lift_s = 0.30 * (1.0 - (torch.maximum(hr_toe, hl_toe) - 0.14).clamp_min(0.0) / 0.16).clamp(0.0, 1.0)
                if a.natural_gait:
                    nat = sym_tracker.update_and_reward(kin_p, backend.ticks, gait_targets)
                    r_ub_s = 0.40 * (1.0 - (ub_vel - 16.0).clamp_min(0.0) / 20.0).clamp(0.0, 1.0)
                    rew = (
                        r_alive + 3.8 * r_walk_amp
                        + r_up_s + nat['r_hdf_s'] + r_hdl_s + r_pz_s + r_ub_s + r_vf_s + r_yaw_s + r_lift_s
                        + nat['r_elb_q'] + nat['r_sh_elv'] + nat['r_hand_z'] + nat['r_hand_center']
                        + nat['r_arm_swing'] + nat['r_arm_amp'] + nat['r_sym']
                        + nat['r_stance_sym'] + nat['r_heel_sym'] + nat['r_flat_foot'] + nat['r_swing_clear'] + nat['r_cadence']
                        + drag_pen + high_kick_pen + smooth_eff
                    )
                else:
                    r_hdf_s = 0.80 * (1.0 - (hd_f + 0.045).abs() / 0.22).clamp(0.0, 1.0) + 1.00 * torch.exp(-((hd_f + 0.045) / 0.045).square())
                    r_ub_s = (
                        1.40 * (1.0 - (ub_vel - 8.0).clamp_min(0.0) / 22.0).clamp(0.0, 1.0)
                        + 1.40 * torch.exp(-((ub_vel - 8.0).clamp_min(0.0) / 10.0).square())
                        + 0.80 * torch.exp(-((ub_vel - 8.0).clamp_min(0.0) / 4.0).square())
                    )
                    rew = (
                        r_alive + 2.5 * r_walk_amp
                        + r_up_s + r_hdf_s + r_hdl_s + r_pz_s + r_ub_s + r_vf_s + r_yaw_s + r_lift_s
                        + drag_pen + high_kick_pen + smooth_eff
                    )
                rew = torch.where(term, torch.full_like(rew, -30.0), rew)

                settled_m = (backend.ticks >= 75) & (~term)
                if bool(settled_m.any()):
                    calm_p = (up_r > 0.96) & (hd_f > -0.13) & (hd_f < 0.04) & (hd_l.abs() < 0.055) & (ub_vel < 13.5) & (pz > 0.86)
                    pc_up_v.append(float(up_r[settled_m].mean()))
                    pc_hdf_v.append(float(hd_f[settled_m].mean()))
                    pc_ub_v.append(float(ub_vel[settled_m].mean()))
                    pc_pz_v.append(float(pz[settled_m].mean()))
                    pc_vf_v.append(float(v_fwd[settled_m].mean()))
                    pc_ch_v.append(float(c_h[settled_m].mean()))
                    pc_calm_v.append(float(calm_p[settled_m].float().mean()))
                    wamp_v.append(float(r_walk_amp[settled_m].mean()))

                prev_toes_r.copy_(cur_tr)
                prev_toes_l.copy_(cur_tl)
                nobs_buf[t].copy_(nobs); act_buf[t].copy_(a_cmd); lp_buf[t].copy_(lp)
                val_buf[t].copy_(v); nval_buf[t].copy_(nv); rew_buf[t].copy_(rew)
                term_buf[t].copy_(term); trunc_buf[t].copy_(trunc)

                total_steps += n
                done_idx = torch.nonzero(term | trunc, as_tuple=False).flatten()
                if len(done_idx):
                    win_surv[0] += len(done_idx)
                    win_surv[1] += int((~term[done_idx]).sum().item())
                    raw_cur = backend.reset(done_idx)
                    if len(done_idx) != n:
                        raw_cur = backend.observation
                    _reset_local(done_idx)
                else:
                    raw_cur = obs_next

            collect_s = max(1e-3, time.monotonic() - t0)
            if it >= a.critic_warmup and it % 3 == 0:
                update_amp_discriminator(walk_amp_disc, walk_amp_opt, walk_phi_curr, walk_phi_next, walk_fake_ring, steps=1, batch_size=512, r1_coef=30.0)

            adv, ret = advantages(rew_buf, val_buf, nval_buf, term_buf, trunc_buf, gamma=0.99, lam=0.95)
            nobs_f, act_f, lp_f = nobs_buf.reshape(-1, OBS_DIM), act_buf.reshape(-1, ACT_DIM), lp_buf.reshape(-1)
            adv_f, ret_f, dec_f = adv.reshape(-1), ret.reshape(-1), dec_buf.reshape(-1)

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

            act_stats = dict(kl=0.0, reverted=0, lr_mult=lr_mult)
            if it >= a.critic_warmup:
                act_stats = ppo_lattice_update(
                    actor, a_opt, nobs_f, act_f, lp_f, adv_f, dec_f,
                    epochs=a.epochs, minibatch=a.minibatch, clip=0.20, target_kl=0.08,
                    lr_mult=lr_mult, base_lr=a.lr, ent_coef=0.0002,
                )
                lr_mult = act_stats['lr_mult']; reverted += act_stats['reverted']
                if float(a.walk_bc_coef) > 0.0 and int(a.walk_bc_steps) > 0:
                    for _ in range(int(a.walk_bc_steps)):
                        wi = torch.randint(0, n_w, (256,), device=dev)
                        bc_l = float(a.walk_bc_coef) * F.smooth_l1_loss(actor.mean_only(wn_all[wi]), w_act[wi], beta=0.1)
                        a_opt.zero_grad(set_to_none=True); bc_l.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), 0.5); a_opt.step()
                actor.log_std_h.data.clamp_(math.log(0.06), math.log(0.18))
                actor.log_std_a.data.clamp_(math.log(0.04), math.log(0.12))

            if heartbeat is not None:
                heartbeat.beat()
            it += 1
            if int(a.walk_warmup_iters) > 0 and it == int(a.walk_warmup_iters):
                wk_chk = _run_det_eval(walk_frac_val=1.0, n_ticks=200, eval_start_tick=50, reset_train=False)
                print(
                    f"[Bridge Walk Warmup Check it={it}] surv={wk_chk['n_surv']}/{n} ({100.0*wk_chk['det_surv']:.1f}%) "
                    f"stride_T={wk_chk.get('det_stride_T', 0.0):.3f}s st=({wk_chk.get('det_r_st', 0.0):.3f}/{wk_chk.get('det_l_st', 0.0):.3f}) "
                    f"asym={wk_chk.get('det_st_asym', 0.0):.3f} vf={wk_chk['det_vf']:.2f} "
                    f"hand_amp={wk_chk.get('det_hand_diff_amp', 0.0):.3f}m",
                    flush=True,
                )
                bumps_enabled[0] = True
            if it < int(a.walk_warmup_iters):
                walk_frac_ref[0] = 1.0
            elif int(a.rsi_anneal_iters) > 0 and it < int(a.walk_warmup_iters) + int(a.rsi_anneal_iters):
                alpha_an = float(it - int(a.walk_warmup_iters)) / float(a.rsi_anneal_iters)
                walk_frac_ref[0] = 1.0 + alpha_an * (float(a.walk_frac) - 1.0)
            else:
                walk_frac_ref[0] = float(a.walk_frac)
            if int(a.walk_warmup_iters) > 0 and it == int(a.walk_warmup_iters):
                f_l, b_l = zip(*[make_sched(i) for i in range(n)])
                backend.force.copy_(torch.stack(f_l))
                backend.force_body.copy_(torch.stack(b_l))
                backend.needs_reset.fill_(True)
                raw_cur = backend.reset(all_idx)
                _reset_local(all_idx)
            surv_rt = round(win_surv[1] / win_surv[0], 4) if win_surv[0] > 0 else None
            if win_surv[0] >= 120:
                win_surv[0] //= 2; win_surv[1] //= 2
            pc_cf = round(float(np.mean(pc_calm_v)), 3) if pc_calm_v else None
            is_last_iter = (time.monotonic() - started >= a.seconds) or (it >= a.iterations) or (a.out / 'STOP').exists()
            det_metrics = {}
            if it % 10 == 0 or is_last_iter:
                det_res = _run_det_eval(walk_frac_val=0.0, n_ticks=200, eval_start_tick=75, reset_train=True)
                raw_cur = det_res.pop('raw_cur')
                det_res.pop('n_surv', None)
                det_res['det_gait_score'] = round(compute_natural_gait_score(det_res, gait_targets), 4)
                det_metrics = det_res
            row = dict(
                algo='bridge_walk', iteration=it, steps=total_steps,
                walk_frac=round(walk_frac_ref[0], 3),
                decisions_per_s=round((roll_steps * n) / collect_s, 1),
                rew_mean=round(float(rew_buf.mean()), 3),
                surv_rate=surv_rt,
                pc_up=round(float(np.mean(pc_up_v)), 3) if pc_up_v else None,
                pc_hdf=round(float(np.mean(pc_hdf_v)), 3) if pc_hdf_v else None,
                pc_ub=round(float(np.mean(pc_ub_v)), 1) if pc_ub_v else None,
                pc_pz=round(float(np.mean(pc_pz_v)), 3) if pc_pz_v else None,
                pc_vf=round(float(np.mean(pc_vf_v)), 2) if pc_vf_v else None,
                pc_ch=round(float(np.mean(pc_ch_v)), 3) if pc_ch_v else None,
                pc_calm_frac=pc_cf,
                **det_metrics,
                walk_amp_rew=round(float(np.mean(wamp_v)), 3) if wamp_v else None,
                vl=round(vl_sum / max(1, c_cnt), 5),
                kl=round(act_stats['kl'], 5), reverted=reverted, lr_mult=round(lr_mult, 4),
                wall=round(time.monotonic() - started, 1),
            )
            log.write(json.dumps(row) + '\n'); log.flush()
            print(json.dumps(row), flush=True)

            if det_metrics and it >= int(a.walk_warmup_iters):
                if a.natural_gait:
                    det_key = (
                        det_metrics['det_gait_score'],
                        det_metrics['det_calm_frac'],
                        -abs(det_metrics['det_hdf'] - gait_targets['hdf']),
                    )
                else:
                    det_key = (det_metrics['det_calm_frac'], -abs(det_metrics['det_hdf']), -det_metrics['det_ub'])
                if det_metrics['det_surv'] >= 0.82 and det_key > best_det_key:
                    best_det_key = det_key
                    save_ckpt('best', it)
                    saved_best = True
                elif not saved_best and it >= 20:
                    save_ckpt('best', it)
                    saved_best = True
            if it % max(1, a.save_every) == 0:
                save_ckpt(f'{it:05d}', it)

        save_ckpt('final', it)
    finally:
        if saved_last != it:
            save_ckpt('final', it)
        if heartbeat is not None:
            heartbeat.close()


def _run_batched_composite_eval(
    base_ckpt: Path,
    r5_ckpt: Path,
    bridge_ckpt: Path,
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
    allow_skill_v3_handback: bool = False,
) -> list[dict]:
    from human_fly.common_evaluation import DT, HORIZON, failure_outcome, should_continue
    from scripts.gpu_dapg import load_graph_student

    base_student = load_graph_student(base_ckpt, arithmetic=('dense' if dev.type == 'cuda' else 'sparse')).to(dev).eval()
    ck_r5 = torch.load(r5_ckpt, map_location='cpu', weights_only=False)
    r5_obs_norm = RunningObsNorm(OBS_DIM).to(dev).eval(); r5_obs_norm.load_state_dict(ck_r5['obs_norm_state_dict'])
    r5_actor = LatticeActor().to(dev).eval(); r5_actor.load_state_dict(ck_r5['actor_state_dict'])

    ck_br = torch.load(bridge_ckpt, map_location='cpu', weights_only=False)
    br_obs_norm = RunningObsNorm(OBS_DIM).to(dev).eval(); br_obs_norm.load_state_dict(ck_br['obs_norm_state_dict'])
    br_actor = LatticeActor().to(dev).eval(); br_actor.load_state_dict(ck_br['actor_state_dict'])

    n = len(cases_list)
    ctrl = CompositeRecoveryController(
        n, base_student, r5_actor, r5_obs_norm, br_actor, br_obs_norm, mapper, struct,
        alpha_smooth=float(ck_r5.get('alpha_smooth', 0.65)),
        allow_skill_v3_handback=allow_skill_v3_handback,
        device=dev,
    )
    sims = [StandaloneCaseSim(model, key_ids, states, command, body_id, c) for c in cases_list]
    floor_z = float(model.geom_pos[model.geom('floor').id, 2])
    tr_id, cr_id, tl_id, cl_id = body_id['toes_r'], body_id['calcn_r'], body_id['toes_l'], body_id['calcn_l']
    knee_r_q = int(struct.indep_qpos_idx[struct.indep_names.index('knee_angle_r')])
    knee_l_q = int(struct.indep_qpos_idx[struct.indep_names.index('knee_angle_l')])

    init_x = [float(s.view.qpos[0]) for s in sims]
    knee_min = [min(float(s.view.qpos[knee_r_q]), float(s.view.qpos[knee_l_q])) for s in sims]
    knee_max = [max(float(s.view.qpos[knee_r_q]), float(s.view.qpos[knee_l_q])) for s in sims]
    foot_lift_max = [0.0] * n
    mode_hist = [[] for _ in range(n)]
    post_hist = [[] for _ in range(n)]
    active = list(range(n))

    def _sample(s: StandaloneCaseSim):
        raw = s.priv_obs_2314()
        q = s.view.qpos.astype(np.float32); v = s.view.qvel.astype(np.float32)
        al = s.view.actuator_length.astype(np.float32); av = s.view.actuator_velocity.astype(np.float32)
        jm = extract_cpu_moment(model, s.view); xp = s.view.xpos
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
            modes_np = res['mode'].cpu().numpy()
            hn_b = torch.hypot(raw_t[:, 1], raw_t[:, 3]).clamp_min(1e-6)
            ch_b, sh_b = raw_t[:, 1] / hn_b, raw_t[:, 3] / hn_b
            hdf_b = (ch_b * raw_t[:, 2274] + sh_b * raw_t[:, 2275]).cpu().numpy()
            hdl_b = (-sh_b * raw_t[:, 2274] + ch_b * raw_t[:, 2275]).cpu().numpy()
            pz_b = raw_t[:, 0].cpu().numpy()
            up_b = raw_t[:, 6].cpu().numpy()
            ub_b = torch.linalg.vector_norm(base_student.normalize(raw_t[:, :2304])[:, 122:171], dim=-1).cpu().numpy()
            for idx_w, m_v, up_v, hdf_v, ub_v, pz_v, hdl_v in zip(active, modes_np, up_b, hdf_b, ub_b, pz_b, hdl_b):
                s = sims[idx_w]
                if s.first_fall_tick is None:
                    mode_hist[idx_w].append(int(m_v))
                    post_hist[idx_w].append((float(up_v), float(hdf_v), float(ub_v), float(pz_v), float(hdl_v)))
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
        mh = mode_hist[i_w]
        first_rec = next((k for k, mv in enumerate(mh) if mv > 0), None)
        hb_tick = None
        if first_rec is not None and not out['event']:
            for k in range(first_rec + 1, len(mh)):
                if mh[k] == 0:
                    tail = mh[k:min(len(mh), k + 100)]
                    if all(x == 0 for x in tail) and (k + 100 <= len(mh) or len(mh) - k >= 25):
                        hb_tick = k; break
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
            id=s.case['id'], condition=s.case['condition'], survived=(not out['event']),
            settled_to_walk=settled_to_walk, time_to_handback_s=hb_s,
            bridge_frac=round(sum(1 for mv in mh if mv == 2) / max(1, len(mh)), 3),
            rec_frac=round(sum(1 for mv in mh if mv > 0) / max(1, len(mh)), 3),
            post_up=post_up, post_hdf=post_hdf, post_ub=post_ub, post_pz=post_pz, post_upright_frac=post_upright_frac,
            reason=out['reason'], t_end=round(t_surv, 2),
            disp_x=round(float(s.view.qpos[0] - init_x[i_w]), 2),
            knee_rom=round(knee_max[i_w] - knee_min[i_w], 3),
            foot_lift=round(foot_lift_max[i_w], 3),
            min_foot_rel_x=round(s.min_foot_rel_x, 3), max_hand_span=round(s.max_hand_span, 3),
            max_crossover=round(s.max_crossover, 3), max_yaw_deg=round(s.max_yaw_deg, 1),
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
    all_cases = json.loads(Path(a.cases_json).read_text())['cases']
    cases = [c for c in all_cases if c['id'] in sel_ids and c['condition'] in set(conds)]
    calm_cases = [c for c in all_cases if c['id'] in sel_ids and c['condition'] == 'calm']

    model = mujoco.MjModel.from_binary_path(str(BODY))
    struct = extract_skeleton_structure(model)
    mapper = MuscleMapper(struct, reg=1e-3, n_iters=a.mapper_iters, compensate_passive=True).to(dev)
    with np.load(a.init_states_npz) as z:
        key_ids = z['key_body_ids'].tolist()
        states = {k: z[k].copy() for k in z.files if k != 'key_body_ids'}
    command = rate_command('walk_forward', (1.0, 0.0), 1.0)
    body_id = {model.body(i).name: i for i in range(model.nbody)}

    results, best_ckpt, best_score = {}, None, (-1, -1.0, -1)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for br_path in a.bridge_ckpt:
            if not Path(br_path).exists():
                continue
            ck_br = torch.load(br_path, map_location='cpu', weights_only=False)
            t0 = time.monotonic()
            rows = _run_batched_composite_eval(
                a.base_ckpt, a.r5_ckpt, br_path, model, struct, mapper, key_ids, states, command, body_id, cases, pool, dev,
                allow_skill_v3_handback=a.allow_skill_v3_handback,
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
                    survived=int(sum(r['survived'] for r in sub)), settled=int(sum(r['settled_to_walk'] for r in sub)), total=len(sub),
                    med_hb_s=round(float(np.median(hbs)), 2) if hbs else None,
                    bridge_frac=round(float(np.mean([r['bridge_frac'] for r in sub])), 3),
                    post_up=round(float(np.mean(pups)), 3) if pups else None, post_hdf=round(float(np.mean(phdfs)), 3) if phdfs else None,
                    post_ub=round(float(np.mean(pubs)), 1) if pubs else None, post_pz=round(float(np.mean(ppzs)), 3) if ppzs else None,
                    post_upright_frac=round(float(np.mean(pufrs)), 3) if pufrs else None,
                    mean_t=round(float(np.mean([r['t_end'] for r in sub])), 2),
                    disp_x=round(float(np.mean([r['disp_x'] for r in sub])), 2),
                    knee_rom=round(float(np.mean([r['knee_rom'] for r in sub])), 3),
                    foot_lift=round(float(np.mean([r['foot_lift'] for r in sub])), 3),
                )
            tot_surv = int(sum(r['survived'] for r in rows))
            tot_set_trig = int(sum(1 for r in rows if r['settled_to_walk'] and r['time_to_handback_s'] is not None))
            mx_surv = summary.get('mixed', {}).get('survived', 0)
            upr_vals = [r['post_upright_frac'] for r in rows if r.get('post_upright_frac') is not None]
            mean_upr = round(float(np.mean(upr_vals)), 3) if upr_vals else 0.0
            if (tot_surv, mean_upr, mx_surv) > best_score:
                best_score = (tot_surv, mean_upr, mx_surv); best_ckpt = br_path
            name = br_path.name
            results[name] = dict(
                ckpt=str(br_path), iteration=ck_br.get('iteration'), eval_s=round(dt_s, 1),
                total_survived=tot_surv, total_settled_trig=tot_set_trig, mean_post_upright_frac=mean_upr, total_cases=len(rows),
                summary=summary, rows=rows,
            )
            print(f"\n=== {name} (it={ck_br.get('iteration')} hb={int(a.allow_skill_v3_handback)} | {dt_s:.1f}s) | TOTAL {tot_surv}/{len(rows)} | settled_trig={tot_set_trig} | upr={mean_upr:.3f} ===", flush=True)
            for c_nm, sc in summary.items():
                hb_s = f"hb={sc['med_hb_s']:4.2f}s" if sc.get('med_hb_s') is not None else 'hb= none'
                pu_s = f"up={sc['post_up']:.3f} hdf={sc['post_hdf']:+.3f} ub={sc['post_ub']:4.1f} pz={sc['post_pz']:.3f} upr={sc['post_upright_frac']:.2f}" if sc.get('post_up') is not None else 'up=  -   hdf=  -    ub= -   pz=  -   upr= -  '
                print(f"  {c_nm:8s}: {sc['survived']:2d}/{sc['total']:2d} (set={sc['settled']:2d} {hb_s} br={sc['bridge_frac']:.2f} {pu_s}) | disp_x={sc['disp_x']:+5.2f}m | knee={sc['knee_rom']:.2f} | lift={sc['foot_lift']:.3f}m", flush=True)

        if a.showcase_json is not None and best_ckpt is not None:
            sh_cases = _build_heavy_showcase_cases(calm_cases)
            sh_rows = _run_batched_composite_eval(
                a.base_ckpt, a.r5_ckpt, best_ckpt, model, struct, mapper, key_ids, states, command, body_id, sh_cases, pool, dev,
                allow_skill_v3_handback=a.allow_skill_v3_handback,
            )
            sh_surv = int(sum(r['survived'] for r in sh_rows))
            sh_set = int(sum(r['settled_to_walk'] for r in sh_rows))
            a.showcase_json.parent.mkdir(parents=True, exist_ok=True)
            a.showcase_json.write_text(json.dumps(dict(ckpt=str(best_ckpt), survived=sh_surv, settled=sh_set, total=len(sh_rows), rows=sh_rows), indent=2))
            print(f"\n=== Heavy Showcase ({best_ckpt.name}) | {sh_surv}/{len(sh_rows)} survived | {sh_set}/{len(sh_rows)} settled ===", flush=True)
            for r in sh_rows:
                hb_s = f"{r['time_to_handback_s']:4.2f}s" if r['time_to_handback_s'] is not None else ' none'
                pu_s = f"up={r['post_up']:.3f} hdf={r['post_hdf']:+.3f} ub={r['post_ub']:4.1f} pz={r['post_pz']:.3f} upr={r['post_upright_frac']:.2f}" if r.get('post_up') is not None else ''
                print(f"  {r['id']:28s}: {r['reason']:14s} t={r['t_end']:5.2f}s br={r['bridge_frac']:.2f} hb={hb_s} disp={r['disp_x']:+5.2f}m {pu_s}", flush=True)

    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(results, indent=2))
    print(f'\nWrote eval summary -> {a.out_json}', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('harvest-rsi', 'train', 'eval-v2'), required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cloud-unthrottled', action='store_true')
    p.add_argument('--base-ckpt', type=Path, required=True)
    p.add_argument('--r5-ckpt', type=Path, default=None)
    p.add_argument('--resume-bridge', type=Path, default=None)
    p.add_argument('--bridge-ckpt', nargs='+', type=Path, default=None)
    p.add_argument('--walk-clip-npz', type=Path, default=None)
    p.add_argument('--templates-npz', type=Path, default=None)
    p.add_argument('--rsi-npz', type=Path, default=None)
    p.add_argument('--out-rsi-npz', type=Path, default=None)
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--worlds', type=int, default=1024)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--horizon', type=int, default=450)
    p.add_argument('--harvest-count', type=int, default=400)
    p.add_argument('--mix-harvest', default='heavy:0.30,back:0.25,lateral:0.25,mixed:0.20')
    p.add_argument('--alpha-smooth', type=float, default=0.65)
    p.add_argument('--mapper-iters', type=int, default=15)
    p.add_argument('--iterations', type=int, default=50)
    p.add_argument('--seconds', type=float, default=1200.0)
    p.add_argument('--lr', type=float, default=1.5e-4)
    p.add_argument('--critic-lr', type=float, default=5e-4)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=2048)
    p.add_argument('--critic-warmup', type=int, default=3)
    p.add_argument('--save-every', type=int, default=10)
    p.add_argument('--pause-ms', type=float, default=9.0)
    p.add_argument('--substep-pause-ms', type=float, default=3.5)
    p.add_argument('--warp-limit', type=float, default=4.2e9)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261216)
    p.add_argument('--allow-skill-v3-handback', action='store_true')
    p.add_argument('--natural-gait', action='store_true')
    p.add_argument('--walk-bc-coef', type=float, default=0.20)
    p.add_argument('--walk-bc-steps', type=int, default=4)
    p.add_argument('--walk-frac', type=float, default=0.30)
    p.add_argument('--walk-warmup-iters', type=int, default=0)
    p.add_argument('--rsi-anneal-iters', type=int, default=0)
    p.add_argument('--cases-json', type=Path)
    p.add_argument('--selection-report', type=Path)
    p.add_argument('--init-states-npz', type=Path)
    p.add_argument('--conditions', default='mixed,back,lateral,calm,wind')
    p.add_argument('--out-json', type=Path)
    p.add_argument('--showcase-json', type=Path, default=None)
    return p.parse_args()


def main():
    a = parse_args()
    if a.mode == 'harvest-rsi':
        if any(x is None for x in (a.r5_ckpt, a.walk_clip_npz, a.templates_npz, a.out_rsi_npz)):
            raise ValueError('harvest-rsi requires --r5-ckpt, --walk-clip-npz, --templates-npz, --out-rsi-npz')
        _harvest_rsi_main(a)
    elif a.mode == 'train':
        if any(x is None for x in (a.walk_clip_npz, a.rsi_npz, a.out)):
            raise ValueError('train requires --walk-clip-npz, --rsi-npz, --out')
        _train_bridge_main(a)
    else:
        if any(x is None for x in (a.r5_ckpt, a.bridge_ckpt, a.cases_json, a.selection_report, a.init_states_npz, a.out_json)):
            raise ValueError('eval-v2 requires --r5-ckpt, --bridge-ckpt, --cases-json, --selection-report, --init-states-npz, --out-json')
        _eval_v2_main(a)


if __name__ == '__main__':
    main()
