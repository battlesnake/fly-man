"""Stage 4d v2 (`skill_version = 13`): Pure-Proprioceptive 3-Mode FlyWire Bridge Trainer.

Architecture (`skill_version = 13`):
- Mode 0: Frozen `skill-v3` (20/20 calm walking, bit-for-bit 0.0 delta).
- Mode 1: Frozen `s4c` (`s4_proposer + s4_basis + recovery_decoder_700`) crisis catch.
- Mode 2: Dedicated FlyWire bridge subcircuit (`s4_bridge_proposer`, `s4_bridge_basis`,
  `bridge_decoder_700`) distilled from `bridge_walk_v5b/bridge-best.pt` on harvested
  `s4c` + `r5` post-recovery handoff states to stand upright cleanly and resume walking.

Modes:
- `harvest-s4c-rsi`: Run `s4c` with 3-mode proprioceptive gating to harvest post-recovery
  `(qpos, qvel, act)` states at crisis->bridge handoff, optionally merged with `r5` states.
- `train`: Closed-loop DAgger from `bridge_walk_v5b` teacher (+ optional RL polish) into
  `skill_version=13` FlyWire mode-2 subcircuit with periodic deterministic 4s RSI eval.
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.train_flywire_bridge_s4d', *sys.argv[1:]], _env)

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from human_fly.batched_task import advantages
from human_fly.common_students import (
    CommonStudent,
    GATE_STATE_3MODE_DIM,
    TEMPORAL_DIM,
    TEMPORAL_MEM_DIM,
    causal_delta_step,
    step_proprio_3mode_gate,
)
from human_fly.connectome import PROCESSED
from human_fly.muscle_mapper import MuscleMapper, extract_skeleton_structure, extract_warp_moment
from scripts.gpu_dapg import load_graph_student
from scripts.train_bridge_walk_teacher import (
    DEFAULT_NATURAL_GAIT_TARGETS,
    NaturalGaitSymTracker,
    _setup_warp,
    compute_heading_rel_kinematics,
    compute_natural_gait_score,
    natural_gait_indices,
    summarize_det_gait_metrics,
)
from scripts.train_flywire_distill_s4 import save_stage4_checkpoint
from scripts.train_gated_amp_teacher import AMP_FEAT_DIM, AMPDiscriminator, AMPReplayRing, parse_mix_gated, update_amp_discriminator
from scripts.train_hier_omni_teacher import (
    ACT_DIM,
    OBS_DIM,
    LatticeActor,
    LatticeValueNet,
    RunningObsNorm,
    actions_to_qdes,
    build_default_pose_and_spans,
    compute_hier_obs,
    qdes_to_actions,
)
from scripts.train_standalone_teacher import _schedule_aux_v3


def upgrade_s11_to_s13(s4c_ckpt: Path, *, arithmetic: str = 'dense') -> CommonStudent:
    """Losslessly upgrade frozen `s4c` (`skill_version=11`) into `skill_version=13` with mode-2 bridge subcircuit."""
    from scipy import sparse

    saved = torch.load(s4c_ckpt, map_location='cpu', weights_only=False)
    learner = saved.get('learner', saved)
    cfg = dict(learner['config'])
    base_sd = learner['state_dict']

    matrix = sparse.load_npz(PROCESSED / 'incoming_l2.npz')
    mean = base_sd['mean'].cpu().numpy()
    variance = base_sd['scale'].cpu().numpy() ** 2

    student = CommonStudent(
        kind='graph',
        groups=cfg['groups'],
        mean=mean,
        variance=variance,
        seed=int(cfg.get('seed', 81109001)),
        matrix=matrix,
        graph_arithmetic=arithmetic,
        graph_inputs=int(cfg.get('graph_inputs', 1024)),
        graph_outputs=int(cfg.get('graph_outputs', 512)),
        graph_interface_seed=int(cfg.get('graph_interface_seed', 20261029)),
        temporal_mode='causal_delta_v1',
        skill_dim=int(cfg.get('skill_dim', 24)),
        skill_hidden=int(cfg.get('skill_hidden', 128)),
        skill_version=13,
        s4_skill_dim=int(cfg.get('s4_skill_dim', 64)),
        s4_skill_hidden=int(cfg.get('s4_skill_hidden', 256)),
        s4_decoder_hidden=int(cfg.get('s4_decoder_hidden', 384)),
    )

    cur_sd = student.state_dict()
    skip_prefix = ('core.s4_bridge_', 'core.bridge_decoder_700.')
    for k, v in base_sd.items():
        if k.startswith(skip_prefix):
            continue
        if k in cur_sd and cur_sd[k].shape == v.shape:
            cur_sd[k] = v.clone().to(cur_sd[k].dtype)
    student.load_state_dict(cur_sd, strict=True)

    with torch.no_grad():
        student.core.s4_bridge_basis.load_state_dict(student.core.s4_basis.state_dict())
        student.core.s4_bridge_proposer.load_state_dict(student.core.s4_proposer.state_dict())
        student.core.bridge_decoder_700.load_state_dict(student.core.recovery_decoder_700.state_dict())

    for name, prm in student.named_parameters():
        trainable = name.startswith(('core.s4_bridge_proposer.', 'core.s4_bridge_basis.', 'core.bridge_decoder_700.'))
        prm.requires_grad_(trainable)
    student.train()
    return student


class BridgeDaggerRing:
    """GPU fp16 replay ring for mode-2 stand-up-and-walk transitions `(x_norm_2304, d_feat_378, targ_700)`."""

    def __init__(self, capacity: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.x_norm = torch.empty((capacity, 2304), dtype=torch.float16, device=device)
        self.d_feat = torch.empty((capacity, TEMPORAL_DIM), dtype=torch.float16, device=device)
        self.targ_700 = torch.empty((capacity, 700), dtype=torch.float16, device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add_batch(self, x_n: torch.Tensor, d_f: torch.Tensor, t_700: torch.Tensor) -> None:
        n = len(x_n)
        if n == 0:
            return
        if n >= self.capacity:
            self.x_norm.copy_(x_n[-self.capacity:].half())
            self.d_feat.copy_(d_f[-self.capacity:].half())
            self.targ_700.copy_(t_700[-self.capacity:].half())
            self.ptr = 0
            self.size = self.capacity
            return
        if self.ptr + n <= self.capacity:
            sl = slice(self.ptr, self.ptr + n)
            self.x_norm[sl].copy_(x_n.half())
            self.d_feat[sl].copy_(d_f.half())
            self.targ_700[sl].copy_(t_700.half())
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.x_norm[self.ptr:].copy_(x_n[:first].half())
            self.d_feat[self.ptr:].copy_(d_f[:first].half())
            self.targ_700[self.ptr:].copy_(t_700[:first].half())
            self.x_norm[:rem].copy_(x_n[first:].half())
            self.d_feat[:rem].copy_(d_f[first:].half())
            self.targ_700[:rem].copy_(t_700[first:].half())
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.x_norm[idx].float(), self.d_feat[idx].float(), self.targ_700[idx].float()


def _harvest_s4c_rsi_main(a):
    """Run frozen `s4c` on mixed perturbations and harvest post-recovery states at 3-mode handoff."""
    import mujoco
    from human_fly.common_evaluation import schedule as make_schedule
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.free_mocap import BODY, PREPARED
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.mocap_learning import rate_command
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_resident_reset import ResidentResetBank
    from scripts.review_sampler import training_case

    wp, mjw, put_pinned_model, _, heartbeat = _setup_warp(a.device, a.cloud_unthrottled, a.warp_limit)
    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(int(rng.integers(2**62)))

    model = mujoco.MjModel.from_binary_path(str(BODY))
    key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
    body_id = {model.body(i).name: i for i in range(model.nbody)}
    cmd_vec = rate_command('walk_forward', (1.0, 0.0), 1.0)
    helper = BalanceFeatures(model)

    student = load_graph_student(str(a.s4c_ckpt), arithmetic=('dense' if cuda else 'sparse')).to(dev).eval()
    wm, _ = put_pinned_model(model, mjw, wp)
    zt = np.load(a.templates_npz, allow_pickle=False)
    n_tpl_w = min(64, int(zt['n_walk']) if 'n_walk' in zt.files else len(zt['qpos']))
    template_arrays, first = None, None
    for row_i in range(n_tpl_w):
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

    n = a.worlds
    wd = mjw.put_data(model, first, nworld=n, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=2_000_000_000)

    mix_names, mix_probs = parse_mix_gated(a.mix_harvest)
    hz_eval = max(400, a.horizon)
    sched_len = hz_eval + 75

    def make_sched():
        cond = str(rng.choice(mix_names, p=mix_probs))
        off = 0
        if cond in ('back', 'lateral'):
            tc = training_case(rng, cond)
            force, bodies = make_schedule(tc)
            p0 = int(tc['pulses'][0]['start_tick']) if tc.get('pulses') else 100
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
            bodies = list(bodies[off:]) + ['thoracic1'] * off
        if len(force) < sched_len:
            pad_n = sched_len - len(force)
            force = np.vstack((force, np.zeros((pad_n, 3), dtype=np.float64)))
            bodies = list(bodies) + ['thoracic1'] * pad_n
        else:
            force = force[:sched_len]
            bodies = list(bodies[:sched_len])
        bids = np.asarray([body_id[b] for b in bodies], dtype=np.int64)
        return torch.from_numpy(force).to(dev, dtype=torch.float32), torch.from_numpy(bids).to(dev)

    f0, b0 = zip(*[make_sched() for _ in range(n)])
    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=key_ids, pelvis=helper.root, upper=helper.upper, floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=torch.as_tensor(cmd_vec, device=dev, dtype=torch.float32).unsqueeze(0).expand(n, -1).contiguous(),
        horizons=torch.full((n,), hz_eval, device=dev, dtype=torch.int64),
        choose_templates=lambda idx: torch.randint(0, n_tpl_w, (len(idx),), device=dev),
        force=torch.stack(f0), force_body=torch.stack(b0),
        choose_schedules=lambda idx: (
            lambda items: (torch.stack([x[0] for x in items]), torch.stack([x[1] for x in items]))
        )([make_sched() for _ in range(len(idx))]),
        use_cuda_graph=bool(cuda and a.cloud_unthrottled),
        pacer=GentleGpuPacer(torch, wp, enabled=(cuda and not a.cloud_unthrottled), pause_ms=a.pause_ms, substep_pause_ms=a.substep_pause_ms),
        substep_chunk=5,
    )

    qpos_live = wp.to_torch(wd.qpos)
    qvel_live = wp.to_torch(wd.qvel)
    act_live = wp.to_torch(wd.act)
    all_idx = torch.arange(n, device=dev, dtype=torch.int64)
    backend.needs_reset.fill_(True)
    raw_cur = backend.reset(all_idx)
    stud_mem = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)
    stud_s4c_st = torch.zeros((n, TEMPORAL_MEM_DIM + 3), device=dev, dtype=torch.float32)
    g3_state = torch.zeros((n, GATE_STATE_3MODE_DIM), device=dev, dtype=torch.float32)
    last_sample_tick = torch.full((n,), -100, device=dev, dtype=torch.int64)

    qpos_list, qvel_list, act_list, stats_rows = [], [], [], []
    target_n = int(a.harvest_count)
    try:
        for _ in range(8):
            for _ in range(hz_eval):
                with torch.no_grad():
                    x_n = student.normalize(raw_cur)
                    d_f, nxt_mem = causal_delta_step(x_n, stud_mem)
                    stud_mem.copy_(nxt_mem)
                    mode, _, _, _, nxt_g3 = step_proprio_3mode_gate(g3_state, raw_cur, x_n, d_f)
                    g3_state.copy_(nxt_g3)
                    act_700, stud_s4c_st = student.step(raw_cur, stud_s4c_st)
                    act_700 = act_700.clamp(-1.0, 1.0)

                obs_next, _, term, trunc = backend.step(act_700)
                up_r = backend.mechanics['upright']
                pz = backend.mechanics['pelvis_height']
                v_com = backend.mechanics['com_velocity']
                hn = torch.hypot(obs_next[:, 1], obs_next[:, 3]).clamp_min(1e-6)
                c_h, s_h = obs_next[:, 1] / hn, obs_next[:, 3] / hn
                v_fwd = c_h * v_com[:, 0] + s_h * v_com[:, 1]
                hd_f = c_h * obs_next[:, 2274] + s_h * obs_next[:, 2275]

                can_pick = (
                    ((mode == 2) | ((mode == 1) & (g3_state[:, 1] >= 25) & (g3_state[:, 2] >= 4)))
                    & (~term) & (~trunc)
                    & (up_r > 0.85) & (pz > 0.72)
                    & ((backend.ticks - last_sample_tick) >= 15)
                )
                if bool(can_pick.any()):
                    pick = torch.nonzero(can_pick, as_tuple=False).flatten()
                    qpos_list.append(qpos_live[pick].detach().cpu().numpy())
                    qvel_list.append(qvel_live[pick].detach().cpu().numpy())
                    act_list.append(act_live[pick].detach().cpu().numpy())
                    last_sample_tick[pick] = backend.ticks[pick]
                    for j in range(len(pick)):
                        p_j = int(pick[j])
                        stats_rows.append((float(up_r[p_j]), float(pz[p_j]), float(v_fwd[p_j]), float(hd_f[p_j])))

                done_idx = torch.nonzero(term | trunc, as_tuple=False).flatten()
                if len(done_idx):
                    raw_cur = backend.reset(done_idx)
                    if len(done_idx) != n:
                        raw_cur = backend.observation
                    stud_mem[done_idx] = 0.0
                    stud_s4c_st[done_idx] = 0.0
                    g3_state[done_idx] = 0.0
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

    q_s4c = np.concatenate(qpos_list, axis=0)[:target_n].astype(np.float32)
    v_s4c = np.concatenate(qvel_list, axis=0)[:target_n].astype(np.float32)
    act_s4c = np.concatenate(act_list, axis=0)[:target_n].astype(np.float32)

    zw = np.load(a.walk_clip_npz, allow_pickle=False)
    n_walk = min(64, len(zw['qpos']))
    w_idx = np.linspace(0, len(zw['qpos']) - 1, n_walk, dtype=np.int64)
    q_w = zw['qpos'][w_idx].astype(np.float32)
    v_w = zw['qvel'][w_idx].astype(np.float32)
    if 'act' in zw.files:
        act_w = zw['act'][w_idx].astype(np.float32) if zw['act'].ndim == 2 else np.broadcast_to(zw['act'].astype(np.float32), (n_walk, model.nu)).copy()
    else:
        act_w = np.full((n_walk, model.nu), 0.05, dtype=np.float32)

    parts_q, parts_v, parts_a = [q_w, q_s4c], [v_w, v_s4c], [act_w, act_s4c]
    n_r5 = 0
    if a.r5_rsi_npz is not None and a.r5_rsi_npz.exists():
        zr = np.load(a.r5_rsi_npz, allow_pickle=False)
        nw_r = int(zr['n_walk']) if 'n_walk' in zr.files else 0
        if len(zr['qpos']) > nw_r:
            parts_q.append(zr['qpos'][nw_r:].astype(np.float32))
            parts_v.append(zr['qvel'][nw_r:].astype(np.float32))
            parts_a.append(zr['act'][nw_r:].astype(np.float32))
            n_r5 = len(zr['qpos']) - nw_r

    q_all = np.concatenate(parts_q, axis=0)
    v_all = np.concatenate(parts_v, axis=0)
    act_all = np.concatenate(parts_a, axis=0)
    a.out_rsi_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out_rsi_npz, qpos=q_all, qvel=v_all, act=act_all, n_walk=np.int64(n_walk))

    st_arr = np.asarray(stats_rows, dtype=np.float64)
    print(
        f'Harvested {len(q_s4c)} s4c handoff states (+{n_walk} walk +{n_r5} r5 -> {len(q_all)} total) -> {a.out_rsi_npz} | '
        f'up_r={st_arr[:,0].mean():.3f} pz={st_arr[:,1].mean():.3f} v_fwd={st_arr[:,2].mean():.2f} hd_f={st_arr[:,3].mean():+.3f}',
        flush=True,
    )


def _train_s4d_bridge_main(a):
    """Distill `bridge_walk_v5b` teacher into `skill_version=13` mode-2 FlyWire subcircuit + optional RL polish."""
    import mujoco
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.free_mocap import BODY, PREPARED
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.mocap_learning import rate_command
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_resident_reset import ResidentResetBank

    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    wp, mjw, put_pinned_model, versions, heartbeat = _setup_warp(a.device, a.cloud_unthrottled, a.warp_limit)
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

    if a.resume_s13 is not None:
        student = load_graph_student(str(a.resume_s13), arithmetic=('dense' if cuda else 'sparse')).to(dev)
        for name, prm in student.named_parameters():
            prm.requires_grad_(
                name.startswith('core.s4_bridge_proposer.')
                or name.startswith('core.s4_bridge_basis.')
                or name.startswith('core.bridge_decoder_700.')
            )
    else:
        student = upgrade_s11_to_s13(a.s4c_ckpt, arithmetic=('dense' if cuda else 'sparse')).to(dev)

    student.latch_recovery = not bool(a.allow_handback)
    student.config['latch_recovery'] = not bool(a.allow_handback)

    base_student = None
    if a.skill_v3_target_blend or a.no_v3_blend or a.direct_v3_teacher:
        if a.base_ckpt is not None:
            base_student = load_graph_student(str(a.base_ckpt), arithmetic=('dense' if cuda else 'sparse')).to(dev).eval()
            for prm in base_student.parameters():
                prm.requires_grad_(False)
        elif a.skill_v3_target_blend or a.direct_v3_teacher:
            raise ValueError('--skill-v3-target-blend and --direct-v3-teacher require --base-ckpt')

    if a.direct_v3_teacher:
        ck_br = {}
        br_obs_norm = None
        br_actor = None
        br_alpha = 0.65
        walk_amp_disc = AMPDiscriminator(AMP_FEAT_DIM).to(dev).eval()
        for prm in walk_amp_disc.parameters():
            prm.requires_grad_(False)
        gait_targets = dict(DEFAULT_NATURAL_GAIT_TARGETS)
    else:
        ck_br = torch.load(a.bridge_ckpt, map_location='cpu', weights_only=False)
        br_obs_norm = RunningObsNorm(OBS_DIM).to(dev).eval()
        br_obs_norm.load_state_dict(ck_br['obs_norm_state_dict'])
        br_actor = LatticeActor().to(dev).eval()
        br_actor.load_state_dict(ck_br['actor_state_dict'])
        walk_amp_disc = AMPDiscriminator(AMP_FEAT_DIM).to(dev).eval()
        if 'walk_amp_disc_state_dict' in ck_br:
            walk_amp_disc.load_state_dict(ck_br['walk_amp_disc_state_dict'])
        for prm in list(br_actor.parameters()) + list(br_obs_norm.parameters()) + list(walk_amp_disc.parameters()):
            prm.requires_grad_(False)
        br_alpha = float(ck_br.get('alpha_smooth', 0.65))
        gait_targets = dict(ck_br.get('natural_gait_targets', DEFAULT_NATURAL_GAIT_TARGETS))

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

    walk_frac_ref = [0.45 if a.direct_v3_teacher else 0.25]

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
        if rng.random() < float(a.wind_prob):
            # Smooth continuous OU wind so s4_bridge handles long-horizon wind gusts
            t0_w = int(rng.integers(20, max(21, min(100, a.horizon // 4))))
            w_mag = float(rng.uniform(6.0, 20.0))
            w_ang = float(rng.uniform(-math.pi, math.pi))
            w_dir = np.array([math.cos(w_ang), math.sin(w_ang)], dtype=np.float64)
            ou = 1.0
            for tk in range(t0_w, len(force)):
                ou = 0.92 * ou + 0.08 * (1.0 + 0.4 * float(rng.normal()))
                force[tk, :2] += (w_mag * float(np.clip(ou, 0.25, 1.75))) * w_dir
        if rng.random() < 0.25 and a.horizon > 150:
            n_bumps = int(rng.integers(1, 3))
            for _ in range(n_bumps):
                t_p = int(rng.integers(60, a.horizon - 20))
                dur = int(rng.integers(6, 16))
                bname = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r')))
                strength = float(rng.uniform(20.0, 55.0))
                ang = float(rng.uniform(-math.pi, math.pi))
                force[t_p:t_p + dur, :2] += [strength * math.cos(ang), strength * math.sin(ang)]
                bodies[t_p:t_p + dur] = [bname] * dur
        rimp, _, boh = _schedule_aux_v3(force, bodies)
        recent_imp_sched[i] = torch.from_numpy(rimp).to(dev)
        body_oh_sched[i] = torch.from_numpy(boh).to(dev)
        bids = np.asarray([body_id[b] for b in bodies], dtype=np.int64)
        return torch.from_numpy(force).to(dev, dtype=torch.float32), torch.from_numpy(bids).to(dev)

    f_list, b_list = zip(*[make_sched(i) for i in range(n)])
    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=key_ids, pelvis=helper.root, upper=helper.upper, floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=torch.as_tensor(cmd_vec, device=dev, dtype=torch.float32).unsqueeze(0).expand(n, -1).contiguous(),
        horizons=torch.full((n,), a.horizon, device=dev, dtype=torch.int64),
        choose_templates=choose_tpl,
        force=torch.stack(f_list), force_body=torch.stack(b_list),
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
    a_filt_t = torch.zeros((n, ACT_DIM), device=dev, dtype=torch.float32)
    stud_mem = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)
    base_st = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32) if base_student is not None else None
    world_use_teacher = np.zeros((n,), dtype=bool)
    cur_beta = [float(a.dagger_beta_start)]

    def _v3_blend_weight(raw: torch.Tensor) -> torch.Tensor:
        hn = torch.hypot(raw[:, 1], raw[:, 3]).clamp_min(1e-6)
        c_h, s_h = raw[:, 1] / hn, raw[:, 3] / hn
        v_fwd = c_h * raw[:, 86] + s_h * raw[:, 87]
        hd_f = c_h * raw[:, 2274] + s_h * raw[:, 2275]
        u_up = ((raw[:, 6] - 0.91) / 0.05).clamp(0.0, 1.0)
        u_pz = ((raw[:, 0] - 0.82) / 0.06).clamp(0.0, 1.0)
        u_ch = ((c_h - 0.65) / 0.25).clamp(0.0, 1.0)
        u_vf = ((v_fwd - 0.40) / 0.35).clamp(0.0, 1.0)
        u_hd = ((0.06 - hd_f) / 0.07).clamp(0.0, 1.0)
        return (u_up * u_pz * u_ch * u_vf * u_hd).clamp(0.0, 1.0)

    def _fc4():
        return torch.stack((
            xpos_live[:, tr_id, 2] - floor_z, xpos_live[:, cr_id, 2] - floor_z,
            xpos_live[:, tl_id, 2] - floor_z, xpos_live[:, cl_id, 2] - floor_z,
        ), dim=-1)

    def _raw2314(raw):
        t_c = backend.ticks.clamp_max(backend.force.shape[1] - 1)
        return torch.cat((raw, backend.force[backend.rows, t_c], recent_imp_sched[backend.rows, t_c], body_oh_sched[backend.rows, t_c]), dim=1)

    def _reset_local(idx):
        qa = qdes_to_actions(qpos_live[idx][:, indep_q_t].float(), q_def_t, pos_span_t, neg_span_t)
        a_filt[idx] = qa
        a_filt_t[idx] = qa
        prev_toes_r[idx] = xpos_live[idx, tr_id]
        prev_toes_l[idx] = xpos_live[idx, tl_id]
        kin_r = compute_heading_rel_kinematics(xpos_live, qpos_live, backend.observation, floor_z, g_idx)
        sym_tracker.reset(idx, kin_r)
        stud_mem[idx] = 0.0
        if base_st is not None:
            base_st[idx] = 0.0
        for i_w in idx.tolist():
            world_use_teacher[i_w] = bool(rng.random() < cur_beta[0])

    all_idx = torch.arange(n, device=dev, dtype=torch.int64)
    (a.out / 'config.json').write_text(json.dumps(dict({k: str(v) for k, v in vars(a).items()}, versions=versions), indent=2))
    log = (a.out / 'metrics.jsonl').open('a')
    roll_steps = a.steps
    total_steps = 0

    def _run_det_bridge_eval(n_ticks: int = 200, eval_start_tick: int = 75) -> tuple[dict, torch.Tensor]:
        prev_wf, prev_beta = walk_frac_ref[0], cur_beta[0]
        walk_frac_ref[0] = 0.0
        cur_beta[0] = 0.0
        backend.force.zero_()
        recent_imp_sched.zero_()
        body_oh_sched.zero_()
        backend.needs_reset.fill_(True)
        raw_ev = backend.reset(all_idx)
        _reset_local(all_idx)
        student.eval()
        ever_fell_ev = torch.zeros((n,), device=dev, dtype=torch.bool)
        ev_up, ev_pz, ev_vf, ev_hdf, ev_ub, ev_ch, ev_calm, ev_adiff = [], [], [], [], [], [], [], []
        tr_hist_l, tl_hist_l, hr_hist_l, hl_hist_l, hz_hist_l, elb_hist_l = [], [], [], [], [], []
        sh_r_hist_l, sh_l_hist_l, shp_r_hist_l, shp_l_hist_l = [], [], [], []
        r_st_hist_l, l_st_hist_l = [], []
        r_heel_hist_l, l_heel_hist_l, r_hc_diff_hist_l, l_hc_diff_hist_l = [], [], [], []
        r_drag_hist_l, l_drag_hist_l, hr_toe_hist_l, hl_toe_hist_l = [], [], [], []
        prev_tr_ev = xpos_live[:, tr_id, :2].clone()
        prev_tl_ev = xpos_live[:, tl_id, :2].clone()
        with torch.no_grad():
            for ck_t in range(n_ticks):
                x_n = student.normalize(raw_ev)
                d_f, nxt_mem = causal_delta_step(x_n, stud_mem)
                stud_mem.copy_(nxt_mem)
                ro_b = student.core.graph_features_bridge(x_n, temporal=d_f)
                act_700 = student.core.commands_700_bridge(ro_b).clamp(-1.0, 1.0)
                if base_student is not None:
                    targ_v3_ev, nxt_b_ev = base_student.step(raw_ev, base_st)
                    base_st.copy_(nxt_b_ev)
                    targ_v3_ev = targ_v3_ev.clamp(-1.0, 1.0)
                else:
                    targ_v3_ev = None
                obs_next_ev, _, term_ev, trunc_ev = backend.step(act_700)
                ever_fell_ev |= term_ev
                ok_m = (~ever_fell_ev) & (~term_ev)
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
                if ck_t >= eval_start_tick and bool(ok_m.any()):
                    up_c = backend.mechanics['upright'][ok_m]
                    pz_c = backend.mechanics['pelvis_height'][ok_m]
                    vc_c = backend.mechanics['com_velocity'][ok_m]
                    hn_c = torch.hypot(obs_next_ev[ok_m, 1], obs_next_ev[ok_m, 3]).clamp_min(1e-6)
                    ch_c, sh_c = obs_next_ev[ok_m, 1] / hn_c, obs_next_ev[ok_m, 3] / hn_c
                    vf_c = ch_c * vc_c[:, 0] + sh_c * vc_c[:, 1]
                    hdf_c = ch_c * obs_next_ev[ok_m, 2274] + sh_c * obs_next_ev[ok_m, 2275]
                    hdl_c = -sh_c * obs_next_ev[ok_m, 2274] + ch_c * obs_next_ev[ok_m, 2275]
                    ub_c = torch.linalg.vector_norm(student.normalize(obs_next_ev[ok_m])[:, 122:171], dim=-1)
                    calm_c = (up_c > 0.96) & (hdf_c > -0.13) & (hdf_c < 0.04) & (hdl_c.abs() < 0.055) & (ub_c < 13.5) & (pz_c > 0.86)
                    ev_up.append(float(up_c.mean())); ev_pz.append(float(pz_c.mean()))
                    ev_vf.append(float(vf_c.mean())); ev_hdf.append(float(hdf_c.mean()))
                    ev_ub.append(float(ub_c.mean())); ev_ch.append(float(ch_c.mean()))
                    ev_calm.append(float(calm_c.float().mean()))
                    if targ_v3_ev is not None:
                        ev_adiff.append(float((act_700[ok_m] - targ_v3_ev[ok_m]).abs().mean()))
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
        n_surv = int((~ever_fell_ev).sum().item())
        gait_m = summarize_det_gait_metrics(
            tr_hist_l, tl_hist_l, hr_hist_l, hl_hist_l, hz_hist_l, elb_hist_l, ~ever_fell_ev,
            sh_r_hist_l, sh_l_hist_l, shp_r_hist_l, shp_l_hist_l, r_st_hist_l, l_st_hist_l,
            r_heel_hist_l, l_heel_hist_l, r_hc_diff_hist_l, l_hc_diff_hist_l,
            r_drag_hist_l, l_drag_hist_l, hr_toe_hist_l, hl_toe_hist_l,
        )
        walk_frac_ref[0] = prev_wf
        cur_beta[0] = prev_beta
        f_l, b_l = zip(*[make_sched(i) for i in range(n)])
        backend.force.copy_(torch.stack(f_l))
        backend.force_body.copy_(torch.stack(b_l))
        backend.needs_reset.fill_(True)
        raw_reset = backend.reset(all_idx)
        _reset_local(all_idx)
        out_det = dict(
            det_surv=round(n_surv / float(n), 4),
            det_up=round(float(np.mean(ev_up)), 3) if ev_up else 0.0,
            det_pz=round(float(np.mean(ev_pz)), 3) if ev_pz else 0.0,
            det_vf=round(float(np.mean(ev_vf)), 2) if ev_vf else 0.0,
            det_hdf=round(float(np.mean(ev_hdf)), 3) if ev_hdf else 0.0,
            det_ub=round(float(np.mean(ev_ub)), 1) if ev_ub else 0.0,
            det_ch=round(float(np.mean(ev_ch)), 3) if ev_ch else 0.0,
            det_calm_frac=round(float(np.mean(ev_calm)), 3) if ev_calm else 0.0,
            **gait_m,
        )
        out_det['det_gait_score'] = round(compute_natural_gait_score(out_det, gait_targets), 4)
        if ev_adiff:
            out_det['det_adiff'] = round(float(np.mean(ev_adiff)), 3)
        return out_det, raw_reset

    try:
        direct_c_norm = None
        w_phic_cat = w_phin_cat = walk_amp_opt = walk_fake_ring = None
        if a.direct_v3_teacher:
            # Calibrate walk_amp_disc, RunningObsNorm, and calm gait_targets directly from closed-loop skill-v3
            prev_wf_c = walk_frac_ref[0]
            walk_frac_ref[0] = 1.0
            backend.force.zero_(); recent_imp_sched.zero_(); body_oh_sched.zero_()
            backend.needs_reset.fill_(True)
            raw_w = backend.reset(all_idx)
            _reset_local(all_idx)
            w_obs_l, w_phic_l, w_phin_l = [], [], []
            c_hdf_l, c_elb_l, c_hz_l, c_hf_l, c_sh_l = [], [], [], [], []
            with torch.no_grad():
                for ct in range(90):
                    raw2314_w = _raw2314(raw_w)
                    a_cur_w = qdes_to_actions(qpos_live[:, indep_q_t].float(), q_def_t, pos_span_t, neg_span_t)
                    obs163_w, _, _ = compute_hier_obs(
                        raw2314_w, qpos_live, qvel_live, indep_q_t, indep_d_t,
                        q_def_t, half_rng_t, _fc4(), a_cur_w, vel_cmd_fix, cue_ones,
                    )
                    kin_w = compute_heading_rel_kinematics(xpos_live, qpos_live, raw_w, floor_z, g_idx)
                    act_w, nxt_bw = base_student.step(raw_w, base_st)
                    base_st.copy_(nxt_bw)
                    nxt_w, _, term_w, trunc_w = backend.step(act_w.clamp(-1.0, 1.0))
                    ok_w = (~term_w) & (~trunc_w) & (raw_w[:, 0] > 0.78) & (raw_w[:, 6] > 0.90)
                    if ct >= 5 and bool(ok_w.any()):
                        nxt2314_w = _raw2314(nxt_w)
                        a_nxt_w = qdes_to_actions(qpos_live[:, indep_q_t].float(), q_def_t, pos_span_t, neg_span_t)
                        nxt_obs163_w, _, _ = compute_hier_obs(
                            nxt2314_w, qpos_live, qvel_live, indep_q_t, indep_d_t,
                            q_def_t, half_rng_t, _fc4(), a_nxt_w, vel_cmd_fix, cue_ones,
                        )
                        w_obs_l.append(obs163_w[ok_w].float())
                        w_phic_l.append(obs163_w[ok_w, :AMP_FEAT_DIM].float())
                        w_phin_l.append(nxt_obs163_w[ok_w, :AMP_FEAT_DIM].float())
                        c_hdf_l.append(kin_w['hd_f'][ok_w].mean())
                        c_elb_l.append((0.5 * (kin_w['elb_r'] + kin_w['elb_l']))[ok_w].mean())
                        c_hz_l.append((0.5 * (kin_w['hr_z'] + kin_w['hl_z']))[ok_w].mean())
                        c_hf_l.append((0.5 * (kin_w['hr_fwd'] + kin_w['hl_fwd']))[ok_w].mean())
                        c_sh_l.append((0.5 * (kin_w['sh_elv_r'] + kin_w['sh_elv_l']))[ok_w].mean())
                    dn_w = torch.nonzero(term_w | trunc_w, as_tuple=False).flatten()
                    if len(dn_w):
                        raw_w = backend.reset(dn_w)
                        if len(dn_w) != n:
                            raw_w = backend.observation
                        _reset_local(dn_w)
                    else:
                        raw_w = nxt_w
            w_obs_cat = torch.cat(w_obs_l, dim=0)
            w_phic_cat = torch.cat(w_phic_l, dim=0)
            w_phin_cat = torch.cat(w_phin_l, dim=0)
            direct_c_norm = RunningObsNorm(OBS_DIM).to(dev)
            direct_c_norm.update(w_obs_cat)
            direct_c_norm.var.clamp_min_(1e-2)
            direct_c_norm.eval()
            walk_amp_disc.fit_normalizer(w_phic_cat)
            for prm in walk_amp_disc.parameters():
                prm.requires_grad_(True)
            walk_amp_opt = torch.optim.AdamW(walk_amp_disc.parameters(), lr=1.5e-5, weight_decay=1e-4)
            walk_fake_ring = AMPReplayRing(200_000, AMP_FEAT_DIM, dev)
            if c_hdf_l:
                gait_targets = dict(
                    hdf=round(float(torch.stack(c_hdf_l).mean()), 4),
                    elb=round(float(torch.stack(c_elb_l).mean()), 4),
                    hand_z=round(float(torch.stack(c_hz_l).mean()), 4),
                    hand_fwd=round(float(torch.stack(c_hf_l).mean()), 4),
                    sh_elv=round(float(torch.stack(c_sh_l).mean()), 4),
                )
            walk_frac_ref[0] = prev_wf_c
            print(f'[Direct v3 Collect] {len(w_obs_cat)} obs ({len(w_phic_cat)} pairs) | [Calm Targets] {json.dumps(gait_targets)}', flush=True)

        # Phase 1: Closed-Loop Pure-Walk DAgger (`bridge_walk` or direct `skill-v3` -> `s4_bridge`)
        ring = BridgeDaggerRing(a.dagger_ring_size, dev)
        trainable_d = [p for p in student.parameters() if p.requires_grad]
        d_opt = torch.optim.AdamW(trainable_d, lr=a.dagger_lr, weight_decay=1e-4)

        init_det, raw_cur = _run_det_bridge_eval(n_ticks=200, eval_start_tick=75)
        print(f'[Bridge Init Det 4s Check] {json.dumps(init_det)}', flush=True)

        best_d_key = (False, -1.0, -999.0, -1.0, -999.0) if a.natural_gait else (False, -1.0, -9.0, -1.0, -999.0, -999.0)
        best_dagger_path = a.out / 'student-bridge-dagger-best.pt'
        final_dagger_path = a.out / 'student-bridge-dagger-final.pt'
        best_det = dict(init_det)
        d_it = 0
        d_start = time.monotonic()

        while time.monotonic() - d_start < a.dagger_seconds and not (a.out / 'STOP').exists():
            t0 = time.monotonic()
            frac = min(1.0, (time.monotonic() - d_start) / max(1.0, a.dagger_seconds))
            b_start, b_end = float(a.dagger_beta_start), float(a.dagger_beta_end)
            cur_beta[0] = b_start + (b_end - b_start) * min(1.0, frac / 0.70)
            lr_cur = a.dagger_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in d_opt.param_groups:
                pg['lr'] = lr_cur

            student.eval()
            win_d = [0, 0]
            for _ in range(roll_steps):
                raw2314 = _raw2314(raw_cur)
                jm = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                fc4_c = _fc4()
                with torch.no_grad():
                    if a.direct_v3_teacher:
                        targ_v3_700, nxt_bst = base_student.step(raw_cur, base_st)
                        base_st.copy_(nxt_bst)
                        targ_700 = targ_v3_700.clamp(-1.0, 1.0)
                    else:
                        obs163, _, _ = compute_hier_obs(
                            raw2314, qpos_live, qvel_live, indep_q_t, indep_d_t,
                            q_def_t, half_rng_t, fc4_c, a_filt_t, vel_cmd_fix, cue_ones,
                        )
                        a_cmd = br_actor.mean_only(br_obs_norm(obs163)).clamp(-1.0, 1.0)
                        a_filt_t.copy_((1.0 - br_alpha) * a_filt_t + br_alpha * a_cmd)
                        q_des = actions_to_qdes(a_filt_t, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                        targ_br_700 = mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm, q_des).clamp(-1.0, 1.0)
                        if base_student is not None and not a.no_v3_blend:
                            targ_v3_700, nxt_bst = base_student.step(raw_cur, base_st)
                            base_st.copy_(nxt_bst)
                            targ_v3_700 = targ_v3_700.clamp(-1.0, 1.0)
                            w_v3 = _v3_blend_weight(raw_cur).unsqueeze(-1)
                            targ_700 = ((1.0 - w_v3) * targ_br_700 + w_v3 * targ_v3_700).clamp(-1.0, 1.0)
                        else:
                            targ_700 = targ_br_700

                    x_n = student.normalize(raw_cur)
                    d_f, nxt_mem = causal_delta_step(x_n, stud_mem)
                    stud_mem.copy_(nxt_mem)
                    ro_b = student.core.graph_features_bridge(x_n, temporal=d_f)
                    s_act_700 = student.core.commands_700_bridge(ro_b).clamp(-1.0, 1.0)

                ok_add = (raw_cur[:, 6] > (0.84 if a.direct_v3_teacher else 0.78)) & (raw_cur[:, 0] > (0.76 if a.direct_v3_teacher else 0.70))
                if bool(ok_add.any()):
                    ring.add_batch(x_n[ok_add], d_f[ok_add], targ_700[ok_add])
                use_t = torch.as_tensor(world_use_teacher, device=dev, dtype=torch.bool).unsqueeze(-1)
                exec_700 = torch.where(use_t, targ_700, s_act_700).clamp(-1.0, 1.0)
                obs_next, _, term, trunc = backend.step(exec_700)
                total_steps += n

                done_idx = torch.nonzero(term | trunc, as_tuple=False).flatten()
                if len(done_idx):
                    for i_d in done_idx.tolist():
                        if not world_use_teacher[i_d]:
                            win_d[0] += 1
                            win_d[1] += int(not bool(term[i_d]))
                    raw_cur = backend.reset(done_idx)
                    if len(done_idx) != n:
                        raw_cur = backend.observation
                    _reset_local(done_idx)
                else:
                    raw_cur = obs_next

            collect_s = max(1e-3, time.monotonic() - t0)
            student.train()
            loss_sum, rmse_sum, d_cnt = 0.0, 0.0, 0
            if ring.size >= max(256, a.dagger_batch // 4):
                for _ in range(a.dagger_updates):
                    xb, db, yb = ring.sample(a.dagger_batch)
                    ro_b = student.core.graph_features_bridge(xb, temporal=db)
                    pre_700 = student.core.commands_700_bridge_pre_tanh(ro_b)
                    pred_700 = torch.tanh(pre_700)
                    err_act = (pred_700 - yb).square().mean()
                    err_exc = (torch.sigmoid(5.0 * (pred_700 - 0.5)) - torch.sigmoid(5.0 * (yb - 0.5))).square().mean()
                    pre_targ = torch.atanh((yb * 0.98).clamp(-0.98, 0.98))
                    err_pre = F.smooth_l1_loss(pre_700, pre_targ)
                    loss = err_act + 0.5 * err_exc + 0.05 * err_pre
                    d_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(trainable_d, 1.0)
                    d_opt.step()
                    loss_sum += float(loss.detach())
                    rmse_sum += float(err_act.detach().sqrt())
                    d_cnt += 1

            if heartbeat is not None:
                heartbeat.beat()
            d_it += 1
            is_last_d = (time.monotonic() - d_start >= a.dagger_seconds) or (a.out / 'STOP').exists()
            det_m = {}
            if d_it % 15 == 0 or is_last_d:
                det_m, raw_cur = _run_det_bridge_eval(n_ticks=200, eval_start_tick=75)
                if a.natural_gait:
                    det_k = (
                        det_m['det_surv'] >= 0.90,
                        round(det_m['det_surv'], 3),
                        round(det_m['det_gait_score'], 3),
                        det_m['det_calm_frac'],
                        -abs(det_m['det_hdf'] - gait_targets['hdf']),
                    )
                else:
                    det_k = (
                        det_m['det_surv'] >= 0.90,
                        round(det_m['det_surv'], 3),
                        -round(det_m.get('det_adiff', 1.0), 2),
                        det_m['det_calm_frac'],
                        -abs(det_m['det_hdf']),
                        -det_m['det_ub'],
                    )
                if det_k > best_d_key:
                    best_d_key = det_k
                    best_det = det_m
                    save_stage4_checkpoint(student, best_dagger_path, phase='bridge_dagger', iteration=d_it, steps=total_steps)

            row = dict(
                phase='bridge_dagger',
                iteration=d_it,
                steps=total_steps,
                beta=round(cur_beta[0], 3),
                lr=round(lr_cur, 6),
                decisions_per_s=round((roll_steps * n) / collect_s, 1),
                bc_loss=round(loss_sum / max(1, d_cnt), 5),
                bc_rmse=round(rmse_sum / max(1, d_cnt), 5),
                student_surv_rate=round(win_d[1] / win_d[0], 4) if win_d[0] > 0 else None,
                **det_m,
                ring_size=ring.size,
                wall=round(time.monotonic() - started, 1),
            )
            if cuda:
                free_b, tot_b = torch.cuda.mem_get_info()
                row['vram_gb'] = round((tot_b - free_b) / 1e9, 2)
            log.write(json.dumps(row) + '\n'); log.flush()
            print(json.dumps(row), flush=True)

        save_stage4_checkpoint(student, final_dagger_path, phase='bridge_dagger', iteration=d_it, steps=total_steps)
        del ring
        torch.cuda.empty_cache()

        # Phase 2: Optional Pure-Walk RL Polish (`s4_bridge_proposer` on `bridge_walk` reward)
        skip_rl = (
            (not a.natural_gait)
            and (not a.direct_v3_teacher)
            and best_det.get('det_surv', 0.0) >= 0.94
            and best_det.get('det_calm_frac', 0.0) >= 0.72
            and (base_student is None or best_det.get('det_adiff', 1.0) <= 0.15)
        )
        if skip_rl:
            print(f'[Bridge RL Skipped] DAgger already converged cleanly: {best_det}', flush=True)
        elif a.rl_seconds > 0 and not (a.out / 'STOP').exists():
            init_rl = best_dagger_path if (best_dagger_path.exists() and best_det.get('det_calm_frac', 0.0) >= 0.15) else final_dagger_path
            ck_d = torch.load(init_rl, map_location='cpu', weights_only=False)
            student.load_state_dict(ck_d['learner']['state_dict'], strict=False)
            anchor_d = None
            if a.rl_anchor_coef > 0.0:
                anchor_d = load_graph_student(str(init_rl), arithmetic=('dense' if cuda else 'sparse')).to(dev).eval()
                for prm in anchor_d.parameters():
                    prm.requires_grad_(False)

            for name, prm in student.named_parameters():
                prm.requires_grad_(name.startswith('core.s4_bridge_proposer.'))
            prop_params = [p for p in student.parameters() if p.requires_grad]
            p_opt = torch.optim.AdamW([{'params': prop_params, 'lr': a.rl_lr, 'base_lr': a.rl_lr}], weight_decay=1e-4)

            head_params = []
            head_opt = None
            v3_targ_buf = v3_w_buf = None
            if a.rl_v3_decoder_bc > 0.0 and base_student is not None and anchor_d is not None:
                head_params = [
                    p for nm, p in student.named_parameters()
                    if nm.startswith('core.s4_bridge_basis.') or nm.startswith('core.bridge_decoder_700.')
                ]
                head_opt = torch.optim.AdamW(head_params, lr=1.5e-4, weight_decay=1e-4)
                v3_targ_buf = torch.empty((roll_steps, n, 700), device=dev, dtype=torch.float16)
                v3_w_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float16)

            critic = LatticeValueNet(OBS_DIM).to(dev)
            if direct_c_norm is not None:
                c_norm = direct_c_norm
            else:
                c_norm = RunningObsNorm(OBS_DIM).to(dev)
                if 'critic_state_dict' in ck_br:
                    critic.load_state_dict(ck_br['critic_state_dict'])
                c_norm.load_state_dict(ck_br['obs_norm_state_dict'])
            c_norm.eval()
            c_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)

            walk_frac_ref[0] = 0.30 if a.direct_v3_teacher else 0.25

            cur_beta[0] = 0.0
            world_use_teacher[:] = False
            f_l, b_l = zip(*[make_sched(i) for i in range(n)])
            backend.force.copy_(torch.stack(f_l))
            backend.force_body.copy_(torch.stack(b_l))
            backend.needs_reset.fill_(True)
            raw_cur = backend.reset(all_idx)
            _reset_local(all_idx)

            s4_dim = int(student.core.s4_skill_dim)
            std_vec = torch.full((s4_dim,), a.rl_sigma, device=dev, dtype=torch.float32)
            raw_n_buf = torch.empty((roll_steps, n, 2304), device=dev, dtype=torch.float16)
            dfeat_buf = torch.empty((roll_steps, n, TEMPORAL_DIM), device=dev, dtype=torch.float16)
            c_obs_buf = torch.empty((roll_steps, n, OBS_DIM), device=dev, dtype=torch.float32)
            z_buf = torch.empty((roll_steps, n, s4_dim), device=dev, dtype=torch.float32)
            lp_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
            val_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
            nval_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
            rew_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
            term_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.bool)
            trunc_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.bool)

            best_rl_key = (False, -1.0, -999.0, -1.0, -999.0) if a.natural_gait else (False, -1.0, -9.0, -1.0, -999.0, -999.0)
            rl_lr_mult, rl_reverted, rl_it = 1.0, 0, 0
            rl_start = time.monotonic()

            while time.monotonic() - rl_start < a.rl_seconds and not (a.out / 'STOP').exists():
                t0 = time.monotonic()
                student.eval(); critic.eval()
                pc_up_v, pc_hdf_v, pc_ub_v, pc_pz_v, pc_vf_v, pc_ch_v, pc_calm_v, wamp_v = [], [], [], [], [], [], [], []
                win_rl = [0, 0]

                for t in range(roll_steps):
                    raw2314 = _raw2314(raw_cur)
                    with torch.no_grad():
                        x_n = student.normalize(raw_cur)
                        d_f, nxt_mem = causal_delta_step(x_n, stud_mem)
                        stud_mem.copy_(nxt_mem)
                        z_mu = student.core.s4_bridge_latent_mean(x_n, d_f)
                        z_draw = z_mu + std_vec.unsqueeze(0) * torch.randn_like(z_mu)
                        lp = torch.distributions.Normal(z_mu, std_vec.unsqueeze(0)).log_prob(z_draw).sum(-1)
                        ro_b = student.core.graph_features_bridge(x_n, temporal=d_f, skill_override=z_draw)
                        act_700 = student.core.commands_700_bridge(ro_b).clamp(-1.0, 1.0)
                        if base_student is not None:
                            targ_v3_rl, nxt_bst = base_student.step(raw_cur, base_st)
                            base_st.copy_(nxt_bst)
                            targ_v3_rl = targ_v3_rl.clamp(-1.0, 1.0)
                            w_v3_rl = _v3_blend_weight(raw_cur)
                        else:
                            targ_v3_rl, w_v3_rl = None, None
                        obs163, _, _ = compute_hier_obs(
                            raw2314, qpos_live, qvel_live, indep_q_t, indep_d_t,
                            q_def_t, half_rng_t, _fc4(), a_filt, vel_cmd_fix, cue_ones,
                        )
                        v = critic(c_norm(obs163))
                        a_filt.copy_(qdes_to_actions(qpos_live[:, indep_q_t].float(), q_def_t, pos_span_t, neg_span_t))

                    obs_next, _, term, trunc = backend.step(act_700)
                    ctrl_700 = backend.controls
                    up_r = backend.mechanics['upright']
                    pz = backend.mechanics['pelvis_height']
                    v_com = backend.mechanics['com_velocity']
                    nxt2314 = _raw2314(obs_next)
                    with torch.no_grad():
                        nxt_obs163, _, _ = compute_hier_obs(
                            nxt2314, qpos_live, qvel_live, indep_q_t, indep_d_t,
                            q_def_t, half_rng_t, _fc4(), a_filt, vel_cmd_fix, cue_ones,
                        )
                        nval = critic(c_norm(nxt_obs163))
                        r_walk_amp = walk_amp_disc.style_reward(obs163[:, :AMP_FEAT_DIM], nxt_obs163[:, :AMP_FEAT_DIM])
                        if walk_fake_ring is not None:
                            ok_amp = (~term) & (~trunc)
                            if bool(ok_amp.any()):
                                walk_fake_ring.add_batch(obs163[ok_amp, :AMP_FEAT_DIM], nxt_obs163[ok_amp, :AMP_FEAT_DIM])

                    kin_p = compute_heading_rel_kinematics(xpos_live, qpos_live, obs_next, floor_z, g_idx)
                    c_h, s_h = kin_p['c_h'], kin_p['s_h']
                    v_wx, v_wy = v_com[:, 0], v_com[:, 1]
                    v_fwd = c_h * v_wx + s_h * v_wy
                    v_lat = -s_h * v_wx + c_h * v_wy
                    yaw_ang2 = kin_p['yaw_ang2']
                    ub_vel = torch.linalg.vector_norm(student.normalize(obs_next)[:, 122:171], dim=-1)
                    hd_f, hd_l = kin_p['hd_f'], kin_p['hd_l']

                    cur_tr, cur_tl = kin_p['cur_tr'], kin_p['cur_tl']
                    hr_toe, hl_toe = kin_p['hr_toe'], kin_p['hl_toe']
                    r_low = (hr_toe < 0.040) | (kin_p['hc_r'] < 0.040)
                    l_low = (hl_toe < 0.040) | (kin_p['hc_l'] < 0.040)
                    vr_spd = torch.linalg.vector_norm((cur_tr[:, :2] - prev_toes_r[:, :2]) * 50.0, dim=1)
                    vl_spd = torch.linalg.vector_norm((cur_tl[:, :2] - prev_toes_l[:, :2]) * 50.0, dim=1)
                    drag_pen = -2.40 * (
                        r_low.float() * (vr_spd - 0.25).clamp(0.0, 2.5)
                        + l_low.float() * (vl_spd - 0.25).clamp(0.0, 2.5)
                    )
                    high_kick_pen = -0.50 * ((hl_toe - 0.30).clamp_min(0.0) + (hr_toe - 0.30).clamp_min(0.0))
                    smooth_eff = -0.04 * ctrl_700.square().mean(dim=1)

                    r_alive = 1.0 + 0.8 * up_r.clamp(0.0, 1.0).square() + 0.5 * torch.exp(-((pz - 0.92) / 0.10).square())
                    r_up_s = 0.50 * ((up_r - 0.88) / 0.10).clamp(0.0, 1.0) + 0.80 * torch.exp(-((1.0 - up_r).clamp_min(0.0) / 0.030).square())
                    r_hdl_s = 0.35 * (1.0 - hd_l.abs() / 0.14).clamp(0.0, 1.0) + 0.35 * torch.exp(-(hd_l / 0.030).square())
                    r_pz_s = 0.35 * ((pz - 0.80) / 0.12).clamp(0.0, 1.0) + 0.45 * torch.exp(-((pz - 0.92) / 0.045).square())
                    r_vf_s = (
                        1.20 * torch.exp(-((v_fwd - 1.02) / 0.20).square()) * torch.exp(-(v_lat / 0.22).square())
                        + 1.40 * torch.exp(-((v_wx - 1.02) / 0.22).square()) * torch.exp(-(v_wy / 0.25).square())
                        - 2.20 * (backend.ticks >= 60).float() * ((0.80 - v_fwd).clamp_min(0.0) / 0.40)
                    )
                    r_yaw_s = 0.80 * (0.5 * (1.0 + c_h)) + 1.00 * torch.exp(-yaw_ang2 / 0.16)
                    r_lift_s = 0.30 * (1.0 - (torch.maximum(hr_toe, hl_toe) - 0.14).clamp_min(0.0) / 0.16).clamp(0.0, 1.0)
                    if a.natural_gait and (base_student is None or a.no_v3_blend or a.direct_v3_teacher):
                        nat = sym_tracker.update_and_reward(kin_p, backend.ticks, gait_targets)
                        r_ub_s = 0.40 * (1.0 - (ub_vel - 16.0).clamp_min(0.0) / 20.0).clamp(0.0, 1.0)
                        r_v3_al = (
                            1.2 * w_v3_rl * torch.exp(-2.5 * (act_700 - targ_v3_rl).abs().mean(dim=-1))
                            if (base_student is not None and a.direct_v3_teacher) else 0.0
                        )
                        rew = (
                            r_alive + 3.8 * r_walk_amp + r_v3_al
                            + r_up_s + nat['r_hdf_s'] + r_hdl_s + r_pz_s + r_ub_s + r_vf_s + r_yaw_s + r_lift_s
                            + nat['r_elb_q'] + nat['r_sh_elv'] + nat['r_hand_z'] + nat['r_hand_center']
                            + nat['r_arm_swing'] + nat['r_arm_amp'] + nat['r_sym']
                            + nat['r_stance_sym'] + nat['r_heel_sym'] + nat['r_flat_foot'] + nat['r_swing_clear'] + nat['r_cadence']
                            + drag_pen + high_kick_pen + smooth_eff
                        )
                    else:
                        hdf_target = -0.055 if base_student is not None else -0.045
                        r_hdf_s = 0.80 * (1.0 - (hd_f - hdf_target).abs() / 0.22).clamp(0.0, 1.0) + 1.00 * torch.exp(-((hd_f - hdf_target) / 0.045).square())
                        if base_student is not None:
                            # Only cap excessive flail above ub_vel > 15.0 so arms swing freely
                            r_ub_s = 0.50 * (1.0 - (ub_vel - 15.0).clamp_min(0.0) / 20.0).clamp(0.0, 1.0)
                            r_v3_align = 2.0 * w_v3_rl * torch.exp(-2.5 * (act_700 - targ_v3_rl).abs().mean(dim=-1))
                            amp_coef = 3.5
                        else:
                            r_ub_s = (
                                1.40 * (1.0 - (ub_vel - 8.0).clamp_min(0.0) / 22.0).clamp(0.0, 1.0)
                                + 1.40 * torch.exp(-((ub_vel - 8.0).clamp_min(0.0) / 10.0).square())
                                + 0.80 * torch.exp(-((ub_vel - 8.0).clamp_min(0.0) / 4.0).square())
                            )
                            r_v3_align = torch.zeros_like(r_ub_s)
                            amp_coef = 2.5
                        rew = (
                            r_alive + amp_coef * r_walk_amp + r_v3_align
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
                    raw_n_buf[t].copy_(x_n.half()); dfeat_buf[t].copy_(d_f.half())
                    c_obs_buf[t].copy_(c_norm(obs163))
                    z_buf[t].copy_(z_draw); lp_buf[t].copy_(lp)
                    val_buf[t].copy_(v); nval_buf[t].copy_(nval); rew_buf[t].copy_(rew)
                    term_buf[t].copy_(term); trunc_buf[t].copy_(trunc)
                    if v3_targ_buf is not None and targ_v3_rl is not None:
                        v3_targ_buf[t].copy_(targ_v3_rl.half())
                        v3_w_buf[t].copy_(w_v3_rl.half())
                    total_steps += n

                    done_idx = torch.nonzero(term | trunc, as_tuple=False).flatten()
                    if len(done_idx):
                        win_rl[0] += len(done_idx)
                        win_rl[1] += int((~term[done_idx]).sum().item())
                        raw_cur = backend.reset(done_idx)
                        if len(done_idx) != n:
                            raw_cur = backend.observation
                        _reset_local(done_idx)
                    else:
                        raw_cur = obs_next

                collect_s = max(1e-3, time.monotonic() - t0)
                adv, ret = advantages(rew_buf, val_buf, nval_buf, term_buf, trunc_buf, gamma=0.99, lam=0.95)
                c_flat = c_obs_buf.reshape(-1, OBS_DIM)
                r_flat = ret.reshape(-1)
                critic.train()
                vl_sum, c_cnt = 0.0, 0
                c_mb = max(a.rl_minibatch, 2048)
                for _ in range(a.rl_epochs):
                    ord_c = torch.randperm(len(c_flat), device=dev)
                    for s0 in range(0, len(c_flat), c_mb):
                        idx = ord_c[s0:s0 + c_mb]
                        vl = 0.5 * ((critic(c_flat[idx]) - r_flat[idx]) / 100.0).square().mean()
                        c_opt.zero_grad(set_to_none=True); vl.backward()
                        nn.utils.clip_grad_norm_(critic.parameters(), 1.0); c_opt.step()
                        vl_sum += float(vl.detach()); c_cnt += 1

                flat_x = raw_n_buf.reshape(-1, 2304)
                flat_d = dfeat_buf.reshape(-1, TEMPORAL_DIM)
                flat_z = z_buf.reshape(-1, s4_dim)
                flat_lp = lp_buf.reshape(-1)
                flat_adv = adv.reshape(-1)
                a_norm = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

                kl_mean, anch_mean = 0.0, 0.0
                if rl_it >= a.rl_critic_warmup:
                    backup = {nm: p.detach().clone() for nm, p in student.named_parameters() if p.requires_grad}
                    student.train()
                    kl_sum, anch_sum, kl_cnt = 0.0, 0.0, 0
                    reverted_now = early_stopped = False
                    std_batch = std_vec.unsqueeze(0)
                    for _ in range(a.rl_epochs):
                        perm = torch.randperm(len(flat_x), device=dev)
                        for s0 in range(0, len(flat_x), a.rl_minibatch):
                            sel = perm[s0:s0 + a.rl_minibatch]
                            xb, db, zb, lpb, adv_b = flat_x[sel].float(), flat_d[sel].float(), flat_z[sel], flat_lp[sel], a_norm[sel]
                            z_mu_new = student.core.s4_bridge_latent_mean(xb, db)
                            lp_new = torch.distributions.Normal(z_mu_new, std_batch).log_prob(zb).sum(-1)
                            log_r = (lp_new - lpb).clamp(-10.0, 10.0)
                            ratio = torch.exp(log_r)
                            ppo_loss = -torch.minimum(ratio * adv_b, ratio.clamp(0.80, 1.20) * adv_b).mean()
                            if anchor_d is not None:
                                with torch.no_grad():
                                    z_anch = anchor_d.core.s4_bridge_latent_mean(xb, db)
                                anch_loss = (z_mu_new - z_anch).square().mean()
                                tot_loss = ppo_loss + a.rl_anchor_coef * anch_loss
                            else:
                                anch_loss = ppo_loss.new_zeros(())
                                tot_loss = ppo_loss
                            approx_kl = float(((torch.exp(log_r) - 1.0) - log_r).mean().detach())
                            if not math.isfinite(approx_kl) or approx_kl > 4.0 * a.rl_target_kl:
                                with torch.no_grad():
                                    for nm, p in student.named_parameters():
                                        if nm in backup:
                                            p.copy_(backup[nm])
                                rl_lr_mult = max(0.25, rl_lr_mult * 0.65)
                                for pg in p_opt.param_groups:
                                    pg['lr'] = pg['base_lr'] * rl_lr_mult
                                rl_reverted += 1
                                reverted_now = True
                                break
                            if approx_kl > 1.5 * a.rl_target_kl:
                                early_stopped = True
                                break
                            p_opt.zero_grad(set_to_none=True)
                            tot_loss.backward()
                            nn.utils.clip_grad_norm_(prop_params, 1.0)
                            p_opt.step()
                            kl_sum += approx_kl; anch_sum += float(anch_loss.detach()); kl_cnt += 1
                        if reverted_now or early_stopped:
                            break
                    kl_mean = kl_sum / max(1, kl_cnt)
                    anch_mean = anch_sum / max(1, kl_cnt)
                    if not reverted_now:
                        if early_stopped:
                            rl_lr_mult = max(0.30, rl_lr_mult * 0.85)
                        elif kl_mean < 0.6 * a.rl_target_kl:
                            rl_lr_mult = min(1.5, rl_lr_mult * 1.1)
                        for pg in p_opt.param_groups:
                            pg['lr'] = pg['base_lr'] * rl_lr_mult

                    if head_opt is not None and v3_targ_buf is not None:
                        flat_v3_t = v3_targ_buf.reshape(-1, 700)
                        flat_v3_w = v3_w_buf.reshape(-1)
                        for p in head_params:
                            p.requires_grad_(True)
                        student.train()
                        n_all = len(flat_x)
                        for _ in range(4):
                            sel_h = torch.randint(0, n_all, (min(1024, n_all),), device=dev)
                            xb_h, db_h = flat_x[sel_h].float(), flat_d[sel_h].float()
                            y_v3_h = flat_v3_t[sel_h].float()
                            w_c = flat_v3_w[sel_h].float().clamp(0.0, 1.0).unsqueeze(-1)
                            with torch.no_grad():
                                y_anch_h = anchor_d.core.commands_700_bridge(
                                    anchor_d.core.graph_features_bridge(xb_h, temporal=db_h)
                                ).clamp(-1.0, 1.0)
                                z_fix_h = student.core.s4_bridge_latent_mean(xb_h, db_h)
                            ro_h = student.core.graph_features_bridge(xb_h, temporal=db_h, skill_override=z_fix_h)
                            pred_h = student.core.commands_700_bridge(ro_h)
                            y_mix_h = w_c * y_v3_h + (1.0 - w_c) * y_anch_h
                            loss_h = a.rl_v3_decoder_bc * (pred_h - y_mix_h).square().mean()
                            head_opt.zero_grad(set_to_none=True)
                            loss_h.backward()
                            nn.utils.clip_grad_norm_(head_params, 1.0)
                            head_opt.step()
                        for p in head_params:
                            p.requires_grad_(False)

                if walk_amp_opt is not None and walk_fake_ring is not None and w_phic_cat is not None:
                    update_amp_discriminator(walk_amp_disc, walk_amp_opt, w_phic_cat, w_phin_cat, walk_fake_ring, steps=4, batch_size=512)
                    walk_amp_disc.eval()

                if heartbeat is not None:
                    heartbeat.beat()
                rl_it += 1
                is_last_r = (time.monotonic() - rl_start >= a.rl_seconds) or (a.out / 'STOP').exists()
                det_m = {}
                if rl_it % 15 == 0 or is_last_r:
                    det_m, raw_cur = _run_det_bridge_eval(n_ticks=200, eval_start_tick=75)
                    if a.natural_gait:
                        det_k = (
                            det_m['det_surv'] >= 0.90,
                            round(det_m['det_surv'], 3),
                            round(det_m['det_gait_score'], 3),
                            det_m['det_calm_frac'],
                            -abs(det_m['det_hdf'] - gait_targets['hdf']),
                        )
                    else:
                        det_k = (
                            det_m['det_surv'] >= 0.90,
                            round(det_m['det_surv'], 3),
                            -round(det_m.get('det_adiff', 1.0), 2),
                            det_m['det_calm_frac'],
                            -abs(det_m['det_hdf']),
                            -det_m['det_ub'],
                        )
                    rl_best_path = a.out / 'student-bridge-rl-best.pt'
                    if det_k > best_rl_key:
                        best_rl_key = det_k
                        save_stage4_checkpoint(student, rl_best_path, phase='bridge_rl', iteration=rl_it, steps=total_steps)

                row = dict(
                    phase='bridge_rl',
                    iteration=rl_it,
                    steps=total_steps,
                    decisions_per_s=round((roll_steps * n) / collect_s, 1),
                    rew_mean=round(float(rew_buf.mean()), 3),
                    surv_rate=round(win_rl[1] / win_rl[0], 4) if win_rl[0] > 0 else None,
                    pc_up=round(float(np.mean(pc_up_v)), 3) if pc_up_v else None,
                    pc_hdf=round(float(np.mean(pc_hdf_v)), 3) if pc_hdf_v else None,
                    pc_ub=round(float(np.mean(pc_ub_v)), 1) if pc_ub_v else None,
                    pc_pz=round(float(np.mean(pc_pz_v)), 3) if pc_pz_v else None,
                    pc_vf=round(float(np.mean(pc_vf_v)), 2) if pc_vf_v else None,
                    pc_ch=round(float(np.mean(pc_ch_v)), 3) if pc_ch_v else None,
                    pc_calm_frac=round(float(np.mean(pc_calm_v)), 3) if pc_calm_v else None,
                    walk_amp_rew=round(float(np.mean(wamp_v)), 3) if wamp_v else None,
                    **det_m,
                    vl=round(vl_sum / max(1, c_cnt), 5),
                    kl=round(kl_mean, 5), anch_mse=round(anch_mean, 5),
                    reverted=rl_reverted, lr_mult=round(rl_lr_mult, 4),
                    wall=round(time.monotonic() - started, 1),
                )
                log.write(json.dumps(row) + '\n'); log.flush()
                print(json.dumps(row), flush=True)

            save_stage4_checkpoint(student, a.out / 'student-bridge-rl-final.pt', phase='bridge_rl', iteration=rl_it, steps=total_steps)
    finally:
        if heartbeat is not None:
            heartbeat.close()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('harvest-s4c-rsi', 'train'), required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cloud-unthrottled', action='store_true')
    p.add_argument('--base-ckpt', type=Path, default=None)
    p.add_argument('--s4c-ckpt', type=Path, required=True)
    p.add_argument('--resume-s13', type=Path, default=None)
    p.add_argument('--bridge-ckpt', type=Path, default=None)
    p.add_argument('--skill-v3-target-blend', action='store_true')
    p.add_argument('--no-v3-blend', action='store_true')
    p.add_argument('--direct-v3-teacher', action='store_true')
    p.add_argument('--allow-handback', action='store_true')
    p.add_argument('--natural-gait', action='store_true')
    p.add_argument('--walk-clip-npz', type=Path, required=True)
    p.add_argument('--templates-npz', type=Path, default=None)
    p.add_argument('--r5-rsi-npz', type=Path, default=None)
    p.add_argument('--out-rsi-npz', type=Path, default=None)
    p.add_argument('--rsi-npz', type=Path, default=None)
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--worlds', type=int, default=512)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--horizon', type=int, default=300)
    p.add_argument('--wind-prob', type=float, default=0.35)
    p.add_argument('--harvest-count', type=int, default=400)
    p.add_argument('--mix-harvest', default='heavy:0.30,back:0.25,lateral:0.25,mixed:0.20')
    p.add_argument('--mapper-iters', type=int, default=15)
    p.add_argument('--dagger-seconds', type=float, default=720.0)
    p.add_argument('--dagger-ring-size', type=int, default=160_000)
    p.add_argument('--dagger-updates', type=int, default=32)
    p.add_argument('--dagger-batch', type=int, default=1024)
    p.add_argument('--dagger-lr', type=float, default=1.2e-3)
    p.add_argument('--dagger-beta-start', type=float, default=0.85)
    p.add_argument('--dagger-beta-end', type=float, default=0.35)
    p.add_argument('--rl-seconds', type=float, default=360.0)
    p.add_argument('--rl-lr', type=float, default=1.5e-4)
    p.add_argument('--rl-sigma', type=float, default=0.18)
    p.add_argument('--rl-epochs', type=int, default=4)
    p.add_argument('--rl-minibatch', type=int, default=2048)
    p.add_argument('--rl-critic-warmup', type=int, default=2)
    p.add_argument('--rl-target-kl', type=float, default=0.05)
    p.add_argument('--rl-anchor-coef', type=float, default=0.10)
    p.add_argument('--rl-v3-decoder-bc', type=float, default=0.0)
    p.add_argument('--pause-ms', type=float, default=9.0)
    p.add_argument('--substep-pause-ms', type=float, default=3.5)
    p.add_argument('--warp-limit', type=float, default=4.2e9)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261216)
    return p.parse_args()


def main():
    a = parse_args()
    if a.mode == 'harvest-s4c-rsi':
        if any(x is None for x in (a.templates_npz, a.out_rsi_npz)):
            raise ValueError('harvest-s4c-rsi requires --templates-npz and --out-rsi-npz')
        _harvest_s4c_rsi_main(a)
    else:
        if any(x is None for x in (a.rsi_npz, a.out)):
            raise ValueError('train requires --rsi-npz and --out')
        if not a.direct_v3_teacher and a.bridge_ckpt is None:
            raise ValueError('train requires --bridge-ckpt unless --direct-v3-teacher is set')
        _train_s4d_bridge_main(a)


if __name__ == '__main__':
    main()
