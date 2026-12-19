"""Stage 4: Pure Proprioceptive FlyWire Connectome Distillation & RL+AMP Polish.

Distills `gated_amp_r5/teacher-final.pt` (privileged 37-DOF + MuscleMapper teacher)
into a pure proprioceptive `CommonStudent(kind='graph', temporal_mode='causal_delta_v1',
skill_dim=48, skill_hidden=256, skill_version=10)`:
- Zero privileged external force/impulse/body-hit inputs at runtime.
- Zero `MuscleMapper` quadratic solver at runtime: all 700 muscles (138 groups) are driven
  directly through the 2-hop signed FlyWire connectome.
- Preserves `73/80 skill-v3` on calm ticks by keeping base walking weights frozen and
  routing recovery / RSI-dance-martial-arts skills through the gated `skill_basis` +
  `skill_proposer` + `recovery_decoder` pathway.
- Supports Phase 1 (Online DAgger on Warp L4 with dance/sport/MA RSI starts) and Phase 2
  (On-policy FlyWire PPO + 41-clip dance/sport/MA AMP polish) plus CPU `--mode eval-v2`.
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.train_flywire_distill_s4', *sys.argv[1:]], _env)

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy import sparse
import torch
from torch import nn
import torch.nn.functional as F

from human_fly.common_students import (
    CommonStudent,
    GATE_STATE_DIM,
    TEMPORAL_DIM,
    causal_delta_step,
    compute_proprio_gate_signals,
    step_proprio_hysteresis,
)
from human_fly.connectome import PROCESSED
from human_fly.muscle_mapper import (
    MuscleMapper,
    extract_skeleton_structure,
    extract_warp_moment,
)
from scripts.gpu_dapg import load_graph_student
from scripts.train_gated_amp_teacher import (
    AMP_FEAT_DIM,
    AMPDiscriminator,
    AMPReplayRing,
    GatedHierRecoveryController,
    load_mocap_amp_and_bc_data,
    parse_mix_gated,
    update_amp_discriminator,
)
from scripts.train_hier_omni_teacher import (
    OBS_DIM,
    LatticeActor,
    LatticeValueNet,
    RunningObsNorm,
    compute_hier_obs,
)
from scripts.train_standalone_teacher import (
    StandaloneCaseSim,
    _build_heavy_showcase_cases,
    _schedule_aux_v3,
)


def build_stage4_flywire_student(
    base_ckpt: Path,
    *,
    arithmetic: str = 'dense',
    skill_dim: int = 64,
    skill_hidden: int = 256,
    decoder_hidden: int = 384,
    freeze_base: bool = True,
) -> CommonStudent:
    """Upgrade frozen `skill-v3` CommonStudent into a Stage 4b `skill_version=11` 700-muscle FlyWire student."""
    saved = torch.load(base_ckpt, map_location='cpu', weights_only=False)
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
        skill_version=11,
        s4_skill_dim=int(skill_dim),
        s4_skill_hidden=int(skill_hidden),
        s4_decoder_hidden=int(decoder_hidden),
    )

    # Copy ALL weights & buffers verbatim from 73/80 skill-v3 (including core.skill_basis & skill_proposer!)
    cur_sd = student.state_dict()
    skip_prefix = ('core.s4_', 'core.recovery_decoder_700.')
    for k, v in base_sd.items():
        if k.startswith(skip_prefix):
            continue
        if k in cur_sd and cur_sd[k].shape == v.shape:
            cur_sd[k] = v.clone().to(cur_sd[k].dtype)
    student.load_state_dict(cur_sd, strict=True)

    with torch.no_grad():
        nn.init.normal_(student.core.s4_basis.weight, mean=0.0, std=0.05)
        for m in student.core.s4_proposer:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(student.core.s4_proposer[-1].weight, gain=0.05)
        nn.init.orthogonal_(student.core.recovery_decoder_700[0].weight, gain=1.0)
        nn.init.zeros_(student.core.recovery_decoder_700[0].bias)
        nn.init.orthogonal_(student.core.recovery_decoder_700[-1].weight, gain=0.05)
        nn.init.zeros_(student.core.recovery_decoder_700[-1].bias)

    if freeze_base:
        for name, prm in student.named_parameters():
            trainable = name.startswith(('core.s4_basis.', 'core.s4_proposer.', 'core.recovery_decoder_700.'))
            prm.requires_grad_(trainable)

    student.train()
    return student


def upgrade_s11_to_s12(
    ckpt_path: Path,
    *,
    arithmetic: str = 'dense',
    alpha_init_bias: float = 3.0,
) -> CommonStudent:
    """Losslessly upgrade a `skill_version=11` Stage 4 student checkpoint into `skill_version=12` with `s4_alpha_head`."""
    saved = torch.load(ckpt_path, map_location='cpu', weights_only=False)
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
        skill_version=12,
        s4_skill_dim=int(cfg.get('s4_skill_dim', 64)),
        s4_skill_hidden=int(cfg.get('s4_skill_hidden', 256)),
        s4_decoder_hidden=int(cfg.get('s4_decoder_hidden', 384)),
    )

    cur_sd = student.state_dict()
    skip_prefix = ('core.dense_', 'core.operator_', 'core.transpose_', 'core.nodes_')
    for k, v in base_sd.items():
        if k.startswith(skip_prefix):
            continue
        if k not in cur_sd or cur_sd[k].shape != v.shape:
            raise KeyError(f'upgrade_s11_to_s12 mismatch on key {k!r}')
        cur_sd[k] = v.clone().to(cur_sd[k].dtype)
    student.load_state_dict(cur_sd, strict=True)

    with torch.no_grad():
        nn.init.orthogonal_(student.core.s4_alpha_head[1].weight, gain=1.0)
        nn.init.zeros_(student.core.s4_alpha_head[1].bias)
        nn.init.orthogonal_(student.core.s4_alpha_head[-1].weight, gain=0.01)
        nn.init.constant_(student.core.s4_alpha_head[-1].bias, float(alpha_init_bias))

    student.train()
    return student


def save_stage4_checkpoint(
    student: CommonStudent,
    out_path: Path,
    *,
    phase: str,
    iteration: int,
    steps: int,
    extra: dict | None = None,
) -> None:
    """Save `CommonStudent` in standard sparse-compatible format loadable by `load_graph_student`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = dict(student.config)
    cfg['graph_arithmetic'] = 'sparse'
    sd = {
        k: v.detach().cpu()
        for k, v in student.state_dict().items()
        if not k.startswith(('core.dense_', 'core.operator_', 'core.transpose_', 'core.nodes_'))
    }
    payload = dict(
        learner=dict(config=cfg, state_dict=sd),
        init='stage4_flywire_distill',
        phase=phase,
        iteration=int(iteration),
        steps=int(steps),
    )
    if extra:
        payload.update(extra)
    torch.save(payload, out_path, _use_new_zipfile_serialization=False)


class DaggerReplayRing:
    """Fixed-capacity GPU fp16 ring storing `(x_norm_2304, d_feat_378, teacher_700, weight, gate)`."""

    def __init__(self, capacity: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.x_norm = torch.empty((capacity, 2304), dtype=torch.float16, device=device)
        self.d_feat = torch.empty((capacity, TEMPORAL_DIM), dtype=torch.float16, device=device)
        self.targ_700 = torch.empty((capacity, 700), dtype=torch.float16, device=device)
        self.weights = torch.empty((capacity,), dtype=torch.float16, device=device)
        self.gates = torch.empty((capacity,), dtype=torch.float16, device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add_batch(self, x_n: torch.Tensor, d_f: torch.Tensor, t_700: torch.Tensor, w: torch.Tensor, g: torch.Tensor) -> None:
        n = len(x_n)
        if n == 0:
            return
        if n >= self.capacity:
            self.x_norm.copy_(x_n[-self.capacity:].half())
            self.d_feat.copy_(d_f[-self.capacity:].half())
            self.targ_700.copy_(t_700[-self.capacity:].half())
            self.weights.copy_(w[-self.capacity:].half())
            self.gates.copy_(g[-self.capacity:].half())
            self.ptr = 0
            self.size = self.capacity
            return
        if self.ptr + n <= self.capacity:
            sl = slice(self.ptr, self.ptr + n)
            self.x_norm[sl].copy_(x_n.half())
            self.d_feat[sl].copy_(d_f.half())
            self.targ_700[sl].copy_(t_700.half())
            self.weights[sl].copy_(w.half())
            self.gates[sl].copy_(g.half())
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.x_norm[self.ptr:].copy_(x_n[:first].half())
            self.d_feat[self.ptr:].copy_(d_f[:first].half())
            self.targ_700[self.ptr:].copy_(t_700[:first].half())
            self.weights[self.ptr:].copy_(w[:first].half())
            self.gates[self.ptr:].copy_(g[:first].half())
            self.x_norm[:rem].copy_(x_n[first:].half())
            self.d_feat[:rem].copy_(d_f[first:].half())
            self.targ_700[:rem].copy_(t_700[first:].half())
            self.weights[:rem].copy_(w[first:].half())
            self.gates[:rem].copy_(g[first:].half())
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (
            self.x_norm[idx].float(),
            self.d_feat[idx].float(),
            self.targ_700[idx].float(),
            self.weights[idx].float(),
            self.gates[idx].float(),
        )


def _student_forward_700_pre(
    student: CommonStudent,
    x_norm: torch.Tensor,
    d_feat: torch.Tensor,
    rec_gate: torch.Tensor,
    skill_override: torch.Tensor | None = None,
):
    """Run compiled 700-muscle FlyWire graph returning `(pre_700, act_700, gate_1d)`."""
    readout = student.core.graph_features(x_norm, temporal=d_feat, skill_override=skill_override, rec_gate=rec_gate)
    pre_700 = student.core.commands_700_pre_tanh(x_norm, readout, student.group_index, rec_gate=rec_gate)
    act_700 = torch.tanh(pre_700)
    return pre_700, act_700, rec_gate.reshape(-1)


def _distill_main(a):
    import mujoco
    from human_fly.batched_task import advantages
    from human_fly.common_evaluation import schedule as make_schedule
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.free_mocap import BODY, PREPARED
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.mocap_learning import rate_command
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_resident_reset import ResidentResetBank
    from scripts.review_sampler import training_case

    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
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

    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(int(rng.integers(2**62)))

    heartbeat = guard = None
    if cuda:
        from human_fly.vram_heartbeat import Heartbeat
        from scripts.benchmark_mjwarp import AllocationBudget
        heartbeat = Heartbeat(torch)
        wdev = wp.get_device(a.device)
        guard = AllocationBudget(wdev.get_allocator(), int(max(a.warp_limit, 14e9)) if a.cloud_unthrottled else int(a.warp_limit))
        wp.set_device_allocator(wdev, guard)

    model = mujoco.MjModel.from_binary_path(str(BODY))
    struct = extract_skeleton_structure(model)
    mapper = MuscleMapper(struct, reg=1e-3, n_iters=a.mapper_iters, compensate_passive=True).to(dev)
    knee_r_idx = struct.indep_names.index('knee_angle_r')
    knee_l_idx = struct.indep_names.index('knee_angle_l')

    key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
    body_id = {model.body(i).name: i for i in range(model.nbody)}
    cmd_vec = rate_command('walk_forward', (1.0, 0.0), 1.0)
    helper = BalanceFeatures(model)
    wm, _ = put_pinned_model(model, mjw, wp)

    mocap_bank = load_mocap_amp_and_bc_data(
        model, struct, body_id, key_ids, a.omni_clips_npz, a.walk_clip_npz, dev,
    )
    real_c = mocap_bank['real_phi_curr']
    real_n = mocap_bank['real_phi_next']
    amp_disc = AMPDiscriminator(AMP_FEAT_DIM).to(dev)
    amp_disc.fit_normalizer(real_c)
    amp_opt = torch.optim.AdamW(amp_disc.parameters(), lr=2e-5, weight_decay=1e-4)
    amp_ring = AMPReplayRing(200_000, AMP_FEAT_DIM, dev)
    walk_amp_disc = AMPDiscriminator(AMP_FEAT_DIM).to(dev)
    walk_amp_disc.fit_normalizer(mocap_bank['walk_phi_curr'])
    walk_amp_opt = torch.optim.AdamW(walk_amp_disc.parameters(), lr=5e-5, weight_decay=1e-4)
    walk_amp_ring = AMPReplayRing(200_000, AMP_FEAT_DIM, dev)

    zt = np.load(a.templates_npz, allow_pickle=False)
    n_tpl_total = len(zt['qpos'])
    n_walk_tpl = min(64, n_tpl_total)
    template_arrays, first = None, None
    for row_i in range(n_tpl_total):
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
    bank.reset(torch.arange(n, device=dev), torch.arange(n, device=dev) % n_walk_tpl)

    # Frozen Stage 3 r5 teacher (+ optional bridge_walk normal-walk teacher) & FlyWire student
    base_student = load_graph_student(a.base_ckpt, arithmetic=('dense' if cuda else 'sparse')).to(dev).eval()
    for prm in base_student.parameters():
        prm.requires_grad_(False)
    t_ck = torch.load(a.teacher_ckpt, map_location='cpu', weights_only=False)
    t_obs_norm = RunningObsNorm(OBS_DIM).to(dev).eval()
    t_obs_norm.load_state_dict(t_ck['obs_norm_state_dict'])
    t_actor = LatticeActor().to(dev).eval()
    t_actor.load_state_dict(t_ck['actor_state_dict'])
    for prm in list(t_actor.parameters()) + list(t_obs_norm.parameters()):
        prm.requires_grad_(False)

    # Pure proprioceptive FlyWire student
    if a.resume_student is not None:
        if a.upgrade_s12:
            student = upgrade_s11_to_s12(
                a.resume_student, arithmetic=('dense' if cuda else 'sparse'), alpha_init_bias=a.alpha_init_bias,
            ).to(dev)
            print(f'Upgraded {a.resume_student.name} -> skill_version=12 (alpha_init_bias={a.alpha_init_bias})', flush=True)
        else:
            student = load_graph_student(a.resume_student, arithmetic=('dense' if cuda else 'sparse')).to(dev)
        is_s12_init = (getattr(student.core, 'skill_version', 11) == 12 and student.core.s4_alpha_head is not None)
        train_prefixes = ('core.s4_proposer.', 'core.s4_alpha_head.') if is_s12_init else ('core.s4_basis.', 'core.s4_proposer.', 'core.recovery_decoder_700.')
        for name, prm in student.named_parameters():
            prm.requires_grad_(name.startswith(train_prefixes))
    else:
        student = build_stage4_flywire_student(
            a.base_ckpt, arithmetic=('dense' if cuda else 'sparse'),
            skill_dim=a.skill_dim, skill_hidden=a.skill_hidden, freeze_base=True,
        ).to(dev)
    latch_rec = bool(a.latch_recovery or getattr(student, 'latch_recovery', False))
    if latch_rec:
        student.latch_recovery = True
        student.config['latch_recovery'] = True

    if a.bridge_ckpt is not None:
        from scripts.train_bridge_walk_teacher import CompositeRecoveryController
        b_ck = torch.load(a.bridge_ckpt, map_location='cpu', weights_only=False)
        b_obs_norm = RunningObsNorm(OBS_DIM).to(dev).eval()
        b_obs_norm.load_state_dict(b_ck['obs_norm_state_dict'])
        b_actor = LatticeActor().to(dev).eval()
        b_actor.load_state_dict(b_ck['actor_state_dict'])
        for prm in list(b_actor.parameters()) + list(b_obs_norm.parameters()):
            prm.requires_grad_(False)
        teacher_ctrl = CompositeRecoveryController(
            n, base_student, t_actor, t_obs_norm, b_actor, b_obs_norm, mapper, struct,
            alpha_smooth=float(t_ck.get('alpha_smooth', 0.65)),
            allow_skill_v3_handback=(not latch_rec),
            device=dev,
        )
        print(f'Using CompositeRecoveryController with bridge={a.bridge_ckpt.name} (handback={not latch_rec})', flush=True)
    else:
        teacher_ctrl = GatedHierRecoveryController(
            n, base_student, t_actor, t_obs_norm, mapper, struct,
            alpha_smooth=float(t_ck.get('alpha_smooth', 0.65)),
            clean_exit_ticks=int(t_ck.get('clean_exit_ticks', 18)),
            ramp_ticks=int(t_ck.get('ramp_ticks', 15)),
            yaw_compass=bool(t_ck.get('yaw_compass', True)),
            settle_clean=bool(t_ck.get('settle_clean', False)),
            device=dev,
        )

    # Inherit teacher's AMP discriminator if present to preserve r5 motion prior
    if 'amp_disc_state_dict' in t_ck and a.omni_clips_npz.name == 'omni_clip_bank.npz':
        amp_disc.load_state_dict(t_ck['amp_disc_state_dict'])

    mix_names, mix_probs = parse_mix_gated(a.mix_s4)
    world_kind = ['mixed'] * n
    world_tpl = [0] * n
    world_use_teacher = np.zeros((n,), dtype=bool)
    next_horizons = np.full(n, a.horizon, dtype=np.int64)
    recent_imp_sched = torch.zeros((n, a.horizon + 75, 3), dtype=torch.float32, device=dev)
    arrest_mask_sched = torch.zeros((n, a.horizon + 75), dtype=torch.float32, device=dev)
    body_oh_sched = torch.zeros((n, a.horizon + 75, 4), dtype=torch.float32, device=dev)
    force_trig_sched = torch.zeros((n, a.horizon + 75), dtype=torch.bool, device=dev)
    cur_beta = [0.70]

    def make_world_schedule(i: int):
        cond = str(rng.choice(mix_names, p=mix_probs))
        world_kind[i] = cond
        world_use_teacher[i] = bool(rng.random() < cur_beta[0])
        world_tpl[i] = int(rng.integers(0, n_walk_tpl))
        off = 0
        ftrig = np.zeros(a.horizon + 75, dtype=bool)

        if cond == 'rsi_dance_ma' and n_tpl_total > n_walk_tpl:
            world_tpl[i] = int(rng.integers(n_walk_tpl, n_tpl_total))
            force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            hz = 360
            if rng.random() < 0.40:
                bname = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r', 'head_neck')))
                dur = int(rng.integers(6, 22))
                strength = float(rng.uniform(45.0, 145.0))
                ang = float(rng.uniform(-math.pi, math.pi))
                t_p = int(rng.integers(10, 35))
                force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                bodies[t_p:t_p + dur] = [bname] * dur
                ftrig[t_p:t_p + 6] = True
        elif cond in ('calm', 'wind', 'lateral', 'back'):
            tc = training_case(rng, cond)
            force, bodies = make_schedule(tc)
            if cond in ('calm', 'wind'):
                hz = min(a.horizon, 400 if cond == 'wind' else 320)
            else:
                p0 = int(tc['pulses'][0]['start_tick']) if tc['pulses'] else 100
                off = max(0, p0 - int(rng.integers(14, 28)))
                hz = min(a.horizon - off, 440)
                t0_p = max(0, p0 - off)
                if t0_p < len(ftrig):
                    ftrig[t0_p:min(len(ftrig), t0_p + 6)] = True
        elif cond == 'handoff':
            force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            t_p = int(rng.integers(14, 28))
            hz = 340
            if rng.random() >= 0.30:
                bname = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r')))
                dur = int(rng.integers(6, 19))
                strength = float(rng.uniform(25.0, 55.0))
                ang = float(rng.uniform(-math.pi, math.pi))
                force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                bodies[t_p:t_p + dur] = [bname] * dur
            ftrig[t_p:t_p + 6] = True
        elif cond == 'heavy':
            force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            ep_sc = float(rng.uniform(0.65, 1.05))
            n_p = int(rng.choice((1, 2)))
            hz = 420 if n_p == 1 else 520
            t_p = int(rng.integers(12, 28))
            for _ in range(n_p):
                rh = rng.random()
                if rh < 0.45:
                    bname, dur = 'head_neck', int(rng.integers(4, 9))
                    strength = float(rng.uniform(180.0, 380.0)) * ep_sc
                    ang = float(rng.uniform(-math.pi, math.pi))
                elif rh < 0.78:
                    bname = str(rng.choice(('humerus_l', 'humerus_r')))
                    dur = int(rng.integers(15, 41))
                    strength = float(rng.uniform(100.0, 180.0)) * ep_sc
                    ang = float(rng.uniform(-math.pi, math.pi))
                else:
                    bname, dur = 'thoracic1', int(rng.integers(25, 55))
                    strength = float(rng.uniform(120.0, 340.0)) * ep_sc
                    ang = float(rng.uniform(math.pi - 0.55, math.pi + 0.55))
                if t_p + dur <= a.horizon:
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                    bodies[t_p:t_p + dur] = [bname] * dur
                    ftrig[t_p:min(len(ftrig), t_p + 6)] = True
                t_p += dur + int(rng.integers(90, 150))
        else:
            force = np.zeros((a.horizon + 75, 3), dtype=np.float64)
            bodies = ['thoracic1'] * len(force)
            ep_sc = float(rng.uniform(0.60, 1.05))
            n_p = int(rng.choice((1, 2, 3, 5)))
            hz = 360 if n_p == 1 else (620 if n_p <= 3 else 1050)
            t_p = int(rng.integers(12, 28))
            for _ in range(n_p):
                bname = str(rng.choice(('humerus_r', 'humerus_l', 'thoracic1')))
                ang = float(rng.uniform(-math.pi, math.pi))
                dur = int(rng.integers(5, 41))
                strength = float(rng.uniform(35.0, 180.0)) * ep_sc
                if t_p + dur <= a.horizon:
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                    bodies[t_p:t_p + dur] = [bname] * dur
                    ftrig[t_p:min(len(ftrig), t_p + 6)] = True
                t_p += dur + int(rng.integers(95, 175))

        if off > 0:
            force = np.vstack((force[off:], np.zeros((off, 3), dtype=np.float64)))
            bodies = bodies[off:] + ['thoracic1'] * off

        rimp, arrest, boh = _schedule_aux_v3(force, bodies)
        recent_imp_sched[i] = torch.from_numpy(rimp).to(dev)
        arrest_mask_sched[i] = torch.from_numpy(arrest).to(dev)
        body_oh_sched[i] = torch.from_numpy(boh).to(dev)
        force_trig_sched[i] = torch.from_numpy(ftrig).to(dev)
        next_horizons[i] = int(hz)
        bids = np.asarray([body_id[b] for b in bodies], dtype=np.int64)
        return torch.from_numpy(force).to(dev, dtype=torch.float32), torch.from_numpy(bids).to(dev)

    f_list, b_list = zip(*[make_world_schedule(i) for i in range(n)])
    f0, b0 = torch.stack(f_list), torch.stack(b_list)
    commands = torch.as_tensor(cmd_vec, device=dev, dtype=torch.float32).unsqueeze(0).expand(n, -1).contiguous()
    backend_holder = [None]

    def schedules(indices):
        idx_l = indices.tolist()
        fs, bs = [], []
        for i in idx_l:
            fi, bi = make_world_schedule(i)
            fs.append(fi)
            bs.append(bi)
        if backend_holder[0] is not None:
            backend_holder[0].horizons[indices] = torch.as_tensor(next_horizons[idx_l], device=dev, dtype=torch.int64)
        return torch.stack(fs), torch.stack(bs)

    def choose_templates(indices):
        return torch.as_tensor([world_tpl[i] for i in indices.tolist()], device=dev, dtype=torch.int64)

    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=key_ids, pelvis=helper.root, upper=helper.upper,
        floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=commands,
        horizons=torch.tensor(next_horizons.copy(), device=dev, dtype=torch.int64),
        choose_templates=choose_templates,
        force=f0, force_body=b0, choose_schedules=schedules,
        use_cuda_graph=bool(cuda and a.cloud_unthrottled),
        pacer=GentleGpuPacer(torch, wp, enabled=(cuda and not a.cloud_unthrottled), pause_ms=a.pause_ms, substep_pause_ms=a.substep_pause_ms),
        substep_chunk=5,
    )
    backend_holder[0] = backend

    qpos_live = wp.to_torch(wd.qpos)
    qvel_live = wp.to_torch(wd.qvel)
    actlen_live = wp.to_torch(wd.actuator_length)
    actvel_live = wp.to_torch(wd.actuator_velocity)
    xpos_live = wp.to_torch(wd.xpos)
    floor_z = float(first.geom_xpos[model.geom('floor').id, 2])
    toes_r_id, calcn_r_id = body_id['toes_r'], body_id['calcn_r']
    toes_l_id, calcn_l_id = body_id['toes_l'], body_id['calcn_l']

    prev_toes_r = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_toes_l = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_dist_cap = torch.zeros((n,), device=dev, dtype=torch.float32)
    prev_stance = torch.ones((n, 2), device=dev, dtype=torch.bool)
    stud_mem = torch.zeros((n, 379), device=dev, dtype=torch.float32)
    stud_g_state = torch.zeros((n, GATE_STATE_DIM), device=dev, dtype=torch.float32)
    prev_eff_gate = torch.zeros((n,), device=dev, dtype=torch.float32)
    since_pulse_ticks = torch.full((n,), 999.0, device=dev, dtype=torch.float32)
    had_gate_open = torch.zeros((n,), device=dev, dtype=torch.bool)
    handed_back = torch.zeros((n,), device=dev, dtype=torch.bool)
    ever_handed_back = torch.zeros((n,), device=dev, dtype=torch.bool)

    def _get_foot_clr4():
        return torch.stack((
            xpos_live[:, toes_r_id, 2] - floor_z,
            xpos_live[:, calcn_r_id, 2] - floor_z,
            xpos_live[:, toes_l_id, 2] - floor_z,
            xpos_live[:, calcn_l_id, 2] - floor_z,
        ), dim=-1)

    def _raw2314(raw):
        t_clamp = backend.ticks.clamp_max(backend.force.shape[1] - 1)
        frc = backend.force[backend.rows, t_clamp]
        imp = recent_imp_sched[backend.rows, t_clamp]
        boh = body_oh_sched[backend.rows, t_clamp]
        return torch.cat((raw, frc, imp, boh), dim=1)

    def _reset_local(idx):
        teacher_ctrl.reset_worlds(idx)
        stud_mem[idx] = 0.0
        stud_g_state[idx] = 0.0
        prev_eff_gate[idx] = 0.0
        since_pulse_ticks[idx] = 999.0
        had_gate_open[idx] = False
        handed_back[idx] = False
        ever_handed_back[idx] = False
        prev_toes_r[idx] = xpos_live[idx, toes_r_id]
        prev_toes_l[idx] = xpos_live[idx, toes_l_id]
        prev_stance[idx] = True
        rp_cap = backend.mechanics['com'][idx, :2] + backend.mechanics['com_velocity'][idx, :2] / 3.132
        rsup_r = 0.5 * (xpos_live[idx, toes_r_id, :2] + xpos_live[idx, calcn_r_id, :2])
        rsup_l = 0.5 * (xpos_live[idx, toes_l_id, :2] + xpos_live[idx, calcn_l_id, :2])
        prev_dist_cap[idx] = torch.minimum(
            torch.linalg.vector_norm(rp_cap - rsup_r, dim=1),
            torch.linalg.vector_norm(rp_cap - rsup_l, dim=1),
        )

    all_idx = torch.arange(n, device=dev, dtype=torch.int64)
    backend.needs_reset.fill_(True)
    raw_cur = backend.reset(all_idx)
    _reset_local(all_idx)

    (a.out / 'config.json').write_text(json.dumps(dict({k: str(v) for k, v in vars(a).items()}, versions=versions), indent=2))
    log = (a.out / 'metrics.jsonl').open('a')
    roll_steps = a.steps
    total_steps = 0

    try:
        # =====================================================================
        # PHASE 1: ONLINE DAGGER DISTILLATION (r5 teacher -> FlyWire student)
        # =====================================================================
        best_dagger_path = a.out / 'student-dagger-best.pt'
        final_dagger_path = a.out / 'student-dagger-final.pt'
        d_it = 0

        if a.dagger_seconds > 0 and not a.upgrade_s12:
            dagger_ring = DaggerReplayRing(a.dagger_ring_size, dev)
            trainable_params = [prm for prm in student.parameters() if prm.requires_grad]
            d_opt = torch.optim.AdamW(trainable_params, lr=a.dagger_lr, weight_decay=1e-4)
            best_dagger_rate = -1.0
            d_start = time.monotonic()
            while time.monotonic() - d_start < a.dagger_seconds and not (a.out / 'STOP').exists():
                t0 = time.monotonic()
                frac = min(1.0, (time.monotonic() - d_start) / max(1.0, a.dagger_seconds))
                beta_start = 0.70 if a.resume_student is not None else 0.85
                cur_beta[0] = max(0.05, beta_start - (beta_start - 0.05) * min(1.0, frac / 0.70))
                lr_cur = a.dagger_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                for pg in d_opt.param_groups:
                    pg['lr'] = lr_cur

                student.eval()
                calm_gates, rec_gates = [], []
                win_d = {c: [0, 0] for c in ('all', 'mixed', 'heavy', 'back', 'lateral', 'wind', 'rsi_dance_ma')}
                for _ in range(roll_steps):
                    raw2314 = _raw2314(raw_cur)
                    jm = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                    fc4_cur = _get_foot_clr4()
                    ftrig_t = force_trig_sched[backend.rows, backend.ticks.clamp_max(force_trig_sched.shape[1] - 1)]

                    t_res = teacher_ctrl.step_batch(
                        raw2314, qpos_live, qvel_live, actlen_live, actvel_live, jm, fc4_cur,
                        sample_dist=False, force_trigger=ftrig_t,
                    )
                    targ_700 = t_res['actions']
                    t_in_rec = t_res['in_rec']

                    with torch.no_grad():
                        x_norm = student.normalize(raw_cur)
                        d_feat, next_mem = causal_delta_step(x_norm, stud_mem)
                        stud_mem.copy_(next_mem)
                        trig_p, clean_p = compute_proprio_gate_signals(raw_cur, x_norm, d_feat)
                        rec_gate, next_g = step_proprio_hysteresis(stud_g_state, trig_p, clean_p, latch=latch_rec)
                        stud_g_state.copy_(next_g)
                        _, s_act_700, rg_1d = _student_forward_700_pre(student, x_norm, d_feat, rec_gate)

                    is_calm_mask = torch.as_tensor([k == 'calm' for k in world_kind], device=dev, dtype=torch.bool)
                    gate_train = torch.maximum(rg_1d, t_in_rec.float())
                    is_rec_mask = gate_train > 0.05
                    if bool(is_calm_mask.any()):
                        calm_gates.append(float(rg_1d[is_calm_mask].mean()))
                    if bool(is_rec_mask.any()):
                        rec_gates.append(float(rg_1d[is_rec_mask].mean()))

                    idx_tr = torch.nonzero(is_rec_mask, as_tuple=False).flatten()
                    if len(idx_tr):
                        w_tr = torch.where(t_in_rec[idx_tr] & (rg_1d[idx_tr] > 0.05), torch.full_like(rg_1d[idx_tr], 2.0), torch.full_like(rg_1d[idx_tr], 1.2))
                        dagger_ring.add_batch(x_norm[idx_tr], d_feat[idx_tr], targ_700[idx_tr], w_tr, gate_train[idx_tr])

                    use_t = torch.as_tensor(world_use_teacher, device=dev, dtype=torch.bool).unsqueeze(-1)
                    exec_700 = torch.where(use_t, targ_700, s_act_700).clamp(-1.0, 1.0)
                    obs_next, _, term, trunc = backend.step(exec_700)
                    total_steps += n

                    done_idx = torch.nonzero(term | trunc, as_tuple=False).flatten()
                    if len(done_idx):
                        for i_d in done_idx.tolist():
                            if not world_use_teacher[i_d]:
                                kd = world_kind[i_d]
                                surv = int(not bool(term[i_d]))
                                win_d['all'][0] += 1; win_d['all'][1] += surv
                                if kd in win_d:
                                    win_d[kd][0] += 1; win_d[kd][1] += surv
                        raw_cur = backend.reset(done_idx)
                        if len(done_idx) != n:
                            raw_cur = backend.observation
                        _reset_local(done_idx)
                    else:
                        raw_cur = obs_next

                collect_s = max(1e-3, time.monotonic() - t0)

                # Supervised DAgger minibatch updates strictly on active recovery/RSI frames
                student.train()
                loss_sum, rmse_sum, d_cnt = 0.0, 0.0, 0
                if dagger_ring.size >= max(256, a.dagger_batch // 4):
                    for _ in range(a.dagger_updates):
                        xb, db, yb, wb, gb = dagger_ring.sample(a.dagger_batch)
                        pre_700, pred_700, _ = _student_forward_700_pre(student, xb, db, gb.unsqueeze(-1))
                        err_act = (pred_700 - yb).square().mean(dim=-1)
                        err_exc = (torch.sigmoid(5.0 * (pred_700 - 0.5)) - torch.sigmoid(5.0 * (yb - 0.5))).square().mean(dim=-1)
                        pre_targ = torch.atanh((yb * 0.98).clamp(-0.98, 0.98))
                        err_pre = F.smooth_l1_loss(pre_700, pre_targ, reduction='none').mean(dim=-1)
                        loss = ((err_act + 0.5 * err_exc + 0.05 * err_pre) * wb).mean()
                        d_opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        d_opt.step()
                        loss_sum += float(loss.detach())
                        rmse_sum += float(err_act.detach().mean().sqrt())
                        d_cnt += 1

                if heartbeat is not None:
                    heartbeat.beat()
                d_it += 1

                def _dr(k):
                    tot, su = win_d.get(k, (0, 0))
                    return round(su / tot, 4) if tot > 0 else None

                row = dict(
                    phase='dagger',
                    iteration=d_it,
                    steps=total_steps,
                    beta=round(cur_beta[0], 3),
                    lr=round(lr_cur, 6),
                    decisions_per_s=round((roll_steps * n) / collect_s, 1),
                    bc_loss=round(loss_sum / max(1, d_cnt), 5),
                    bc_rmse=round(rmse_sum / max(1, d_cnt), 5),
                    calm_gate_mean=round(float(np.mean(calm_gates)) if calm_gates else 0.0, 5),
                    rec_gate_mean=round(float(np.mean(rec_gates)) if rec_gates else 0.0, 4),
                    student_all_rate=_dr('all'),
                    student_mixed_rate=_dr('mixed'),
                    student_heavy_rate=_dr('heavy'),
                    student_back_rate=_dr('back'),
                    student_lateral_rate=_dr('lateral'),
                    student_wind_rate=_dr('wind'),
                    student_rsi_rate=_dr('rsi_dance_ma'),
                    ring_size=dagger_ring.size,
                    wall=round(time.monotonic() - started, 1),
                )
                if cuda:
                    free_b, tot_b = torch.cuda.mem_get_info()
                    row['vram_gb'] = round((tot_b - free_b) / 1e9, 2)
                log.write(json.dumps(row) + '\n'); log.flush()
                print(json.dumps(row), flush=True)

                s_all = row['student_all_rate']
                if cur_beta[0] <= 0.25 and s_all is not None and win_d['all'][0] >= 40 and s_all > best_dagger_rate:
                    best_dagger_rate = s_all
                    save_stage4_checkpoint(student, best_dagger_path, phase='dagger', iteration=d_it, steps=total_steps)
                if d_it % 25 == 0:
                    save_stage4_checkpoint(student, a.out / f'student-dagger-{d_it:04d}.pt', phase='dagger', iteration=d_it, steps=total_steps)

            save_stage4_checkpoint(student, final_dagger_path, phase='dagger', iteration=d_it, steps=total_steps)
            del dagger_ring
            torch.cuda.empty_cache()

        # =====================================================================
        # PHASE 1b: REPLAY-BUFFERED SETTLE-DAGGER (crisis s4c + settle skill-v3)
        # =====================================================================
        settle_dagger_path = a.out / 'student-settle-dagger.pt'
        if a.settle_dagger_seconds > 0 and a.resume_student is not None and not (a.out / 'STOP').exists():
            s4c_anchor = load_graph_student(a.resume_student, arithmetic=('dense' if cuda else 'sparse')).to(dev).eval()
            for prm in s4c_anchor.parameters():
                prm.requires_grad_(False)
            sd_params = [
                prm for name, prm in student.named_parameters()
                if name.startswith(('core.s4_basis.', 'core.s4_proposer.', 'core.recovery_decoder_700.'))
            ]
            for name, prm in student.named_parameters():
                prm.requires_grad_(name.startswith(('core.s4_basis.', 'core.s4_proposer.', 'core.recovery_decoder_700.')))
            sd_opt = torch.optim.AdamW(sd_params, lr=a.settle_dagger_lr, weight_decay=1e-4)
            sd_ring = DaggerReplayRing(a.dagger_ring_size, dev)

            orig_mix_names, orig_mix_probs = list(mix_names), np.asarray(mix_probs, dtype=np.float64).copy()
            sd_mix_names, sd_mix_probs = parse_mix_gated('calm:0.15,handoff:0.20,lateral:0.15,back:0.15,heavy:0.15,mixed:0.15,wind:0.05')
            mix_names[:] = sd_mix_names
            mix_probs = sd_mix_probs
            cur_beta[0] = 0.0
            world_use_teacher[:] = False
            f_list, b_list = zip(*[make_world_schedule(i) for i in range(n)])
            backend.force.copy_(torch.stack(f_list))
            backend.force_body.copy_(torch.stack(b_list))
            backend.needs_reset.fill_(True)
            raw_cur = backend.reset(all_idx)
            _reset_local(all_idx)

            sd_it = 0
            sd_start = time.monotonic()
            while time.monotonic() - sd_start < a.settle_dagger_seconds and not (a.out / 'STOP').exists():
                t0 = time.monotonic()
                frac_sd = min(1.0, (time.monotonic() - sd_start) / max(1.0, a.settle_dagger_seconds))
                beta_sd = max(0.0, 0.50 * (1.0 - min(1.0, frac_sd / 0.60)))
                lr_sd = a.settle_dagger_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac_sd)))
                for pg in sd_opt.param_groups:
                    pg['lr'] = lr_sd

                student.eval()
                win_sd = {c: [0, 0] for c in ('all', 'mixed', 'heavy', 'back', 'lateral', 'wind')}
                win_hb_sd = [0, 0]
                pc_gates_sd = []
                n_crisis_add, n_settle_add = 0, 0

                for _ in range(roll_steps):
                    with torch.no_grad():
                        x_norm = student.normalize(raw_cur)
                        d_feat, next_mem = causal_delta_step(x_norm, stud_mem)
                        stud_mem.copy_(next_mem)
                        trig_p, clean_p = compute_proprio_gate_signals(raw_cur, x_norm, d_feat)
                        rec_gate, next_g = step_proprio_hysteresis(stud_g_state, trig_p, clean_p, latch=latch_rec)
                        stud_g_state.copy_(next_g)
                        sk_gate = rec_gate[:, 0]

                        _, stud_act, _ = _student_forward_700_pre(student, x_norm, d_feat, rec_gate)
                        _, anch_exec, _ = _student_forward_700_pre(s4c_anchor, x_norm, d_feat, rec_gate)
                        _, anch_full, _ = _student_forward_700_pre(s4c_anchor, x_norm, d_feat, torch.ones_like(rec_gate))
                        _, base_act, _ = _student_forward_700_pre(student, x_norm, d_feat, torch.zeros_like(rec_gate))

                    up_r = backend.mechanics['upright']
                    pz = backend.mechanics['pelvis_height']
                    v_com = backend.mechanics['com_velocity']
                    hn = torch.hypot(raw_cur[:, 1], raw_cur[:, 3]).clamp_min(1e-6)
                    c_h, s_h = raw_cur[:, 1] / hn, raw_cur[:, 3] / hn
                    v_fwd = c_h * v_com[:, 0] + s_h * v_com[:, 1]
                    v_lat = -s_h * v_com[:, 0] + c_h * v_com[:, 1]
                    dv_xy_100 = torch.hypot(d_feat[:, 189 + 86], d_feat[:, 189 + 87])

                    t_c = backend.ticks.clamp(0, arrest_mask_sched.shape[1] - 1)
                    in_arrest = arrest_mask_sched[backend.rows, t_c] > 0.5
                    frc_now = backend.force[backend.rows, t_c].norm(dim=-1) > 0.5
                    since_pulse_ticks = torch.where(frc_now, torch.zeros_like(since_pulse_ticks), (since_pulse_ticks + 1.0).clamp_max(999.0))
                    in_crisis = in_arrest | (since_pulse_ticks < 45.0) | (up_r < 0.945) | (v_fwd < 0.48) | (v_lat.abs() > 0.65) | (c_h < 0.88) | (pz < 0.83) | (dv_xy_100 > 8.2)

                    cr_mask = in_crisis & (sk_gate > 0.15)
                    st_active_mask = (~in_crisis) & (sk_gate > 0.10)
                    ch_mask = (~in_crisis) & (sk_gate <= 0.10) & torch.tensor(
                        [k in ('calm', 'handoff') for k in world_kind], device=dev, dtype=torch.bool
                    )
                    if bool(ch_mask.any()):
                        ch_idx = torch.nonzero(ch_mask, as_tuple=False).flatten()
                        cap_n = min(len(ch_idx), max(16, int(cr_mask.sum()) // 3 + 16))
                        perm_ch = ch_idx[torch.randperm(len(ch_idx), device=dev)[:cap_n]]
                        ch_sub = torch.zeros_like(ch_mask)
                        ch_sub[perm_ch] = True
                        st_mask = st_active_mask | ch_sub
                    else:
                        st_mask = st_active_mask

                    if bool(cr_mask.any()):
                        n_c = int(cr_mask.sum())
                        n_crisis_add += n_c
                        sd_ring.add_batch(
                            x_norm[cr_mask], d_feat[cr_mask], anch_full[cr_mask],
                            torch.full((n_c,), 2.5, device=dev), torch.ones((n_c,), device=dev),
                        )
                    if bool(st_mask.any()):
                        n_s = int(st_mask.sum())
                        n_settle_add += n_s
                        sd_ring.add_batch(
                            x_norm[st_mask], d_feat[st_mask], base_act[st_mask],
                            torch.full((n_s,), 2.2, device=dev), torch.ones((n_s,), device=dev),
                        )

                    use_anc = in_crisis & (torch.rand((n,), device=dev) < beta_sd)
                    exec_act = torch.where(use_anc.unsqueeze(-1), anch_exec, stud_act)
                    obs_next, _, term, trunc = backend.step(exec_act)

                    had_gate_open |= (sk_gate > 0.5)
                    reopened = handed_back & (sk_gate > 0.5)
                    handed_back = handed_back & (~reopened)
                    just_closed = had_gate_open & (~handed_back) & (sk_gate < 0.02) & (~term)
                    handed_back |= just_closed
                    if bool((since_pulse_ticks >= 60.0).any()):
                        pc_gates_sd.append(float(sk_gate[since_pulse_ticks >= 60.0].mean()))

                    total_steps += n
                    done_idx = torch.nonzero(term | trunc, as_tuple=False).flatten()
                    if len(done_idx):
                        for i_d in done_idx.tolist():
                            kd = world_kind[i_d]
                            surv = int(not bool(term[i_d]))
                            win_sd['all'][0] += 1; win_sd['all'][1] += surv
                            if bool(had_gate_open[i_d]):
                                win_hb_sd[0] += 1
                                if surv and bool(handed_back[i_d]):
                                    win_hb_sd[1] += 1
                            if kd in win_sd:
                                win_sd[kd][0] += 1; win_sd[kd][1] += surv
                        raw_cur = backend.reset(done_idx)
                        if len(done_idx) != n:
                            raw_cur = backend.observation
                        _reset_local(done_idx)
                    else:
                        raw_cur = obs_next

                collect_s = max(1e-3, time.monotonic() - t0)
                sd_loss_acc = 0.0
                if sd_ring.size >= a.dagger_batch:
                    student.train()
                    g_ones = torch.ones((a.dagger_batch, 1), device=dev, dtype=torch.float32)
                    for _ in range(a.dagger_updates):
                        xb, db, tb, wb, _ = sd_ring.sample(a.dagger_batch)
                        _, pred_700, _ = _student_forward_700_pre(student, xb, db, g_ones)
                        loss = ((pred_700 - tb).square().mean(dim=-1) * wb).mean()
                        sd_opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(sd_params, 1.0)
                        sd_opt.step()
                        sd_loss_acc += float(loss.detach())
                sd_it += 1
                def _wsd(k):
                    tot, su = win_sd.get(k, (0, 0))
                    return round(su / tot, 4) if tot > 0 else None
                row = dict(
                    phase='settle_dagger',
                    iteration=sd_it,
                    steps=total_steps,
                    decisions_per_s=round((roll_steps * n) / collect_s, 1),
                    loss=round(sd_loss_acc / max(1, a.dagger_updates), 5),
                    beta_sd=round(beta_sd, 3),
                    crisis_frac=round(n_crisis_add / max(1, n_crisis_add + n_settle_add), 3),
                    post_crisis_gate=round(float(np.mean(pc_gates_sd)), 4) if pc_gates_sd else None,
                    handback_rate=round(win_hb_sd[1] / win_hb_sd[0], 4) if win_hb_sd[0] > 0 else None,
                    student_all_rate=_wsd('all'),
                    student_mixed_rate=_wsd('mixed'),
                    student_heavy_rate=_wsd('heavy'),
                    student_back_rate=_wsd('back'),
                    student_lateral_rate=_wsd('lateral'),
                    wall=round(time.monotonic() - started, 1),
                )
                log.write(json.dumps(row) + '\n'); log.flush()
                print(json.dumps(row), flush=True)

            save_stage4_checkpoint(student, settle_dagger_path, phase='settle_dagger', iteration=sd_it, steps=total_steps)
            mix_names[:] = orig_mix_names
            mix_probs = orig_mix_probs
            del sd_ring, s4c_anchor
            torch.cuda.empty_cache()

        # =====================================================================
        # PHASE 2: ON-POLICY PURE PROPRIOCEPTIVE FLYWIRE RL + DANCE/MA AMP
        # =====================================================================
        if a.rl_seconds > 0 and not (a.out / 'STOP').exists():
            if settle_dagger_path.exists():
                init_rl = settle_dagger_path
            elif best_dagger_path.exists() or final_dagger_path.exists():
                init_rl = best_dagger_path if best_dagger_path.exists() else final_dagger_path
                ck_d = torch.load(init_rl, map_location='cpu', weights_only=False)
                student.load_state_dict(ck_d['learner']['state_dict'], strict=False)
                print(f'Phase 2 RL initialized from {init_rl.name} (it={ck_d.get("iteration")})', flush=True)
            elif a.resume_student is not None and Path(a.resume_student).exists():
                init_rl = Path(a.resume_student)
            else:
                init_rl = a.base_ckpt

            anchor_src = init_rl if init_rl.exists() else a.base_ckpt
            anchor = load_graph_student(anchor_src, arithmetic=('dense' if cuda else 'sparse')).to(dev).eval()
            for prm in anchor.parameters():
                prm.requires_grad_(False)

            # Switch all worlds to pure student execution & drop calm to 0 (Base weights already frozen!)
            cur_beta[0] = 0.0
            world_use_teacher[:] = False
            mix_probs_rl = np.asarray([0.0 if m == 'calm' else p for m, p in zip(mix_names, mix_probs)], dtype=np.float64)
            mix_probs_rl /= mix_probs_rl.sum()
            mix_probs = mix_probs_rl

            # Reset all worlds on pure student mix
            f_list, b_list = zip(*[make_world_schedule(i) for i in range(n)])
            backend.force.copy_(torch.stack(f_list))
            backend.force_body.copy_(torch.stack(b_list))
            backend.needs_reset.fill_(True)
            raw_cur = backend.reset(all_idx)
            _reset_local(all_idx)

            critic = LatticeValueNet(OBS_DIM).to(dev)
            c_norm = RunningObsNorm(OBS_DIM).to(dev)
            if 'critic_state_dict' in t_ck and 'obs_norm_state_dict' in t_ck:
                critic.load_state_dict(t_ck['critic_state_dict'])
                c_norm.load_state_dict(t_ck['obs_norm_state_dict'])
            c_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)

            # Freeze 64-D->700 FlyWire decoder manifold learned in DAgger; optimize proposer (+ alpha_head for s12) via low-variance PPO
            is_s12 = (getattr(student.core, 'skill_version', 11) == 12 and student.core.s4_alpha_head is not None)
            if is_s12:
                for name, prm in student.named_parameters():
                    prm.requires_grad_(name.startswith(('core.s4_proposer.', 'core.s4_alpha_head.')))
                prop_params = [p for nm, p in student.named_parameters() if p.requires_grad and nm.startswith('core.s4_proposer.')]
                alpha_params = [p for nm, p in student.named_parameters() if p.requires_grad and nm.startswith('core.s4_alpha_head.')]
                p_opt = torch.optim.AdamW(
                    [
                        {'params': prop_params, 'lr': a.rl_lr, 'base_lr': a.rl_lr},
                        {'params': alpha_params, 'lr': a.rl_lr * a.rl_alpha_lr_mult, 'base_lr': a.rl_lr * a.rl_alpha_lr_mult},
                    ],
                    weight_decay=1e-4,
                )
            else:
                for name, prm in student.named_parameters():
                    prm.requires_grad_(name.startswith('core.s4_proposer.'))
                prop_params = [p for p in student.parameters() if p.requires_grad]
                p_opt = torch.optim.AdamW([{'params': prop_params, 'lr': a.rl_lr, 'base_lr': a.rl_lr}], weight_decay=1e-4)
            trainable_params = [prm for prm in student.parameters() if prm.requires_grad]
            s4_dim = int(student.core.s4_skill_dim)
            act_dim = s4_dim + 1 if is_s12 else s4_dim
            if is_s12:
                std_vec = torch.cat((
                    torch.full((s4_dim,), a.rl_sigma, device=dev, dtype=torch.float32),
                    torch.full((1,), a.rl_alpha_sigma, device=dev, dtype=torch.float32),
                ))
            else:
                std_vec = torch.full((s4_dim,), a.rl_sigma, device=dev, dtype=torch.float32)

            # Pre-allocate rollout buffers in GPU RAM
            raw_n_buf = torch.empty((roll_steps, n, 2304), device=dev, dtype=torch.float16)
            dfeat_buf = torch.empty((roll_steps, n, TEMPORAL_DIM), device=dev, dtype=torch.float16)
            c_obs_buf = torch.empty((roll_steps, n, OBS_DIM), device=dev, dtype=torch.float32)
            z_buf = torch.empty((roll_steps, n, act_dim), device=dev, dtype=torch.float32)
            lp_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
            outer_gate_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
            gate_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
            val_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
            nval_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
            rew_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
            crisis_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.bool)
            term_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.bool)
            trunc_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.bool)

            amp_stats = dict(amp_loss=0.0, amp_d_real=0.0, amp_d_fake=0.0)
            win_rl = {c: [0, 0] for c in ('all', 'mixed', 'heavy', 'back', 'lateral', 'rsi_dance_ma')}
            win_hb = [0, 0]
            best_rl_score = -1.0
            rl_lr_mult, rl_reverted = 1.0, 0
            rl_start = time.monotonic()
            rl_it = 0

            while time.monotonic() - rl_start < a.rl_seconds and not (a.out / 'STOP').exists():
                t0 = time.monotonic()
                amp_vals, gate_vals, post_crisis_gates, knee_vals, lift_vals = [], [], [], [], []
                pc_up_vals, pc_hdf_vals, pc_ub_vals, pc_pz_vals, pc_calm_vals = [], [], [], [], []
                student.eval()
                critic.eval()
                amp_disc.eval()
                walk_amp_disc.eval()

                for t in range(roll_steps):
                    raw2314 = _raw2314(raw_cur)
                    with torch.no_grad():
                        x_norm = student.normalize(raw_cur)
                        d_feat, next_mem = causal_delta_step(x_norm, stud_mem)
                        stud_mem.copy_(next_mem)
                        trig_p, clean_p = compute_proprio_gate_signals(raw_cur, x_norm, d_feat)
                        outer_gate, next_g = step_proprio_hysteresis(stud_g_state, trig_p, clean_p, latch=latch_rec)
                        stud_g_state.copy_(next_g)
                        outer_g = outer_gate[:, 0]

                        # FlyWire skill-space (+ alpha gate for s12) exploration on active hysteresis frames
                        z_mu = student.core.s4_latent_mean(x_norm, d_feat)
                        std_batch = std_vec.unsqueeze(0)
                        if is_s12:
                            a_mu = student.core.s4_alpha_logit(x_norm, d_feat)
                            mu_act = torch.cat((z_mu, a_mu), dim=-1)
                            act_draw = torch.where(
                                outer_g.unsqueeze(-1) > 0.20,
                                mu_act + std_batch * torch.randn_like(mu_act),
                                mu_act,
                            )
                            z_draw = act_draw[:, :s4_dim]
                            a_draw = act_draw[:, s4_dim:]
                            eff_gate_col = torch.where(outer_gate > 0.0, outer_gate * torch.sigmoid(a_draw), outer_gate)
                            sk_gate = eff_gate_col[:, 0]
                            lp = torch.distributions.Normal(mu_act, std_batch).log_prob(act_draw).sum(-1)
                            _, act_700, _ = _student_forward_700_pre(student, x_norm, d_feat, eff_gate_col, skill_override=z_draw)
                        else:
                            act_draw = torch.where(
                                outer_g.unsqueeze(-1) > 0.20,
                                z_mu + std_batch * torch.randn_like(z_mu),
                                z_mu,
                            )
                            sk_gate = outer_g
                            lp = torch.distributions.Normal(z_mu, std_batch).log_prob(act_draw).sum(-1)
                            _, act_700, _ = _student_forward_700_pre(student, x_norm, d_feat, outer_gate, skill_override=act_draw)

                        fc4_cur = _get_foot_clr4()
                        q_ind_c = qpos_live[:, teacher_ctrl.indep_q_t].float()
                        a37_cur = torch.zeros((n, 37), device=dev, dtype=torch.float32)
                        obs163, _, _ = compute_hier_obs(
                            raw2314, qpos_live, qvel_live, teacher_ctrl.indep_q_t, teacher_ctrl.indep_d_t,
                            teacher_ctrl.q_def_t, teacher_ctrl.half_rng_t, fc4_cur, a37_cur,
                            teacher_ctrl.vel_cmd_fix.unsqueeze(0).expand(n, -1), torch.ones((n,), device=dev),
                        )
                        c_norm.update(obs163)
                        n_c_obs = c_norm(obs163)
                        v = critic(n_c_obs)

                    obs_next, _, term, trunc = backend.step(act_700)
                    ctrl_700 = backend.controls
                    up_r = backend.mechanics['upright']
                    pz = backend.mechanics['pelvis_height']
                    v_com = backend.mechanics['com_velocity']
                    p_cap = backend.mechanics['com'][:, :2] + v_com[:, :2] / 3.132

                    nxt2314 = _raw2314(obs_next)
                    fc4_nxt = _get_foot_clr4()
                    with torch.no_grad():
                        nxt_obs163, _, _ = compute_hier_obs(
                            nxt2314, qpos_live, qvel_live, teacher_ctrl.indep_q_t, teacher_ctrl.indep_d_t,
                            teacher_ctrl.q_def_t, teacher_ctrl.half_rng_t, fc4_nxt, a37_cur,
                            teacher_ctrl.vel_cmd_fix.unsqueeze(0).expand(n, -1), torch.ones((n,), device=dev),
                        )
                        nval = critic(c_norm(nxt_obs163))
                    phi_c = obs163[:, :AMP_FEAT_DIM]
                    phi_n = nxt_obs163[:, :AMP_FEAT_DIM]
                    t_c = (backend.ticks - 1).clamp(0, arrest_mask_sched.shape[1] - 1)
                    in_arrest = arrest_mask_sched[backend.rows, t_c] > 0.5
                    frc_now = backend.force[backend.rows, t_c].norm(dim=-1) > 25.0
                    since_pulse_ticks = torch.where(frc_now, torch.zeros_like(since_pulse_ticks), (since_pulse_ticks + 1.0).clamp_max(999.0))
                    hn = torch.hypot(obs_next[:, 1], obs_next[:, 3]).clamp_min(1e-6)
                    c_h, s_h = obs_next[:, 1] / hn, obs_next[:, 3] / hn
                    v_fwd = c_h * v_com[:, 0] + s_h * v_com[:, 1]
                    v_lat = -s_h * v_com[:, 0] + c_h * v_com[:, 1]
                    yaw_ang2 = torch.atan2(s_h, c_h).square()
                    in_crisis = in_arrest | (since_pulse_ticks < 60.0)
                    in_settle = (~in_crisis) & (outer_g > 0.05)

                    cr_alive = (sk_gate > 0.05) & in_crisis & (~term) & (~trunc)
                    st_alive = (sk_gate > 0.05) & (~in_crisis) & (~term) & (~trunc)
                    if bool(cr_alive.any()):
                        amp_ring.add_batch(phi_c[cr_alive], phi_n[cr_alive])
                    if bool(st_alive.any()):
                        walk_amp_ring.add_batch(phi_c[st_alive], phi_n[st_alive])
                    r_amp = amp_disc.style_reward(phi_c, phi_n)
                    r_walk_amp = walk_amp_disc.style_reward(phi_c, phi_n)
                    amp_vals.append(float(r_amp[sk_gate > 0.05].mean()) if bool((sk_gate > 0.05).any()) else 0.5)
                    gate_vals.append(float(sk_gate.mean()))

                    cur_tr, cur_tl = xpos_live[:, toes_r_id], xpos_live[:, toes_l_id]
                    cur_cr, cur_cl = xpos_live[:, calcn_r_id], xpos_live[:, calcn_l_id]
                    sup_r = 0.5 * (cur_tr[:, :2] + cur_cr[:, :2])
                    sup_l = 0.5 * (cur_tl[:, :2] + cur_cl[:, :2])
                    d_cap_r = torch.linalg.vector_norm(p_cap - sup_r, dim=1)
                    d_cap_l = torch.linalg.vector_norm(p_cap - sup_l, dim=1)
                    cur_dist_cap = torch.where(
                        prev_stance[:, 0] & (~prev_stance[:, 1]), d_cap_r,
                        torch.where(prev_stance[:, 1] & (~prev_stance[:, 0]), d_cap_l, torch.minimum(d_cap_r, d_cap_l)),
                    )

                    hr_toe, hl_toe = cur_tr[:, 2] - floor_z, cur_tl[:, 2] - floor_z
                    r_st = torch.minimum(hr_toe, cur_cr[:, 2] - floor_z) < 0.038
                    l_st = torch.minimum(hl_toe, cur_cl[:, 2] - floor_z) < 0.038
                    vr_xy = (cur_tr[:, :2] - prev_toes_r[:, :2]) * 50.0
                    vl_xy = (cur_tl[:, :2] - prev_toes_l[:, :2]) * 50.0
                    vr_spd = torch.linalg.vector_norm(vr_xy, dim=1)
                    vl_spd = torch.linalg.vector_norm(vl_xy, dim=1)

                    drag_pen = -0.35 * (r_st.float() * vr_spd + l_st.float() * vl_spd).clamp(0.0, 2.5)
                    u_to_cap_l = (p_cap - cur_tl[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tl[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
                    u_to_cap_r = (p_cap - cur_tr[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tr[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
                    vl_fwd = c_h * (vl_xy[:, 0] - v_com[:, 0]) + s_h * (vl_xy[:, 1] - v_com[:, 1])
                    vr_fwd = c_h * (vr_xy[:, 0] - v_com[:, 0]) + s_h * (vr_xy[:, 1] - v_com[:, 1])
                    clr_l = ((hl_toe - 0.035) / 0.065).clamp(0.0, 1.0) * ((0.34 - hl_toe) / 0.14).clamp(0.0, 1.0)
                    clr_r = ((hr_toe - 0.035) / 0.065).clamp(0.0, 1.0) * ((0.34 - hr_toe) / 0.14).clamp(0.0, 1.0)
                    high_kick_pen = -0.50 * ((hl_toe - 0.30).clamp_min(0.0) + (hr_toe - 0.30).clamp_min(0.0))

                    sw_cap = torch.maximum(
                        (r_st & (~l_st) & (d_cap_r > 0.16)).float() * clr_l * (vl_xy * u_to_cap_l).sum(dim=1).clamp(0.0, 2.8),
                        (l_st & (~r_st) & (d_cap_l > 0.16)).float() * clr_r * (vr_xy * u_to_cap_r).sum(dim=1).clamp(0.0, 2.8),
                    )
                    bk_sw = torch.maximum(
                        (r_st & (~l_st) & (v_fwd < -0.05)).float() * clr_l * (-vl_fwd).clamp(0.0, 2.6),
                        (l_st & (~r_st) & (v_fwd < -0.05)).float() * clr_r * (-vr_fwd).clamp(0.0, 2.6),
                    )
                    cap_prog = (prev_stance.any(dim=1) & (prev_dist_cap > 0.18)).float() * (prev_dist_cap - cur_dist_cap).clamp(-0.10, 0.25) * 3.5

                    w_yaw = obs_next[:, 91]
                    yaw_turn = ((~in_arrest) & (c_h < 0.92)).float() * 0.45 * (-torch.sign(s_h + 1e-6) * w_yaw).clamp(0.0, 2.2)
                    return_walk = (~in_arrest).float() * (
                        1.0 * torch.exp(-((v_com[:, 0] - 1.0).square() + v_com[:, 1].square()) / 0.80)
                        + 0.9 * (0.5 * (1.0 + c_h))
                        + 0.5 * torch.exp(-yaw_ang2 / 0.25)
                    ) + yaw_turn
                    bk_arrest = (v_fwd < -0.10).float() * (-0.30 * (-v_fwd).clamp(0.0, 2.5))

                    ub_vel = torch.linalg.vector_norm(x_norm[:, 122:171], dim=-1)
                    hd_f = c_h * obs_next[:, 2274] + s_h * obs_next[:, 2275]
                    hd_l = -s_h * obs_next[:, 2274] + c_h * obs_next[:, 2275]

                    rec_f = (sk_gate > 0.05).float()
                    crisis_f = (rec_f * in_crisis.float())
                    r_alive = 1.0 + 0.6 * up_r.clamp(0.0, 1.0).square() + 0.4 * torch.exp(-((pz - 0.90) / 0.14).square())
                    if is_s12:
                        amp_w = torch.where(in_settle, torch.full_like(r_amp, 0.25), torch.full_like(r_amp, 2.0))
                        r_gate_close = in_settle.float() * (
                            3.0 * (1.0 - sk_gate)
                            + 1.5 * (sk_gate < 0.08).float()
                        )
                        settle_active_f = (in_settle & (sk_gate > 0.08)).float()
                        r_settle_posture = settle_active_f * (
                            0.8 * torch.exp(-((1.0 - up_r).clamp_min(0.0) / 0.035).square())
                            + 0.5 * torch.exp(-(hd_l / 0.045).square())
                            + 0.6 * torch.exp(-((ub_vel - 7.5).clamp_min(0.0) / 8.0).square())
                        )
                        gate_smooth_pen = -0.35 * (sk_gate - prev_eff_gate).square()
                        prev_eff_gate.copy_(sk_gate)

                        had_gate_open |= (outer_g > 0.5)
                        reopened = handed_back & (sk_gate > 0.35)
                        handed_back = handed_back & (~reopened)
                        just_closed = had_gate_open & (~handed_back) & (sk_gate < 0.08) & (~term)
                        handed_back |= just_closed
                        ever_handed_back |= just_closed
                        if bool((since_pulse_ticks >= 60.0).any()):
                            post_crisis_gates.append(float(sk_gate[since_pulse_ticks >= 60.0].mean()))

                        rew = (
                            r_alive
                            + amp_w * r_amp
                            + crisis_f * (0.9 * sw_cap + 1.2 * bk_sw + cap_prog)
                            + rec_f * (drag_pen + high_kick_pen + bk_arrest - 0.04 * ctrl_700.square().mean(dim=1))
                            + r_gate_close + r_settle_posture + gate_smooth_pen
                            + return_walk
                        )
                    else:
                        settle_f = in_settle.float()
                        r_style = torch.where(
                            sk_gate <= 0.05,
                            torch.full_like(r_amp, 3.5),
                            torch.where(in_crisis, 2.0 * r_amp, 2.5 * r_walk_amp),
                        )
                        r_up_s = 0.50 * ((up_r - 0.88) / 0.10).clamp(0.0, 1.0) + 0.70 * torch.exp(-((1.0 - up_r).clamp_min(0.0) / 0.035).square())
                        r_hdf_s = 0.50 * (1.0 - (hd_f + 0.03).abs() / 0.22).clamp(0.0, 1.0) + 0.60 * torch.exp(-((hd_f + 0.03) / 0.055).square())
                        r_hdl_s = 0.35 * (1.0 - hd_l.abs() / 0.14).clamp(0.0, 1.0) + 0.35 * torch.exp(-(hd_l / 0.035).square())
                        r_pz_s = 0.35 * ((pz - 0.80) / 0.12).clamp(0.0, 1.0) + 0.45 * torch.exp(-((pz - 0.92) / 0.045).square())
                        r_ub_s = 0.45 * (1.0 - (ub_vel - 9.0).clamp_min(0.0) / 22.0).clamp(0.0, 1.0) + 0.45 * torch.exp(-((ub_vel - 9.0).clamp_min(0.0) / 5.5).square())
                        r_vf_s = 0.40 * torch.exp(-((v_fwd - 1.05) / 0.25).square()) * torch.exp(-(v_lat / 0.25).square())
                        r_lift_s = 0.30 * (1.0 - (torch.maximum(hr_toe, hl_toe) - 0.14).clamp_min(0.0) / 0.16).clamp(0.0, 1.0)
                        r_settle = settle_f * (r_up_s + r_hdf_s + r_hdl_s + r_pz_s + r_ub_s + r_vf_s + r_lift_s)
                        calm_posture = (up_r > 0.96) & (hd_f > -0.13) & (hd_f < 0.04) & (hd_l.abs() < 0.055) & (ub_vel < 13.5) & (pz > 0.86)
                        if bool(in_settle.any()):
                            pc_up_vals.append(float(up_r[in_settle].mean()))
                            pc_hdf_vals.append(float(hd_f[in_settle].mean()))
                            pc_ub_vals.append(float(ub_vel[in_settle].mean()))
                            pc_pz_vals.append(float(pz[in_settle].mean()))
                            pc_calm_vals.append(float(calm_posture[in_settle].float().mean()))

                        r_v3_match = torch.zeros((n,), device=dev, dtype=torch.float32)
                        if not latch_rec:
                            settle_mask = in_settle & (up_r > 0.94) & (v_fwd > 0.45) & (c_h > 0.88)
                            if bool(settle_mask.any()):
                                s_idx = torch.nonzero(settle_mask, as_tuple=False).flatten()
                                with torch.no_grad():
                                    _, base_700_s, _ = _student_forward_700_pre(
                                        student, x_norm[s_idx], d_feat[s_idx],
                                        torch.zeros((len(s_idx), 1), device=dev, dtype=torch.float32),
                                    )
                                r_v3_match[s_idx] = 1.6 * torch.exp(-(act_700[s_idx] - base_700_s).square().mean(dim=-1) / 0.12)

                        had_gate_open |= (sk_gate > 0.5)
                        reopened = handed_back & (sk_gate > 0.5)
                        handed_back = handed_back & (~reopened)
                        just_closed = had_gate_open & (~handed_back) & (sk_gate < 0.02) & (~term)
                        first_handback = just_closed & (~ever_handed_back)
                        handed_back |= just_closed
                        ever_handed_back |= just_closed
                        calm_post_handback = 0.0 if latch_rec else (handed_back & (sk_gate < 0.02) & (~term)).float() * 2.5
                        if bool((since_pulse_ticks >= 60.0).any()):
                            post_crisis_gates.append(float(sk_gate[since_pulse_ticks >= 60.0].mean()))

                        rew = (
                            r_alive
                            + r_style
                            + crisis_f * (0.9 * sw_cap + 1.2 * bk_sw + cap_prog)
                            + rec_f * (drag_pen + high_kick_pen + bk_arrest - 0.04 * ctrl_700.square().mean(dim=1))
                            + r_settle + r_v3_match
                            + (0.0 if latch_rec else first_handback.float() * 25.0) + calm_post_handback
                            + return_walk
                        )
                    rew = torch.where(term, torch.full_like(rew, -30.0), rew)

                    prev_toes_r.copy_(cur_tr)
                    prev_toes_l.copy_(cur_tl)
                    prev_dist_cap.copy_(cur_dist_cap)
                    prev_stance.copy_(torch.stack((r_st, l_st), dim=-1))

                    kr = q_ind_c[:, knee_r_idx]
                    kl = q_ind_c[:, knee_l_idx]
                    knee_vals.append(float(torch.maximum(kr, kl).mean()))
                    lift_vals.append(float(torch.maximum(hr_toe, hl_toe).mean()))

                    raw_n_buf[t].copy_(x_norm.half())
                    dfeat_buf[t].copy_(d_feat.half())
                    c_obs_buf[t].copy_(n_c_obs)
                    z_buf[t].copy_(act_draw)
                    lp_buf[t].copy_(lp)
                    outer_gate_buf[t].copy_(outer_g)
                    gate_buf[t].copy_(sk_gate)
                    val_buf[t].copy_(v)
                    nval_buf[t].copy_(nval)
                    rew_buf[t].copy_(rew)
                    crisis_buf[t].copy_(in_crisis)
                    term_buf[t].copy_(term)
                    trunc_buf[t].copy_(trunc)

                    total_steps += n
                    done_idx = torch.nonzero(term | trunc, as_tuple=False).flatten()
                    if len(done_idx):
                        for i_d in done_idx.tolist():
                            kd = world_kind[i_d]
                            surv = int(not bool(term[i_d]))
                            win_rl['all'][0] += 1; win_rl['all'][1] += surv
                            if bool(had_gate_open[i_d]):
                                win_hb[0] += 1
                                if surv and bool(handed_back[i_d]):
                                    win_hb[1] += 1
                            if kd in win_rl:
                                win_rl[kd][0] += 1; win_rl[kd][1] += surv
                        raw_cur = backend.reset(done_idx)
                        if len(done_idx) != n:
                            raw_cur = backend.observation
                        _reset_local(done_idx)
                    else:
                        raw_cur = obs_next

                collect_s = max(1e-3, time.monotonic() - t0)

                if rl_it >= 1 and rl_it % 2 == 0:
                    amp_stats = update_amp_discriminator(amp_disc, amp_opt, real_c, real_n, amp_ring, steps=1, batch_size=512, r1_coef=25.0)
                    update_amp_discriminator(walk_amp_disc, walk_amp_opt, mocap_bank['walk_phi_curr'], mocap_bank['walk_phi_next'], walk_amp_ring, steps=1, batch_size=512, r1_coef=25.0)
                adv, ret = advantages(rew_buf, val_buf, nval_buf, term_buf, trunc_buf, gamma=0.99, lam=0.95)

                # Update privileged critic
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
                        c_opt.zero_grad(set_to_none=True)
                        vl.backward()
                        nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                        c_opt.step()
                        vl_sum += float(vl.detach()); c_cnt += 1

                # PPO update strictly on active hysteresis frames (outer_gate > 0.20 so settled frames stay in PPO!)
                flat_x = raw_n_buf.reshape(-1, 2304)
                flat_d = dfeat_buf.reshape(-1, TEMPORAL_DIM)
                flat_z = z_buf.reshape(-1, act_dim)
                flat_lp = lp_buf.reshape(-1)
                flat_outer_g = outer_gate_buf.reshape(-1)
                flat_adv = adv.reshape(-1)
                flat_crisis = crisis_buf.reshape(-1)

                active_idx = torch.nonzero(flat_outer_g > 0.20, as_tuple=False).flatten()
                kl_mean, anch_mean = 0.0, 0.0
                if len(active_idx) >= 256 and rl_it >= a.rl_critic_warmup:
                    a_sel = flat_adv[active_idx]
                    a_norm = (a_sel - a_sel.mean()) / (a_sel.std() + 1e-8)
                    backup = {nm: p.detach().clone() for nm, p in student.named_parameters() if p.requires_grad}
                    student.train()
                    kl_sum, anch_sum, kl_cnt = 0.0, 0.0, 0
                    reverted_now = False
                    early_stopped = False
                    std_batch = std_vec.unsqueeze(0)
                    for _ in range(a.rl_epochs):
                        perm = torch.randperm(len(active_idx), device=dev)
                        for s0 in range(0, len(active_idx), a.rl_minibatch):
                            sel = perm[s0:s0 + a.rl_minibatch]
                            mb = active_idx[sel]
                            xb = flat_x[mb].float()
                            db = flat_d[mb].float()
                            zb = flat_z[mb]
                            lpb = flat_lp[mb]
                            adv_b = a_norm[sel]
                            crisis_b = flat_crisis[mb].float()

                            z_mu_new = student.core.s4_latent_mean(xb, db)
                            if is_s12:
                                a_mu_new = student.core.s4_alpha_logit(xb, db)
                                mu_new = torch.cat((z_mu_new, a_mu_new), dim=-1)
                            else:
                                mu_new = z_mu_new
                            with torch.no_grad():
                                z_anch = anchor.core.s4_latent_mean(xb, db)
                            lp_new = torch.distributions.Normal(mu_new, std_batch).log_prob(zb).sum(-1)
                            log_r = (lp_new - lpb).clamp(-10.0, 10.0)
                            ratio = torch.exp(log_r)
                            s1 = ratio * adv_b
                            s2 = ratio.clamp(0.80, 1.20) * adv_b
                            ppo_loss = -torch.minimum(s1, s2).mean()
                            anch_loss = ((z_mu_new - z_anch).square() * crisis_b.unsqueeze(-1)).sum() / (crisis_b.sum().clamp_min(1.0) * s4_dim)
                            tot_loss = ppo_loss + a.rl_anchor_coef * anch_loss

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
                            nn.utils.clip_grad_norm_(trainable_params, 1.0)
                            p_opt.step()
                            kl_sum += approx_kl
                            anch_sum += float(anch_loss.detach())
                            kl_cnt += 1
                        if reverted_now or early_stopped:
                            break
                    kl_mean = kl_sum / max(1, kl_cnt)
                    anch_mean = anch_sum / max(1, kl_cnt)
                    if reverted_now:
                        pass
                    elif early_stopped:
                        rl_lr_mult = max(0.30, rl_lr_mult * 0.85)
                        for pg in p_opt.param_groups:
                            pg['lr'] = pg['base_lr'] * rl_lr_mult
                    elif kl_mean < 0.6 * a.rl_target_kl:
                        rl_lr_mult = min(1.5, rl_lr_mult * 1.1)
                        for pg in p_opt.param_groups:
                            pg['lr'] = pg['base_lr'] * rl_lr_mult

                if heartbeat is not None:
                    heartbeat.beat()
                rl_it += 1

                def _wr(k):
                    tot, su = win_rl.get(k, (0, 0))
                    return round(su / tot, 4) if tot > 0 else None

                row = dict(
                    phase='rl',
                    iteration=rl_it,
                    steps=total_steps,
                    decisions_per_s=round((roll_steps * n) / collect_s, 1),
                    rew_mean=round(float(rew_buf.mean()), 3),
                    gate_mean=round(float(np.mean(gate_vals)), 4),
                    post_crisis_gate=round(float(np.mean(post_crisis_gates)), 4) if post_crisis_gates else None,
                    handback_rate=round(win_hb[1] / win_hb[0], 4) if win_hb[0] > 0 else None,
                    pc_up=round(float(np.mean(pc_up_vals)), 3) if pc_up_vals else None,
                    pc_hdf=round(float(np.mean(pc_hdf_vals)), 3) if pc_hdf_vals else None,
                    pc_ub=round(float(np.mean(pc_ub_vals)), 1) if pc_ub_vals else None,
                    pc_pz=round(float(np.mean(pc_pz_vals)), 3) if pc_pz_vals else None,
                    pc_calm_frac=round(float(np.mean(pc_calm_vals)), 3) if pc_calm_vals else None,
                    knee_rom=round(float(np.mean(knee_vals)), 3),
                    foot_lift=round(float(np.mean(lift_vals)), 3),
                    amp_rew=round(float(np.mean(amp_vals)), 3),
                    amp_d_real=round(amp_stats['amp_d_real'], 3),
                    amp_d_fake=round(amp_stats['amp_d_fake'], 3),
                    vl=round(vl_sum / max(1, c_cnt), 5),
                    kl=round(kl_mean, 5),
                    anch_mse=round(anch_mean, 5),
                    reverted=rl_reverted,
                    lr_mult=round(rl_lr_mult, 4),
                    student_all_rate=_wr('all'),
                    student_mixed_rate=_wr('mixed'),
                    student_heavy_rate=_wr('heavy'),
                    student_back_rate=_wr('back'),
                    student_lateral_rate=_wr('lateral'),
                    student_rsi_rate=_wr('rsi_dance_ma'),
                    wall=round(time.monotonic() - started, 1),
                )
                if cuda:
                    free_b, tot_b = torch.cuda.mem_get_info()
                    row['vram_gb'] = round((tot_b - free_b) / 1e9, 2)
                log.write(json.dumps(row) + '\n'); log.flush()
                print(json.dumps(row), flush=True)

                for wk in win_rl:
                    if win_rl[wk][0] >= 120:
                        win_rl[wk][0] //= 2
                        win_rl[wk][1] //= 2
                if win_hb[0] >= 120:
                    win_hb[0] //= 2
                    win_hb[1] //= 2

                all_r = row['student_all_rate']
                hb_r = row['handback_rate'] or 0.0
                pc_cf = row.get('pc_calm_frac') or 0.0
                score_rl = (all_r + (0.25 * hb_r if (is_s12 and not latch_rec) else 0.15 * pc_cf)) if all_r is not None else None
                if rl_it >= a.rl_critic_warmup + 2 and score_rl is not None and win_rl['all'][0] >= 60 and score_rl > best_rl_score:
                    best_rl_score = score_rl
                    save_stage4_checkpoint(student, a.out / 'student-rl-best.pt', phase='rl', iteration=rl_it, steps=total_steps)
                if rl_it % 25 == 0:
                    save_stage4_checkpoint(student, a.out / f'student-rl-{rl_it:04d}.pt', phase='rl', iteration=rl_it, steps=total_steps)

            save_stage4_checkpoint(student, a.out / 'student-rl-final.pt', phase='rl', iteration=rl_it, steps=total_steps)
    finally:
        if heartbeat is not None:
            heartbeat.close()


def _run_batched_student_eval(
    ck_path: Path,
    model,
    key_ids: list[int],
    states: dict,
    command: np.ndarray,
    body_id: dict[str, int],
    cases_list: list[dict],
    pool: ThreadPoolExecutor,
    dev: torch.device,
    *,
    cloud_unthrottled: bool = False,
    pause_ms: float = 9.0,
    force_latch_mode: str = 'ckpt',
    handback_adiff_thresh: float | None = None,
    handback_clean_ticks: int | None = None,
    handback_ramp_ticks: int | None = None,
) -> list[dict]:
    """Evaluate a pure proprioceptive Stage 4 FlyWire CommonStudent (ZERO force/mapper inputs)."""
    from human_fly.common_evaluation import DT, HORIZON, failure_outcome, should_continue
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.muscle_mapper import extract_skeleton_structure

    pacer = GentleGpuPacer(torch, enabled=(dev.type == 'cuda' and not cloud_unthrottled), pause_ms=pause_ms)
    student = load_graph_student(str(ck_path), arithmetic=('dense' if dev.type == 'cuda' else 'sparse')).to(dev).eval()
    if force_latch_mode == 'handback':
        student.latch_recovery = False
    elif force_latch_mode == 'latch':
        student.latch_recovery = True
    if handback_adiff_thresh is not None:
        student.handback_adiff_thresh = float(handback_adiff_thresh)
    if handback_clean_ticks is not None:
        student.handback_clean_ticks = int(handback_clean_ticks)
    if handback_ramp_ticks is not None:
        student.handback_ramp_ticks = int(handback_ramp_ticks)
    struct = extract_skeleton_structure(model)
    sims = [StandaloneCaseSim(model, key_ids, states, command, body_id, c) for c in cases_list]
    n = len(sims)
    floor_z = float(model.geom_pos[model.geom('floor').id, 2])
    tr_id, tl_id = body_id['toes_r'], body_id['toes_l']
    knee_r_q = int(struct.indep_qpos_idx[struct.indep_names.index('knee_angle_r')])
    knee_l_q = int(struct.indep_qpos_idx[struct.indep_names.index('knee_angle_l')])

    init_x = [float(s.view.qpos[0]) for s in sims]
    knee_min = [min(float(s.view.qpos[knee_r_q]), float(s.view.qpos[knee_l_q])) for s in sims]
    knee_max = [max(float(s.view.qpos[knee_r_q]), float(s.view.qpos[knee_l_q])) for s in sims]
    foot_lift_max = [0.0] * n
    gate_sums = [0.0] * n
    gate_hist = [[] for _ in range(n)]
    post_hist = [[] for _ in range(n)]
    stud_state = None
    active = list(range(n))

    try:
        with torch.inference_mode():
            while active:
                batch_raw = list(pool.map(lambda s: s.priv_obs_2314()[:2304], [sims[i] for i in active]))
                pacer.mark_start()
                raw_t = torch.from_numpy(np.stack(batch_raw)).to(dev)
                sub_st = None if stud_state is None else stud_state[active]
                act_t, next_sub = student.step(raw_t, sub_st)
                if next_sub is not None:
                    if stud_state is None:
                        stud_state = torch.zeros((n, next_sub.shape[1]), device=dev, dtype=next_sub.dtype)
                    stud_state[active] = next_sub
                act_700 = act_t.clamp(-1.0, 1.0).cpu().numpy()
                sk_g = student.core._last_rec_gate if getattr(student.core, '_last_rec_gate', None) is not None else student.core._last_sk_gate
                g_np = sk_g[:, 0].cpu().numpy() if sk_g is not None else np.zeros((len(active),), dtype=np.float32)
                hn_b = torch.hypot(raw_t[:, 1], raw_t[:, 3]).clamp_min(1e-6)
                ch_b, sh_b = raw_t[:, 1] / hn_b, raw_t[:, 3] / hn_b
                hdf_b = (ch_b * raw_t[:, 2274] + sh_b * raw_t[:, 2275]).cpu().numpy()
                hdl_b = (-sh_b * raw_t[:, 2274] + ch_b * raw_t[:, 2275]).cpu().numpy()
                pz_b = raw_t[:, 0].cpu().numpy()
                up_b = raw_t[:, 6].cpu().numpy()
                ub_b = torch.linalg.vector_norm(student.normalize(raw_t)[:, 122:171], dim=-1).cpu().numpy()
                pacer.sync_and_yield()

                for idx_w, g_v, up_v, hdf_v, ub_v, pz_v, hdl_v in zip(active, g_np, up_b, hdf_b, ub_b, pz_b, hdl_b):
                    s = sims[idx_w]
                    if s.first_fall_tick is None:
                        gate_sums[idx_w] += float(g_v)
                        gate_hist[idx_w].append(float(g_v))
                        post_hist[idx_w].append((float(up_v), float(hdf_v), float(ub_v), float(pz_v), float(hdl_v)))
                        kr, kl = float(s.view.qpos[knee_r_q]), float(s.view.qpos[knee_l_q])
                        knee_min[idx_w] = min(knee_min[idx_w], kr, kl)
                        knee_max[idx_w] = max(knee_max[idx_w], kr, kl)
                        fl_m = max(float(s.view.xpos[tr_id, 2] - floor_z), float(s.view.xpos[tl_id, 2] - floor_z))
                        foot_lift_max[idx_w] = max(foot_lift_max[idx_w], fl_m)

                list(pool.map(lambda item: item[0].step_one(item[1]), zip([sims[i] for i in active], act_700)))
                active = [i for i in active if should_continue(sims[i].tick, sims[i].first_fall_tick, HORIZON)]
    finally:
        if pacer.enabled:
            print(f'[gentle-gpu eval] {ck_path.name}: {pacer.stats()}', flush=True)
        del student
        if dev.type == 'cuda':
            torch.cuda.empty_cache()

    rows = []
    for i_w, s in enumerate(sims):
        out = failure_outcome(s.first_failure, None, s.tick * DT, HORIZON * DT)
        t_surv = HORIZON * DT if s.first_failure is None else float(s.first_failure)
        gh = gate_hist[i_w]
        first_gate_tick = next((k for k, gv in enumerate(gh) if gv > 0.10), None)
        handback_tick = None
        if first_gate_tick is not None and not out['event']:
            for k in range(first_gate_tick + 1, len(gh)):
                if gh[k] < 0.08:
                    tail = gh[k:min(len(gh), k + 100)]
                    if all(x < 0.12 for x in tail) and (k + 100 <= len(gh) or len(gh) - k >= 25):
                        handback_tick = k
                        break
        p0_tick = int(s.case['pulses'][0]['start_tick']) if s.case.get('pulses') else None
        trig_lat = round((first_gate_tick - p0_tick) * DT, 2) if (first_gate_tick is not None and p0_tick is not None) else None
        hb_s = round((handback_tick - first_gate_tick) * DT, 2) if (handback_tick is not None and first_gate_tick is not None) else None
        settled_to_walk = bool((not out['event']) and (first_gate_tick is None or handback_tick is not None))
        ph = post_hist[i_w]
        post_slice = ph[first_gate_tick + 150:] if (first_gate_tick is not None and not out['event'] and len(ph) > first_gate_tick + 150) else []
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
        end_pz = round(float(s.view.xpos[body_id['pelvis'], 2]), 3)
        end_up = round(float(ph[-1][0]), 3) if ph else 1.0
        falling_at_horizon = bool((not out['event']) and (end_pz < 0.80 or end_up < 0.85))
        rows.append(dict(
            id=s.case['id'],
            condition=s.case['condition'],
            survived=(not out['event']) and (not falling_at_horizon),
            falling_at_horizon=falling_at_horizon,
            end_pz=end_pz,
            end_up=end_up,
            settled_to_walk=settled_to_walk and (not falling_at_horizon),
            trig_latency_s=trig_lat,
            time_to_handback_s=hb_s,
            post_up=post_up,
            post_hdf=post_hdf,
            post_ub=post_ub,
            post_pz=post_pz,
            post_upright_frac=post_upright_frac,
            reason='falling_at_horizon' if falling_at_horizon else out['reason'],
            t_end=round(t_surv, 2),
            disp_x=round(float(s.view.qpos[0] - init_x[i_w]), 2),
            knee_rom=round(knee_max[i_w] - knee_min[i_w], 3),
            foot_lift=round(foot_lift_max[i_w], 3),
            min_foot_rel_x=round(s.min_foot_rel_x, 3),
            max_hand_span=round(s.max_hand_span, 3),
            max_crossover=round(s.max_crossover, 3),
            max_yaw_deg=round(s.max_yaw_deg, 1),
            rec_frac=round(gate_sums[i_w] / max(1, s.tick), 4),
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

    seen, ckpts = set(), []
    for p in a.student_ckpt:
        rp = str(Path(p).resolve())
        if rp not in seen and Path(p).exists():
            seen.add(rp)
            ckpts.append(Path(p))

    results = {}
    best_ckpt, best_score = None, (-1, -1.0, -1)
    best_set_ckpt, best_set_score = None, (-1, -1)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for ck_path in ckpts:
            ck = torch.load(ck_path, map_location='cpu', weights_only=False)
            t0 = time.monotonic()
            latch_mode_eff = 'handback' if getattr(a, 'allow_handback', False) else a.force_latch_mode
            rows = _run_batched_student_eval(
                ck_path, model, key_ids, states, command, body_id, cases, pool, dev,
                cloud_unthrottled=a.cloud_unthrottled, pause_ms=a.pause_ms,
                force_latch_mode=latch_mode_eff,
                handback_adiff_thresh=a.handback_adiff_thresh,
                handback_clean_ticks=a.handback_clean_ticks,
                handback_ramp_ticks=a.handback_ramp_ticks,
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
                    survived=int(sum(r['survived'] for r in sub)),
                    settled=int(sum(r['settled_to_walk'] for r in sub)),
                    total=len(sub),
                    med_hb_s=round(float(np.median(hbs)), 2) if hbs else None,
                    post_up=round(float(np.mean(pups)), 3) if pups else None,
                    post_hdf=round(float(np.mean(phdfs)), 3) if phdfs else None,
                    post_ub=round(float(np.mean(pubs)), 1) if pubs else None,
                    post_pz=round(float(np.mean(ppzs)), 3) if ppzs else None,
                    post_upright_frac=round(float(np.mean(pufrs)), 3) if pufrs else None,
                    mean_t=round(float(np.mean([r['t_end'] for r in sub])), 2),
                    rec_frac=round(float(np.mean([r['rec_frac'] for r in sub])), 3),
                    disp_x=round(float(np.mean([r['disp_x'] for r in sub])), 2),
                    knee_rom=round(float(np.mean([r['knee_rom'] for r in sub])), 3),
                    foot_lift=round(float(np.mean([r['foot_lift'] for r in sub])), 3),
                    foot_x=round(float(np.mean([r['min_foot_rel_x'] for r in sub])), 3),
                    hand_span=round(float(np.mean([r['max_hand_span'] for r in sub])), 3),
                    xover=round(float(np.mean([r['max_crossover'] for r in sub])), 3),
                    yaw=round(float(np.mean([r['max_yaw_deg'] for r in sub])), 1),
                )
            tot_surv = int(sum(r['survived'] for r in rows))
            tot_set_trig = int(sum(1 for r in rows if r['settled_to_walk'] and r['time_to_handback_s'] is not None))
            mx_surv = summary.get('mixed', {}).get('survived', 0)
            upr_vals = [r['post_upright_frac'] for r in rows if r.get('post_upright_frac') is not None]
            mean_upr = round(float(np.mean(upr_vals)), 3) if upr_vals else 0.0
            if (tot_surv, mean_upr, mx_surv) > best_score:
                best_score = (tot_surv, mean_upr, mx_surv)
                best_ckpt = ck_path
            if tot_set_trig > 0 and (tot_surv + tot_set_trig, tot_surv) > best_set_score:
                best_set_score = (tot_surv + tot_set_trig, tot_surv)
                best_set_ckpt = ck_path
            name = f'{ck_path.parent.name}/{ck_path.name}' if len(ckpts) > 1 else ck_path.name
            results[name] = dict(
                ckpt=str(ck_path), iteration=ck.get('iteration'), steps=ck.get('steps'),
                phase=ck.get('phase'), eval_s=round(dt_s, 1),
                total_survived=tot_surv, total_settled_trig=tot_set_trig, mean_post_upright_frac=mean_upr, total_cases=len(rows), summary=summary, rows=rows,
            )
            print(f"\n=== {name} (phase={ck.get('phase')} it={ck.get('iteration')} | {dt_s:.1f}s) | TOTAL {tot_surv}/{len(rows)} | settled_trig={tot_set_trig} | upr={mean_upr:.3f} ===", flush=True)
            for c_nm, st_c in summary.items():
                hb_str = f"hb={st_c['med_hb_s']:4.2f}s" if st_c.get('med_hb_s') is not None else 'hb= none'
                pu_str = (
                    f"up={st_c['post_up']:.3f} hdf={st_c['post_hdf']:+.3f} ub={st_c['post_ub']:4.1f} pz={st_c['post_pz']:.3f} upr={st_c['post_upright_frac']:.2f}"
                    if st_c.get('post_up') is not None else 'up=  -   hdf=  -    ub= -   pz=  -   upr= -  '
                )
                print(
                    f"  {c_nm:8s}: {st_c['survived']:2d}/{st_c['total']:2d} (set={st_c['settled']:2d} {hb_str} {pu_str}) | mean_t={st_c['mean_t']:5.2f}s | gate={st_c['rec_frac']:.3f} "
                    f"| disp_x={st_c['disp_x']:+5.2f}m | knee={st_c['knee_rom']:.2f} | lift={st_c['foot_lift']:.3f}m "
                    f"| foot_x={st_c['foot_x']:+.3f}m | span={st_c['hand_span']:.3f}m | xover={st_c['xover']:+.3f}m | yaw={st_c['yaw']:5.1f}deg",
                    flush=True,
                )

        if a.showcase_json is not None and best_ckpt is not None:
            sh_targets = [best_ckpt]
            if best_set_ckpt is not None and best_set_ckpt != best_ckpt:
                sh_targets.append(best_set_ckpt)
            for ti, sh_ck in enumerate(sh_targets):
                sh_cases = _build_heavy_showcase_cases(calm_cases)
                latch_mode_eff = 'handback' if getattr(a, 'allow_handback', False) else a.force_latch_mode
                sh_rows = _run_batched_student_eval(
                    sh_ck, model, key_ids, states, command, body_id, sh_cases, pool, dev,
                    cloud_unthrottled=a.cloud_unthrottled, pause_ms=a.pause_ms,
                    force_latch_mode=latch_mode_eff,
                    handback_adiff_thresh=a.handback_adiff_thresh,
                    handback_clean_ticks=a.handback_clean_ticks,
                    handback_ramp_ticks=a.handback_ramp_ticks,
                )
                sh_surv = int(sum(r['survived'] for r in sh_rows))
                sh_set = int(sum(r['settled_to_walk'] for r in sh_rows))
                out_sh = a.showcase_json if ti == 0 else a.showcase_json.with_name(f'{a.showcase_json.stem}_settled{a.showcase_json.suffix}')
                out_sh.parent.mkdir(parents=True, exist_ok=True)
                out_sh.write_text(json.dumps(dict(ckpt=str(sh_ck), survived=sh_surv, settled=sh_set, total=len(sh_rows), rows=sh_rows), indent=2))
                print(f"\n=== Heavy Showcase ({sh_ck.name}) | {sh_surv}/{len(sh_rows)} survived | {sh_set}/{len(sh_rows)} settled ===", flush=True)
                for r in sh_rows:
                    hb_s = f"{r['time_to_handback_s']:4.2f}s" if r['time_to_handback_s'] is not None else ' none'
                    pu_s = (
                        f"up={r['post_up']:.3f} hdf={r['post_hdf']:+.3f} ub={r['post_ub']:4.1f} pz={r['post_pz']:.3f} upr={r['post_upright_frac']:.2f}"
                        if r.get('post_up') is not None else ''
                    )
                    print(
                        f"  {r['id']:28s}: {r['reason']:14s} t={r['t_end']:5.2f}s set={int(r['settled_to_walk'])} hb={hb_s} disp={r['disp_x']:+5.2f}m "
                        f"knee={r['knee_rom']:.2f} lift={r['foot_lift']:.3f}m yaw={r['max_yaw_deg']:5.1f}deg {pu_s}",
                        flush=True,
                    )

        if a.gauntlet_json is not None and best_ckpt is not None:
            from scripts.train_standalone_teacher import _build_multi_hit_gauntlet_cases
            gt_cases = _build_multi_hit_gauntlet_cases(calm_cases)
            latch_mode_eff = 'handback' if getattr(a, 'allow_handback', False) else a.force_latch_mode
            gt_rows = _run_batched_student_eval(
                best_ckpt, model, key_ids, states, command, body_id, gt_cases, pool, dev,
                cloud_unthrottled=a.cloud_unthrottled, pause_ms=a.pause_ms,
                force_latch_mode=latch_mode_eff,
                handback_adiff_thresh=a.handback_adiff_thresh,
                handback_clean_ticks=a.handback_clean_ticks,
                handback_ramp_ticks=a.handback_ramp_ticks,
            )
            gt_surv = int(sum(r['survived'] for r in gt_rows))
            gt_set = int(sum(r['settled_to_walk'] for r in gt_rows))
            a.gauntlet_json.parent.mkdir(parents=True, exist_ok=True)
            a.gauntlet_json.write_text(json.dumps(dict(ckpt=str(best_ckpt), survived=gt_surv, settled=gt_set, total=len(gt_rows), rows=gt_rows), indent=2))
            print(f"\n=== Multi-Hit Gauntlet ({best_ckpt.name}) | {gt_surv}/{len(gt_rows)} survived | {gt_set}/{len(gt_rows)} settled ===", flush=True)
            for r in gt_rows:
                hb_s = f"{r['time_to_handback_s']:4.2f}s" if r['time_to_handback_s'] is not None else ' none'
                pu_s = (
                    f"up={r['post_up']:.3f} hdf={r['post_hdf']:+.3f} ub={r['post_ub']:4.1f} pz={r['post_pz']:.3f} upr={r['post_upright_frac']:.2f}"
                    if r.get('post_up') is not None else ''
                )
                print(
                    f"  {r['id']:32s}: {r['reason']:14s} t={r['t_end']:5.2f}s set={int(r['settled_to_walk'])} hb={hb_s} disp={r['disp_x']:+5.2f}m "
                    f"yaw={r['max_yaw_deg']:5.1f}deg {pu_s}",
                    flush=True,
                )

    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(results, indent=2))
    print(f'\nWrote eval summary -> {a.out_json}', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('distill', 'eval-v2'), default='distill')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cloud-unthrottled', action='store_true')
    p.add_argument('--base-ckpt', type=Path, default=None)
    p.add_argument('--teacher-ckpt', type=Path, default=None)
    p.add_argument('--bridge-ckpt', type=Path, default=None)
    p.add_argument('--resume-student', type=Path, default=None)
    p.add_argument('--latch-recovery', action='store_true')
    p.add_argument('--upgrade-s12', action='store_true')
    p.add_argument('--alpha-init-bias', type=float, default=3.0)
    p.add_argument('--omni-clips-npz', type=Path, default=None)
    p.add_argument('--walk-clip-npz', type=Path, default=None)
    p.add_argument('--templates-npz', type=Path, default=None)
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--worlds', type=int, default=512)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--horizon', type=int, default=1500)
    p.add_argument('--mapper-iters', type=int, default=15)
    p.add_argument('--skill-dim', type=int, default=64)
    p.add_argument('--skill-hidden', type=int, default=256)
    p.add_argument('--mix-s4', default='mixed:0.35,heavy:0.18,back:0.14,lateral:0.10,wind:0.08,rsi_dance_ma:0.10,handoff:0.05')
    p.add_argument('--dagger-seconds', type=float, default=2400.0)
    p.add_argument('--dagger-ring-size', type=int, default=160_000)
    p.add_argument('--dagger-updates', type=int, default=32)
    p.add_argument('--dagger-batch', type=int, default=1024)
    p.add_argument('--dagger-lr', type=float, default=1.2e-3)
    p.add_argument('--settle-dagger-seconds', type=float, default=0.0)
    p.add_argument('--settle-dagger-lr', type=float, default=4e-4)
    p.add_argument('--rl-seconds', type=float, default=2100.0)
    p.add_argument('--rl-lr', type=float, default=1.5e-4)
    p.add_argument('--rl-alpha-lr-mult', type=float, default=3.0)
    p.add_argument('--rl-sigma', type=float, default=0.22)
    p.add_argument('--rl-alpha-sigma', type=float, default=0.85)
    p.add_argument('--rl-epochs', type=int, default=4)
    p.add_argument('--rl-minibatch', type=int, default=2048)
    p.add_argument('--rl-critic-warmup', type=int, default=2)
    p.add_argument('--rl-target-kl', type=float, default=0.05)
    p.add_argument('--rl-anchor-coef', type=float, default=0.15)
    p.add_argument('--pause-ms', type=float, default=9.0)
    p.add_argument('--substep-pause-ms', type=float, default=3.5)
    p.add_argument('--warp-limit', type=float, default=4.2e9)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261213)

    p.add_argument('--student-ckpt', nargs='+', type=Path)
    p.add_argument('--cases-json', type=Path)
    p.add_argument('--selection-report', type=Path)
    p.add_argument('--init-states-npz', type=Path)
    p.add_argument('--conditions', default='mixed,back,lateral,calm,wind')
    p.add_argument('--out-json', type=Path)
    p.add_argument('--showcase-json', type=Path, default=None)
    p.add_argument('--gauntlet-json', type=Path, default=None)
    p.add_argument('--force-latch-mode', choices=('ckpt', 'handback', 'latch'), default='ckpt')
    p.add_argument('--allow-handback', action='store_true')
    p.add_argument('--handback-adiff-thresh', type=float, default=None)
    p.add_argument('--handback-clean-ticks', type=int, default=None)
    p.add_argument('--handback-ramp-ticks', type=int, default=None)
    return p.parse_args()


def main():
    a = parse_args()
    if a.mode == 'distill':
        req = (a.base_ckpt, a.teacher_ckpt, a.omni_clips_npz, a.walk_clip_npz, a.templates_npz, a.out)
        if any(x is None for x in req):
            raise ValueError('distill requires --base-ckpt, --teacher-ckpt, --omni-clips-npz, --walk-clip-npz, --templates-npz, --out')
        _distill_main(a)
    else:
        req = (a.student_ckpt, a.cases_json, a.selection_report, a.init_states_npz, a.out_json)
        if any(x is None for x in req):
            raise ValueError('eval-v2 requires --student-ckpt, --cases-json, --selection-report, --init-states-npz, --out-json')
        _eval_v2_main(a)


if __name__ == '__main__':
    main()
