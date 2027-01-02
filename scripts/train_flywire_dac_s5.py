"""Stage 5 Closed-Loop DAgger Distillation for Interior-Trigger FlyWire Binary-DAC Policy.

Distills continuous-axis teacher `axis_loco_v1` into `FlyWireDACPolicy` using strictly
binary `{0, 1}^{24}` stimulation on the 24 real interior FlyWire trigger neurons `U`
(`optogenetic_clamp=True`), flowing exclusively through unmodified FlyWire synapses
`U -> H -> L_post -> M`, combined with fast proprioceptive reflexes `P -> L_prop -> M`.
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.train_flywire_dac_s5', *sys.argv[1:]], _env)

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from human_fly.common_students import TEMPORAL_DIM, TEMPORAL_MEM_DIM, causal_delta_step
from human_fly.axis_symmetry import (
    build_obs164_act37_mirror_maps,
    build_qpos_qvel_mirror_maps,
    build_raw2304_act700_mirror_maps,
    build_symmetric_stand_qpos,
    mirror_qpos_qvel,
    summarize_bilateral_walk_metrics,
    symmetrize_raw2289_norm_,
)
from human_fly.flywire_dac_policy import (
    DEFAULT_DAC_CONFIG,
    build_dac_u_mirror_lut,
    build_flywire_dac_policy,
    mirror_u_binary,
    save_flywire_dac_checkpoint,
)
from human_fly.muscle_mapper import MuscleMapper, extract_skeleton_structure, extract_warp_moment
from human_fly.terrain_arena import (
    EXTRA_SENSORY_DIM,
    EXTRA_SENSORY_DIM_S13,
    GAZE_DIM,
    TERRAIN_SCAN_DIM,
    CentralComplexHazardMemoryGPU,
    StanceSupportTracker,
    get_leg_actuator_indices,
    sample_tactile_and_golgi_gpu,
)
from scripts.train_axis_loco_teacher import (
    DET_EVAL_PROFILES,
    GETUP_EVAL_PROFILES,
    NOMINAL_PELVIS_Z,
    OBS_DIM_AXIS,
    ROLL_EVAL_PROFILE,
    _build_settled_fallen_templates,
    _set_mj_human_state,
    compute_axis_obs,
    sample_axis_commands,
)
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
from scripts.train_standalone_teacher import _schedule_aux_v3


class BinaryDACRing:
    """GPU fp16 replay ring `(x_norm_2304, d_feat_378, u_bin_24, targ_700[, terrain_obs])`."""

    def __init__(self, capacity: int, device: torch.device, terrain_dim: int = 0):
        self.capacity = int(capacity)
        self.device = device
        self.terrain_dim = int(terrain_dim)
        self.x_norm = torch.empty((capacity, 2304), dtype=torch.float16, device=device)
        self.d_feat = torch.empty((capacity, TEMPORAL_DIM), dtype=torch.float16, device=device)
        self.u_bin = torch.empty((capacity, 24), dtype=torch.float16, device=device)
        self.targ_700 = torch.empty((capacity, 700), dtype=torch.float16, device=device)
        self.terrain_obs = (
            torch.empty((capacity, self.terrain_dim), dtype=torch.float16, device=device)
            if self.terrain_dim > 0 else None
        )
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add_batch(
        self,
        x_n: torch.Tensor,
        d_f: torch.Tensor,
        u_b: torch.Tensor,
        t_700: torch.Tensor,
        terr: torch.Tensor | None = None,
    ) -> None:
        n = len(x_n)
        if n == 0:
            return
        if n >= self.capacity:
            self.x_norm.copy_(x_n[-self.capacity:].half())
            self.d_feat.copy_(d_f[-self.capacity:].half())
            self.u_bin.copy_(u_b[-self.capacity:].half())
            self.targ_700.copy_(t_700[-self.capacity:].half())
            if self.terrain_obs is not None:
                if terr is not None:
                    self.terrain_obs.copy_(terr[-self.capacity:].half())
                else:
                    self.terrain_obs.zero_()
            self.ptr = 0
            self.size = self.capacity
            return
        if self.ptr + n <= self.capacity:
            sl = slice(self.ptr, self.ptr + n)
            self.x_norm[sl].copy_(x_n.half())
            self.d_feat[sl].copy_(d_f.half())
            self.u_bin[sl].copy_(u_b.half())
            self.targ_700[sl].copy_(t_700.half())
            if self.terrain_obs is not None:
                if terr is not None:
                    self.terrain_obs[sl].copy_(terr.half())
                else:
                    self.terrain_obs[sl].zero_()
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.x_norm[self.ptr:].copy_(x_n[:first].half())
            self.d_feat[self.ptr:].copy_(d_f[:first].half())
            self.u_bin[self.ptr:].copy_(u_b[:first].half())
            self.targ_700[self.ptr:].copy_(t_700[:first].half())
            self.x_norm[:rem].copy_(x_n[first:].half())
            self.d_feat[:rem].copy_(d_f[first:].half())
            self.u_bin[:rem].copy_(u_b[first:].half())
            self.targ_700[:rem].copy_(t_700[first:].half())
            if self.terrain_obs is not None:
                if terr is not None:
                    self.terrain_obs[self.ptr:].copy_(terr[:first].half())
                    self.terrain_obs[:rem].copy_(terr[first:].half())
                else:
                    self.terrain_obs[self.ptr:].zero_()
                    self.terrain_obs[:rem].zero_()
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        tb = self.terrain_obs[idx].float() if self.terrain_obs is not None else None
        return self.x_norm[idx].float(), self.d_feat[idx].float(), self.u_bin[idx].float(), self.targ_700[idx].float(), tb


def _train_dac_main(a):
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

    ck_t = torch.load(a.teacher_ckpt, map_location='cpu', weights_only=False)
    arm_kp_scale = float(ck_t.get('arm_kp_scale', 1.0))
    arm_kd_scale = float(ck_t.get('arm_kd_scale', 1.0))
    elv_kp_scale = float(ck_t.get('elv_kp_scale', 1.0))

    if a.arena_model:
        from human_fly.terrain_arena import ArenaWarpCurriculum, build_or_load_arena_model
        model = build_or_load_arena_model()
    else:
        ArenaWarpCurriculum = None
        model = mujoco.MjModel.from_binary_path(str(BODY))
    floor_z_init = float(model.geom_pos[model.geom('floor').id, 2])
    struct = extract_skeleton_structure(model)
    mapper = MuscleMapper(
        struct, reg=1e-3, n_iters=a.mapper_iters, compensate_passive=True,
        arm_kp_scale=arm_kp_scale, arm_kd_scale=arm_kd_scale, elv_kp_scale=elv_kp_scale,
    ).to(dev)
    key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
    body_id = {model.body(i).name: i for i in range(model.nbody)}
    cmd_vec = rate_command('walk_forward', (1.0, 0.0), 1.0)
    helper = BalanceFeatures(model)

    _m_maps_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_obs_mirror(extra_dim: int):
        if extra_dim not in _m_maps_cache:
            mm = build_obs164_act37_mirror_maps(struct, extra_obs_dim=extra_dim)
            _m_maps_cache[extra_dim] = (
                torch.from_numpy(mm['obs_perm']).to(dev),
                torch.from_numpy(mm['obs_sign']).to(dev),
                torch.from_numpy(mm['act_perm']).to(dev),
                torch.from_numpy(mm['act_sign']).to(dev),
            )
        return _m_maps_cache[extra_dim]

    def _load_axis_teacher(ckpt_path: Path, tag: str):
        ck_loc = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        obs_dim_loc = int(ck_loc.get('obs_dim', OBS_DIM_AXIS))
        norm_loc = RunningObsNorm(obs_dim_loc).to(dev).eval()
        norm_loc.load_state_dict(ck_loc['obs_norm_state_dict'])
        actor_loc = LatticeActor(obs_dim=obs_dim_loc, act_dim=ACT_DIM).to(dev).eval()
        actor_loc.load_state_dict(ck_loc['actor_state_dict'])
        for p in list(actor_loc.parameters()) + list(norm_loc.parameters()):
            p.requires_grad_(False)
        if ck_loc.get('mirror_equivariant', False):
            op_l, os_l, ap_l, as_l = _get_obs_mirror(max(0, obs_dim_loc - OBS_DIM_AXIS))
            actor_loc.set_mirror_maps(
                op_l, os_l, ap_l, as_l,
                asym_low_gate=ck_loc.get('asym_low_gate'),
            )
        print(
            f'[DAC Teacher:{tag}] path={ckpt_path.name} obs_dim={obs_dim_loc} mirror={bool(ck_loc.get("mirror_equivariant", False))} asym_low_gate={ck_loc.get("asym_low_gate")}',
            flush=True,
        )
        return actor_loc, norm_loc, ck_loc, obs_dim_loc

    def _teacher_obs(obs164: torch.Tensor, terr: torch.Tensor | None, obs_dim_loc: int) -> torch.Tensor:
        extra = int(obs_dim_loc) - OBS_DIM_AXIS
        if extra <= 0:
            return obs164
        if terr is not None and terr.shape[-1] == extra:
            return torch.cat((obs164, terr), dim=-1)
        if terr is not None and terr.shape[-1] > extra:
            return torch.cat((obs164, terr[:, :extra]), dim=-1)
        pad = obs164.new_zeros((obs164.shape[0], extra))
        if terr is not None and terr.shape[-1] > 0:
            pad[:, :terr.shape[-1]] = terr
        return torch.cat((obs164, pad), dim=-1)

    t_actor, t_norm, _, t_obs_dim = _load_axis_teacher(a.teacher_ckpt, 'walk')
    t_alpha = float(ck_t.get('alpha_smooth', 0.65))
    so_t_actor = so_t_norm = None
    so_t_obs_dim = OBS_DIM_AXIS
    so_mapper = None
    if getattr(a, 'step_over_teacher_ckpt', None) is not None and a.step_over_teacher_ckpt.exists():
        so_t_actor, so_t_norm, ck_so, so_t_obs_dim = _load_axis_teacher(a.step_over_teacher_ckpt, 'step_over')
        so_kp = float(ck_so.get('arm_kp_scale', arm_kp_scale))
        so_kd = float(ck_so.get('arm_kd_scale', arm_kd_scale))
        so_elv = float(ck_so.get('elv_kp_scale', elv_kp_scale))
        if (so_kp, so_kd, so_elv) != (arm_kp_scale, arm_kd_scale, elv_kp_scale):
            so_mapper = MuscleMapper(
                struct, reg=1e-3, n_iters=a.mapper_iters, compensate_passive=True,
                arm_kp_scale=so_kp, arm_kd_scale=so_kd, elv_kp_scale=so_elv,
            ).to(dev)
            print(f'[DAC StepOverMapper] arm_kp_scale={so_kp}, arm_kd_scale={so_kd}, elv_kp_scale={so_elv}', flush=True)
    roll_t_actor = roll_t_norm = None
    roll_t_obs_dim = OBS_DIM_AXIS
    roll_mapper = None
    if a.roll_teacher_ckpt is not None and a.roll_teacher_ckpt.exists():
        roll_t_actor, roll_t_norm, ck_rl, roll_t_obs_dim = _load_axis_teacher(a.roll_teacher_ckpt, 'roll')
        rl_kp = float(ck_rl.get('arm_kp_scale', arm_kp_scale))
        rl_kd = float(ck_rl.get('arm_kd_scale', arm_kd_scale))
        rl_elv = float(ck_rl.get('elv_kp_scale', elv_kp_scale))
        if (rl_kp, rl_kd, rl_elv) != (arm_kp_scale, arm_kd_scale, elv_kp_scale):
            roll_mapper = MuscleMapper(
                struct, reg=1e-3, n_iters=a.mapper_iters, compensate_passive=True,
                arm_kp_scale=rl_kp, arm_kd_scale=rl_kd, elv_kp_scale=rl_elv,
            ).to(dev)
            print(f'[DAC RollMapper] arm_kp_scale={rl_kp}, arm_kd_scale={rl_kd}, elv_kp_scale={rl_elv}', flush=True)
    gt_t_actor = gt_t_norm = None
    gt_t_obs_dim = OBS_DIM_AXIS
    gt_mapper = None
    if a.getup_teacher_ckpt is not None and a.getup_teacher_ckpt.exists():
        gt_t_actor, gt_t_norm, ck_gt, gt_t_obs_dim = _load_axis_teacher(a.getup_teacher_ckpt, 'getup')
        gt_kp = float(ck_gt.get('arm_kp_scale', arm_kp_scale))
        gt_kd = float(ck_gt.get('arm_kd_scale', arm_kd_scale))
        gt_elv = float(ck_gt.get('elv_kp_scale', elv_kp_scale))
        if (gt_kp, gt_kd, gt_elv) != (arm_kp_scale, arm_kd_scale, elv_kp_scale):
            gt_mapper = MuscleMapper(
                struct, reg=1e-3, n_iters=a.mapper_iters, compensate_passive=True,
                arm_kp_scale=gt_kp, arm_kd_scale=gt_kd, elv_kp_scale=gt_elv,
            ).to(dev)
            print(f'[DAC GetupMapper] arm_kp_scale={gt_kp}, arm_kd_scale={gt_kd}, elv_kp_scale={gt_elv}', flush=True)
    roll_enabled = bool(a.enable_roll or ck_t.get('supports_roll', False) or (roll_t_actor is not None))
    roll_prob_eff = float(a.roll_prob) if roll_enabled else 0.0
    print(f'[DAC Teacher] arm_kp_scale={arm_kp_scale}, arm_kd_scale={arm_kd_scale}, elv_kp_scale={elv_kp_scale}, roll_enabled={roll_enabled}', flush=True)

    policy = build_flywire_dac_policy(
        ref_ckpt=a.ref_ckpt,
        dac_config_path=a.dac_config,
        connectome_path=a.connectome_path,
        arithmetic=('dense' if cuda else 'sparse'),
        decoder_hidden=a.decoder_hidden,
        decoder_layers=a.decoder_layers,
        prop_hidden=a.prop_hidden,
        terrain_dim=int(a.terrain_dim),
        seed=a.seed,
        norm_mode=a.norm_mode,
        yaw_invariant_prop=bool(a.yaw_invariant_prop),
        zero_oracle_linvel=bool(a.zero_oracle_linvel),
        postural_shunt=bool(a.postural_shunt),
    ).to(dev)
    if a.resume is not None and a.resume.exists():
        ck_res = torch.load(a.resume, map_location='cpu', weights_only=False)
        sd_res = dict(ck_res['state_dict'])
        if 'hub_m_mod' not in sd_res:
            sd_res['hub_m_mod'] = torch.zeros((len(policy.m_nodes), 1), dtype=torch.float32)
        if policy.shunt_proj is not None and 'shunt_proj.weight' not in sd_res:
            sd_res['shunt_proj.weight'] = torch.zeros_like(policy.shunt_proj.weight, device='cpu')
            sd_res['shunt_proj.bias'] = torch.full_like(policy.shunt_proj.bias, 3.5, device='cpu')
            print(f'[DAC Phase 1 Resume] Zero-drift initialized postural_shunt onto {a.resume.name}', flush=True)
        if policy.terrain_encoder is not None and 'terrain_encoder.weight' not in sd_res:
            # Zero-drift warm start when adding Stage 11 terrain+gaze input channel onto a Stage 10 checkpoint
            sd_res['terrain_encoder.weight'] = torch.zeros_like(policy.terrain_encoder.weight, device='cpu')
            print(f'[DAC Phase 1 Resume] Zero-initialized terrain_encoder ({policy.terrain_dim}-D) onto {a.resume.name}', flush=True)
        elif policy.terrain_encoder is not None and sd_res['terrain_encoder.weight'].shape[1] < policy.terrain_encoder.weight.shape[1]:
            # Zero-drift warm start when expanding 28-D -> 48-D Stage 13 tactile/Golgi/CX memory channels
            w_old = sd_res['terrain_encoder.weight']
            w_new = torch.zeros_like(policy.terrain_encoder.weight, device='cpu')
            w_new[:, :w_old.shape[1]].copy_(w_old)
            sd_res['terrain_encoder.weight'] = w_new
            print(f'[DAC Phase 1 Resume] Expanded terrain_encoder {w_old.shape[1]} -> {w_new.shape[1]}-D onto {a.resume.name}', flush=True)
        policy.load_state_dict({k: v.to(dev) for k, v in sd_res.items()}, strict=True)
        print(f'[DAC Phase 1 Resume] Loaded weights from {a.resume} (yaw_inv={policy.yaw_invariant_prop}, zero_lv={policy.zero_oracle_linvel}, shunt={policy.postural_shunt})', flush=True)
    need_terr_sensory = bool(
        policy.terrain_dim > 0
        or t_obs_dim > OBS_DIM_AXIS
        or roll_t_obs_dim > OBS_DIM_AXIS
        or gt_t_obs_dim > OBS_DIM_AXIS
    )
    terr_p_t = terr_s_t = None
    if policy.terrain_dim in (EXTRA_SENSORY_DIM, EXTRA_SENSORY_DIM_S13):
        tp = np.arange(policy.terrain_dim, dtype=np.int64)
        ts = np.ones(policy.terrain_dim, dtype=np.float32)
        for r_i in range(6):
            base_r = 4 * r_i
            tp[base_r:base_r + 4] = [base_r + 3, base_r + 2, base_r + 1, base_r]
        ts[TERRAIN_SCAN_DIM + 1] = -1.0  # flip gaze_yaw
        if policy.terrain_dim >= EXTRA_SENSORY_DIM_S13:
            for k in range(6):
                tp[28 + k] = 34 + k
                tp[34 + k] = 28 + k
            for k_lat in (30, 33, 36, 39):
                ts[k_lat] = -1.0
            tp[40], tp[41] = 41, 40
            tp[42], tp[43] = 43, 42
            tp[46], tp[47] = 47, 46
        terr_p_t = torch.from_numpy(tp).to(dev)
        terr_s_t = torch.from_numpy(ts).to(dev)
    policy.codec.to(dev)
    rm_maps = build_raw2304_act700_mirror_maps(model, key_ids)
    raw_p_t = torch.from_numpy(rm_maps['raw2304_perm']).to(dev)
    raw_s_t = torch.from_numpy(rm_maps['raw2304_sign']).to(dev)
    d_p_t = torch.from_numpy(rm_maps['d378_perm']).to(dev)
    d_s_t = torch.from_numpy(rm_maps['d378_sign']).to(dev)
    act700_p_t = torch.from_numpy(rm_maps['act700_perm']).to(dev)
    dac_cfg_dict = json.loads(Path(a.dac_config).read_text())
    u_lut_lat, u_lut_turn = build_dac_u_mirror_lut(dac_cfg_dict, device=dev)
    # Always symmetrize mean/scale buffers cleanly so no asymmetric L/R mocap bias persists
    symmetrize_raw2289_norm_(policy, raw_p_t, raw_s_t)
    if a.mirror_augment:
        print('[DAC Mirror] Enabled exact L/R mirror-paired DAgger loss + symmetrized norm', flush=True)
    # Phase 1 trains downstream H->L_post->M, reflex P->L_prop->M, and readout->700 decoder;
    # keep upstream S->L_pre->U parameters frozen for Phase 2 sensory/vision training.
    upstream_prefixes = ('vision_encoder.', 'raw_gain_lpre', 'bias_lpre', 'raw_gain_u', 'bias_u')
    for nm, prm in policy.named_parameters():
        prm.requires_grad_(not nm.startswith(upstream_prefixes))
    trainable = [p for p in policy.parameters() if p.requires_grad]

    ncon_tpl = 256 if a.arena_model else 128
    njmax_tpl = 768 if a.arena_model else 512
    wm, _ = put_pinned_model(model, mjw, wp)
    q_maps = build_qpos_qvel_mirror_maps(model)
    zt = np.load(a.templates_npz, allow_pickle=False)
    n_walk_base = min(64, int(zt['n_walk']) if 'n_walk' in zt.files else len(zt['qpos']))
    template_arrays, first = None, None
    n_walk_tpl = 0
    for row_i in range(n_walk_base):
        q_row = zt['qpos'][row_i]
        v_row = zt['qvel'][row_i]
        a_row = zt['act'][row_i] if 'act' in zt.files else 0.05
        qm_row, vm_row = mirror_qpos_qvel(q_row, v_row, q_maps)
        for qp_cur, qv_cur in ((q_row, v_row), (qm_row, vm_row)):
            d = mujoco.MjData(model)
            _set_mj_human_state(model, d, qp_cur, qv_cur, act_v=a_row, floor_z=floor_z_init)
            one = mjw.put_data(model, d, nworld=1, nconmax=ncon_tpl, njmax=njmax_tpl)
            wp.synchronize()
            arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
            template_arrays = {nm: [v] for nm, v in arrays.items()} if template_arrays is None else {
                nm: template_arrays[nm] + [arrays[nm]] for nm in arrays
            }
            first = first or d
            n_walk_tpl += 1
    templates = {nm: torch.cat(v) for nm, v in template_arrays.items()}
    n_stand_tpl = 0
    if a.omni_clips_npz is not None and a.omni_clips_npz.exists():
        zo_st = np.load(a.omni_clips_npz, allow_pickle=True)
        rgs_st = json.loads(str(zo_st['ranges'].item() if hasattr(zo_st['ranges'], 'item') else zo_st['ranges']))
        st_rows = [it for it in rgs_st if str(it.get('clip', '')) == 'stand_to_walk']
        if st_rows:
            rs_s, re_s = int(st_rows[0]['start']), int(st_rows[0]['end'])
            fids_s = np.linspace(rs_s, min(re_s - 1, rs_s + 20), 12, dtype=int)
            for k_st, fi_st in enumerate(fids_s):
                q_s = zo_st['qpos'][int(fi_st)]
                v_s = np.zeros_like(zo_st['qvel'][int(fi_st)]) if (k_st % 2 == 0) else zo_st['qvel'][int(fi_st)]
                qm_s, vm_s = mirror_qpos_qvel(q_s, v_s, q_maps)
                for qp_cur, qv_cur in ((q_s, v_s), (qm_s, vm_s)):
                    d = mujoco.MjData(model)
                    _set_mj_human_state(model, d, qp_cur, qv_cur, act_v=0.05, floor_z=floor_z_init)
                    one = mjw.put_data(model, d, nworld=1, nconmax=ncon_tpl, njmax=njmax_tpl)
                    wp.synchronize()
                    arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
                    template_arrays = {nm: template_arrays[nm] + [arrays[nm]] for nm in arrays}
                    n_stand_tpl += 1
    floor_z_tpl = float(model.geom_pos[model.geom('floor').id, 2])
    q_sym_st, v_sym_st = build_symmetric_stand_qpos(model, q_maps, floor_z=floor_z_tpl)
    for _ in range(12):
        d = mujoco.MjData(model)
        _set_mj_human_state(model, d, q_sym_st, v_sym_st, act_v=0.05, floor_z=floor_z_init)
        one = mjw.put_data(model, d, nworld=1, nconmax=ncon_tpl, njmax=njmax_tpl)
        wp.synchronize()
        arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
        template_arrays = {nm: template_arrays[nm] + [arrays[nm]] for nm in arrays}
        n_stand_tpl += 1
    n_fallen_tpl = 0
    fallen_supine_local, fallen_prone_local, fallen_side_local = [], [], []
    fallen_flat_local, fallen_mid_local = [], []
    has_getup_mocap = bool(a.getup_clips_npz is not None and a.getup_clips_npz.exists())
    has_getup_support = bool(has_getup_mocap or (gt_t_actor is not None))
    if a.recoverable_falls:
        all_fl = _build_settled_fallen_templates(model, q_maps, floor_z=floor_z_init, n_base=None)
        fallen_list = all_fl if has_getup_support else [x for x in all_fl if x[2] == 'squat']
        for q_fl, v_fl, fl_kind in fallen_list:
            d = mujoco.MjData(model)
            _set_mj_human_state(model, d, q_fl, v_fl, act_v=0.05, floor_z=floor_z_init)
            one = mjw.put_data(model, d, nworld=1, nconmax=ncon_tpl, njmax=njmax_tpl)
            wp.synchronize()
            arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
            template_arrays = {nm: template_arrays[nm] + [arrays[nm]] for nm in arrays}
            if fl_kind == 'supine':
                fallen_supine_local.append(n_fallen_tpl)
                fallen_flat_local.append(n_fallen_tpl)
            elif fl_kind == 'supine_roll':
                fallen_flat_local.append(n_fallen_tpl)
            elif fl_kind == 'prone':
                fallen_prone_local.append(n_fallen_tpl)
                fallen_flat_local.append(n_fallen_tpl)
                fallen_flat_local.append(n_fallen_tpl)
                fallen_flat_local.append(n_fallen_tpl)
            elif fl_kind == 'side':
                fallen_side_local.append(n_fallen_tpl)
                fallen_flat_local.append(n_fallen_tpl)
            else:
                fallen_mid_local.append(n_fallen_tpl)
            n_fallen_tpl += 1
        if has_getup_mocap:
            z_g2 = np.load(a.getup_clips_npz, allow_pickle=True)
            g2_rgs = json.loads(str(z_g2['ranges'].item() if hasattr(z_g2['ranges'], 'item') else z_g2['ranges']))
            for it_g2 in g2_rgs:
                s_g2, e_g2 = int(it_g2['start']), int(it_g2['end'])
                span_hi = max(s_g2, s_g2 + int(0.82 * (e_g2 - s_g2)))
                for fi_g2 in np.linspace(s_g2, span_hi, 4, dtype=int):
                    qg0, vg0 = z_g2['qpos'][int(fi_g2)], z_g2['qvel'][int(fi_g2)]
                    qgm, vgm = mirror_qpos_qvel(qg0, vg0, q_maps)
                    for q_gc_cur, v_gc_cur in ((qg0, vg0), (qgm, vgm)):
                        d = mujoco.MjData(model)
                        _set_mj_human_state(model, d, q_gc_cur, v_gc_cur, act_v=0.05, floor_z=floor_z_init)
                        pz_g2 = float(d.xpos[body_id['pelvis'], 2]) - floor_z_init
                        one = mjw.put_data(model, d, nworld=1, nconmax=ncon_tpl, njmax=njmax_tpl)
                        wp.synchronize()
                        arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
                        template_arrays = {nm: template_arrays[nm] + [arrays[nm]] for nm in arrays}
                        if pz_g2 < 0.34:
                            fallen_flat_local.append(n_fallen_tpl)
                        else:
                            fallen_mid_local.append(n_fallen_tpl)
                        n_fallen_tpl += 1
    templates = {nm: torch.cat(v) for nm, v in template_arrays.items()}
    print(f'[DAC Templates] walk={n_walk_tpl}, stand_to_walk_mirrored_rsi={n_stand_tpl}, fallen_rsi={n_fallen_tpl}', flush=True)

    n = a.worlds
    wd = mjw.put_data(model, first, nworld=n, nconmax=ncon_tpl, njmax=njmax_tpl)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=2_000_000_000)

    sched_len = max(int(a.horizon), 400) + 75
    recent_imp_sched = torch.zeros((n, sched_len, 3), dtype=torch.float32, device=dev)
    body_oh_sched = torch.zeros((n, sched_len, 4), dtype=torch.float32, device=dev)

    def make_sched(i: int, push_prob: float | None = None):
        p_use = float(a.push_prob) if push_prob is None else float(push_prob)
        force = np.zeros((sched_len, 3), dtype=np.float64)
        bodies = ['thoracic1'] * len(force)
        if rng.random() < p_use and a.horizon > 160:
            n_p = int(rng.choice((1, 2)))
            t_p = int(rng.integers(75, min(260, a.horizon - 30)))
            for _ in range(n_p):
                if t_p >= a.horizon - 20:
                    break
                if rng.random() < 0.16:
                    # Stage 13: Sarlacc tentacle tug-of-war (sustained 1.1-1.9 s ankle pull + downward drag)
                    bname = str(rng.choice(('calcn_r', 'calcn_l')))
                    dur = int(rng.integers(55, 96))
                    strength = float(rng.uniform(170.0, 235.0))
                    ang = float(rng.uniform(-math.pi, math.pi))
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                    force[t_p:t_p + dur, 2] = -65.0
                elif a.recoverable_falls and rng.random() < 0.22:
                    bname, dur, strength = str(rng.choice(('head_neck', 'thoracic1'))), int(rng.integers(6, 13)), float(rng.uniform(210.0, 340.0))
                    ang = float(rng.uniform(-math.pi, math.pi))
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                elif rng.random() < 0.52:
                    bname, dur, strength = 'head_neck', int(rng.integers(4, 10)), float(rng.uniform(130.0, 220.0))
                    ang = float(rng.uniform(math.pi - 0.45, math.pi + 0.45)) if rng.random() < 0.55 else float(rng.uniform(-math.pi, math.pi))
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                else:
                    bname, dur, strength = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r'))), int(rng.integers(8, 22)), float(rng.uniform(70.0, 170.0))
                    ang = float(rng.uniform(-math.pi, math.pi))
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                bodies[t_p:t_p + dur] = [bname] * dur
                t_p += dur + int(rng.integers(140, 260))
        rimp, _, boh = _schedule_aux_v3(force, bodies)
        recent_imp_sched[i] = torch.from_numpy(rimp).to(dev)
        body_oh_sched[i] = torch.from_numpy(boh).to(dev)
        bids = np.asarray([body_id[b] for b in bodies], dtype=np.int64)
        return torch.from_numpy(force).to(dev, dtype=torch.float32), torch.from_numpy(bids).to(dev)

    is_eval_mode = [False]
    cmd4_ref = [None]
    eval_quiet_mask_ref = [None]
    eval_roll_mask_ref = [None]
    roll_bar_xy = torch.zeros((n, 4), device=dev, dtype=torch.float32)
    eval_fallen_idx = [-1] * n
    roll_grace_buf = torch.zeros((n,), device=dev, dtype=torch.bool)
    world_is_fallen = torch.zeros((n,), device=dev, dtype=torch.bool)
    flat_gt_t = torch.as_tensor(fallen_flat_local, device=dev, dtype=torch.int64) if fallen_flat_local else None
    mid_gt_t = torch.as_tensor(fallen_mid_local, device=dev, dtype=torch.int64) if fallen_mid_local else None
    arena_curr = (
        ArenaWarpCurriculum(model, n, dev, floor_z=floor_z_init)
        if (ArenaWarpCurriculum is not None and a.arena_model and (a.arena_curriculum or roll_enabled))
        else None
    )

    def _choose_tpl(idx):
        w_t = torch.randint(0, n_walk_tpl, (len(idx),), device=dev)
        world_is_fallen[idx] = False
        if is_eval_mode[0]:
            out_ev = w_t.clone()
            if eval_quiet_mask_ref[0] is not None and n_stand_tpl > 0:
                s_t = torch.randint(n_walk_tpl, n_walk_tpl + n_stand_tpl, (len(idx),), device=dev)
                out_ev = torch.where(eval_quiet_mask_ref[0][idx], s_t, out_ev)
            if n_fallen_tpl > 0:
                fa_lo_ev = n_walk_tpl + n_stand_tpl
                for pos_i, wi in enumerate(idx.tolist()):
                    ft_local = eval_fallen_idx[wi]
                    if ft_local >= 0:
                        out_ev[pos_i] = fa_lo_ev + (ft_local % n_fallen_tpl)
                        roll_grace_buf[wi] = True
                        world_is_fallen[wi] = True
            return out_ev
        if n_stand_tpl == 0 or cmd4_ref[0] is None:
            return w_t
        c_sub = cmd4_ref[0][idx]
        s_t = torch.randint(n_walk_tpl, n_walk_tpl + n_stand_tpl, (len(idx),), device=dev)
        is_stand = (c_sub[:, 0].abs() < 0.10) & (c_sub[:, 1].abs() < 0.10) & (c_sub[:, 2].abs() < 0.12)
        is_walk_st = (c_sub[:, 0] >= 0.35) & (c_sub[:, 0] <= 1.38) & (c_sub[:, 3] > -0.04)
        use_stand = (is_stand & (torch.rand((len(idx),), device=dev) < 0.85)) | (is_walk_st & (torch.rand((len(idx),), device=dev) < 0.40))
        out_t = torch.where(use_stand, s_t, w_t)
        if a.recoverable_falls and n_fallen_tpl > 0 and has_getup_support and float(a.getup_prob) > 0.0:
            fa_lo = n_walk_tpl + n_stand_tpl
            p_fl = float(a.getup_prob)
            # Do NOT gate by stale previous-episode cmd4 (fixes 40% get-up starvation!)
            use_fl = torch.rand((len(idx),), device=dev) < p_fl
            if flat_gt_t is not None and mid_gt_t is not None:
                pick_fl = torch.rand((len(idx),), device=dev) < 0.85
                fl_k = torch.where(
                    pick_fl,
                    flat_gt_t[torch.randint(0, len(flat_gt_t), (len(idx),), device=dev)],
                    mid_gt_t[torch.randint(0, len(mid_gt_t), (len(idx),), device=dev)],
                )
            else:
                fl_k = torch.randint(0, n_fallen_tpl, (len(idx),), device=dev)
            out_t = torch.where(use_fl, fa_lo + fl_k, out_t)
            roll_grace_buf[idx] |= use_fl
            world_is_fallen[idx] = use_fl
        return out_t

    f0, b0 = zip(*[make_sched(i) for i in range(n)])
    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=key_ids, pelvis=helper.root, upper=helper.upper, floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=torch.as_tensor(cmd_vec, device=dev, dtype=torch.float32).unsqueeze(0).expand(n, -1).contiguous(),
        horizons=torch.full((n,), a.horizon, device=dev, dtype=torch.int64),
        choose_templates=_choose_tpl,
        force=torch.stack(f0), force_body=torch.stack(b0),
        choose_schedules=lambda idx: (
            lambda items: (torch.stack([x[0] for x in items]), torch.stack([x[1] for x in items]))
        )([make_sched(i) for i in idx.tolist()]),
        use_cuda_graph=bool(cuda and a.cloud_unthrottled),
        pacer=GentleGpuPacer(torch, wp, enabled=(cuda and not a.cloud_unthrottled), pause_ms=a.pause_ms, substep_pause_ms=a.substep_pause_ms),
        substep_chunk=5,
    )
    backend.roll_grace_mask = roll_grace_buf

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
    com_live = wp.to_torch(wd.subtree_com)[:, body_id['pelvis']]
    floor_z = float(first.geom_xpos[model.geom('floor').id, 2])
    tr_id, cr_id, tl_id, cl_id = body_id['toes_r'], body_id['calcn_r'], body_id['toes_l'], body_id['calcn_l']
    pel_bid = body_id['pelvis']
    neck_fe_qadr = int(model.jnt_qposadr[model.joint('T1_head_neck_FE').id])
    support_tr = StanceSupportTracker(nworld=n, floor_z=floor_z, device=dev)
    g_idx = natural_gait_indices(struct, helper, body_id)
    foot_bids_dac = [body_id['calcn_r'], body_id['toes_r'], body_id['calcn_l'], body_id['toes_l']]
    hand_bids_dac = [body_id['hand_r'], body_id['hand_l']]
    leg_r_np_dac, leg_l_np_dac = get_leg_actuator_indices(model)
    leg_r_t_dac = torch.from_numpy(leg_r_np_dac).to(dev)
    leg_l_t_dac = torch.from_numpy(leg_l_np_dac).to(dev)
    cx_mem_dac = CentralComplexHazardMemoryGPU(n, dev)
    prev_fpos_dac = torch.zeros((n, 4, 3), device=dev, dtype=torch.float32)
    prev_fvel_dac = torch.zeros((n, 4, 3), device=dev, dtype=torch.float32)
    prev_yaw_dac = torch.zeros((n,), device=dev, dtype=torch.float32)

    def _sample_terrain_gaze(raw_adj_t: torch.Tensor, is_roll_or_down: torch.Tensor | None = None) -> torch.Tensor | None:
        if not need_terr_sensory:
            return None
        if arena_curr is not None:
            t24 = arena_curr.sample_lookdown_heightmap_gpu(
                wp, wd, qpos_live, support_tr.support_z, qpos_live[:, neck_fe_qadr].float(),
            )
        else:
            t24 = torch.zeros((n, TERRAIN_SCAN_DIM), device=dev, dtype=torch.float32)
        t_now = backend.ticks.clamp_max(backend.force.shape[1] - 1)
        t_ahead = (backend.ticks + 12).clamp_max(backend.force.shape[1] - 1)
        f_now = backend.force[backend.rows, t_now]
        f_ahead = backend.force[backend.rows, t_ahead]
        f_vec = torch.where(f_now.norm(dim=-1, keepdim=True) > 10.0, f_now, f_ahead)
        f_mag = torch.hypot(f_vec[:, 0], f_vec[:, 1])
        hn = torch.hypot(raw_adj_t[:, 1], raw_adj_t[:, 3]).clamp_min(1e-6)
        ch, sh = raw_adj_t[:, 1] / hn, raw_adj_t[:, 3] / hn
        # Swatter approaches from opposite of applied push force; visible only in front/side FOV
        a_ex = ch * (-f_vec[:, 0]) + sh * (-f_vec[:, 1])
        a_ey = -sh * (-f_vec[:, 0]) + ch * (-f_vec[:, 1])
        sw_vis = (f_mag > 15.0) & (a_ex > -0.35 * f_mag)
        sw_alert = torch.stack((
            sw_vis.float(),
            (a_ex / f_mag.clamp_min(1.0)).clamp_min(0.45),
            a_ey / f_mag.clamp_min(1.0),
        ), dim=-1)
        if arena_curr is not None:
            g4 = arena_curr.sample_gaze_cue_gpu(
                qpos_live, support_tr.support_z, t24,
                is_roll_or_down=is_roll_or_down, swatter_xy_alert=sw_alert,
            )
        else:
            g4 = torch.zeros((n, GAZE_DIM), device=dev, dtype=torch.float32)
            g4[:, 0] = -0.05
            g4[:, 1] = torch.where(sw_vis, torch.atan2(sw_alert[:, 2], sw_alert[:, 1]).clamp(-0.28, 0.28), g4[:, 1])
            g4[:, 3] = sw_vis.float()
            if is_roll_or_down is not None:
                g4[:, 0] = torch.where(is_roll_or_down, torch.full_like(g4[:, 0], -0.40), g4[:, 0])
                g4[:, 1] = torch.where(is_roll_or_down, torch.zeros_like(g4[:, 1]), g4[:, 1])
        if max(policy.terrain_dim, t_obs_dim - OBS_DIM_AXIS, roll_t_obs_dim - OBS_DIM_AXIS, gt_t_obs_dim - OBS_DIM_AXIS) >= EXTRA_SENSORY_DIM_S13:
            cur_fp = xpos_live[:, foot_bids_dac, :].float()
            tac16 = sample_tactile_and_golgi_gpu(
                wp, wd, ch, sh, foot_bids_dac, hand_bids_dac, leg_r_t_dac, leg_l_t_dac,
                support_tr.support_z, prev_foot_pos=prev_fpos_dac, prev_foot_vel=prev_fvel_dac,
            )
            cur_fv = (cur_fp - prev_fpos_dac) * 50.0
            prev_fpos_dac.copy_(cur_fp); prev_fvel_dac.copy_(cur_fv)
            cur_yw = torch.atan2(sh, ch)
            dyw = torch.atan2(torch.sin(cur_yw - prev_yaw_dac), torch.cos(cur_yw - prev_yaw_dac))
            prev_yaw_dac.copy_(cur_yw)
            mem4 = cx_mem_dac.step(t24, tac16, dyaw=dyw)
            return torch.cat((t24, g4, tac16, mem4), dim=-1)
        return torch.cat((t24, g4), dim=-1)

    a_filt_t = torch.zeros((n, ACT_DIM), device=dev, dtype=torch.float32)
    mem_state = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)
    cmd4_tgt = sample_axis_commands(n, rng, dev, roll_prob=roll_prob_eff)
    cmd4_ref[0] = cmd4_tgt
    roll_seq_tick = torch.full((n,), -1, device=dev, dtype=torch.int64)
    roll_recov_streak = torch.zeros((n,), device=dev, dtype=torch.int64)
    down_ticks_buf = torch.zeros((n,), device=dev, dtype=torch.int64)
    up_streak_buf = torch.zeros((n,), device=dev, dtype=torch.int64)
    in_getup_mode = torch.zeros((n,), device=dev, dtype=torch.bool)
    u_bin_cur, _, cmd4_q_cur = policy.codec.encode_cmd4(cmd4_tgt)
    cmd_switch_ticks = torch.from_numpy(rng.integers(110, 190, size=n)).to(dev)
    world_use_teacher = np.zeros((n,), dtype=bool)
    cur_beta = [1.0 if int(a.teacher_warmup_iters) > 0 else float(a.dagger_beta_start)]

    def _assign_cmd_rows(idx, c_new: torch.Tensor) -> None:
        is_rl = c_new[:, 3] < -0.20
        roll_seq_tick[idx] = torch.where(is_rl, torch.zeros_like(roll_seq_tick[idx]), torch.full_like(roll_seq_tick[idx], -1))
        roll_recov_streak[idx] = 0
        roll_grace_buf[idx] = False
        app = torch.tensor([1.80, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32).unsqueeze(0).expand(len(idx), -1)
        c_use = torch.where(is_rl.unsqueeze(-1), app, c_new)
        ub_new, _, cq_new = policy.codec.encode_cmd4(c_use)
        cmd4_tgt[idx] = c_use
        u_bin_cur[idx] = ub_new
        cmd4_q_cur[idx] = cq_new

    _assign_cmd_rows(torch.arange(n, device=dev, dtype=torch.int64), cmd4_tgt.clone())

    def _foot_z4():
        return torch.stack((
            xpos_live[:, tr_id, 2], xpos_live[:, cr_id, 2],
            xpos_live[:, tl_id, 2], xpos_live[:, cl_id, 2],
        ), dim=-1)

    def _fc4():
        return _foot_z4() - support_tr.support_z.unsqueeze(-1)

    def _adj_raw(raw: torch.Tensor) -> torch.Tensor:
        out = raw.clone()
        out[:, 0] = out[:, 0] - (support_tr.support_z - floor_z)
        return out

    def _raw2314(raw):
        t_c = backend.ticks.clamp_max(backend.force.shape[1] - 1)
        return torch.cat((raw, backend.force[backend.rows, t_c], recent_imp_sched[backend.rows, t_c], body_oh_sched[backend.rows, t_c]), dim=1)

    def _reset_local(idx, *, resample_cmd: bool = True):
        a_filt_t[idx] = qdes_to_actions(qpos_live[idx][:, indep_q_t].float(), q_def_t, pos_span_t, neg_span_t)
        mem_state[idx] = 0.0
        down_ticks_buf[idx] = 0
        up_streak_buf[idx] = 0
        in_getup_mode[idx] = world_is_fallen[idx]
        support_tr.reset(idx)
        cx_mem_dac.reset(idx)
        prev_fpos_dac[idx] = xpos_live[idx][:, foot_bids_dac, :].float()
        prev_fvel_dac[idx] = 0.0
        roll_bar_xy[idx] = 0.0
        if arena_curr is not None:
            if is_eval_mode[0]:
                if eval_roll_mask_ref[0] is not None:
                    ev_r_loc = idx[eval_roll_mask_ref[0][idx]]
                    ev_non_r = idx[~eval_roll_mask_ref[0][idx]]
                    if len(ev_non_r):
                        arena_curr.configure_worlds(wp, mjw, wm, wd, ev_non_r, torch.zeros((len(ev_non_r),), device=dev, dtype=torch.int64), rng)
                    if len(ev_r_loc):
                        bar_info = arena_curr.configure_double_bar_roll(wp, mjw, wm, wd, ev_r_loc, dist_ahead=3.00, bar_bottom_z=1.25, lower_bar_top_z=0.32, with_corridor_walls=True)
                        if bar_info is not None:
                            roll_bar_xy[ev_r_loc] = bar_info
                else:
                    kinds = torch.zeros((len(idx),), device=dev, dtype=torch.int64)
                    arena_curr.configure_worlds(wp, mjw, wm, wd, idx, kinds, rng)
            elif a.arena_curriculum:
                p_ar = float(a.arena_prob)
                r_ar = rng.random(len(idx))
                # Stage 15 6-mode non-flat mix: 50% straight stairs (26% up/down + 24% descent!), 14% curbs+mines, 14% rough rocks+mines, 12% loose scree+mines, 10% curved hills
                kinds_np = np.where(
                    r_ar < 0.26 * p_ar, 1,
                    np.where(
                        r_ar < 0.40 * p_ar, 2,
                        np.where(
                            r_ar < 0.54 * p_ar, 3,
                            np.where(
                                r_ar < 0.66 * p_ar, 4,
                                np.where(r_ar < 0.76 * p_ar, 5, np.where(r_ar < p_ar, 6, 0)),
                            ),
                        ),
                    ),
                )
                kinds = torch.from_numpy(kinds_np.astype(np.int64)).to(dev)
                fl_m = world_is_fallen[idx]
                kinds = torch.where(fl_m, torch.zeros_like(kinds), kinds)
                # Reserve 12% flat physical-bar roll resets BEFORE arena_prob overwrites them!
                if roll_enabled:
                    pre_rl = (~fl_m) & (torch.rand((len(idx),), device=dev) < 0.12)
                    kinds = torch.where(pre_rl, torch.zeros_like(kinds), kinds)
                arena_curr.configure_worlds(wp, mjw, wm, wd, idx, kinds, rng)
                support_tr.reset(idx, init_z=arena_curr.spawn_surface_z[idx])
                if bool(fl_m.any()):
                    fl_idx = idx[fl_m]
                    uneven_sel = fl_idx[torch.rand((len(fl_idx),), device=dev) < 0.72]
                    if len(uneven_sel):
                        sp_z_u = arena_curr.configure_uneven_getup(wp, mjw, wm, wd, uneven_sel, rng)
                        support_tr.reset(uneven_sel, init_z=sp_z_u)
        if resample_cmd:
            c_new = sample_axis_commands(len(idx), rng, dev, roll_prob=roll_prob_eff)
            if arena_curr is not None and a.arena_curriculum and not is_eval_mode[0]:
                ar_mask = arena_curr.world_kind[idx] > 0
                if bool(ar_mask.any()):
                    n_ar = int(ar_mask.sum())
                    ar_k = arena_curr.world_kind[idx[ar_mask]]
                    is_rgh = (ar_k == 3) | (ar_k == 4)
                    is_stp = (ar_k == 1) | (ar_k == 2)
                    is_hill = (ar_k == 5)
                    is_desc = (ar_k == 6)
                    tier_u = rng.choice([0.62, 0.95, 1.38], size=n_ar, p=[0.35, 0.45, 0.20]).astype(np.float32)
                    vf_tier = torch.from_numpy(tier_u).to(dev)
                    vf_ar = torch.where(
                        is_desc,
                        torch.from_numpy(rng.uniform(0.56, 0.78, size=n_ar).astype(np.float32)).to(dev),
                        torch.where(is_rgh, torch.from_numpy(rng.uniform(0.66, 0.92, size=n_ar).astype(np.float32)).to(dev), torch.where(is_hill, vf_tier.clamp(0.76, 1.42), vf_tier.clamp(0.62, 1.15))),
                    )
                    hc_ar = torch.where(
                        is_desc,
                        torch.full_like(vf_ar, -0.095),
                        torch.where(is_stp | is_rgh, torch.full_like(vf_ar, 0.054), torch.zeros_like(vf_ar)),
                    )
                    comb_ar = torch.from_numpy((rng.random(n_ar) < 0.45)).to(dev) & (~is_desc)
                    vl_ar = torch.where(comb_ar, torch.from_numpy(rng.uniform(-0.32, 0.32, size=n_ar).astype(np.float32)).to(dev), torch.zeros_like(vf_ar))
                    yr_ar = torch.where(comb_ar, torch.from_numpy(rng.uniform(-0.78, 0.78, size=n_ar).astype(np.float32)).to(dev), torch.zeros_like(vf_ar))
                    c_new[ar_mask] = torch.stack((vf_ar, vl_ar, yr_ar, hc_ar), dim=-1)
            if bool(world_is_fallen[idx].any()):
                n_fl_c = int(world_is_fallen[idx].sum())
                # Randomize ALL 4 command axes incl. hc on fallen worlds so P -| H postural shunt learns command-invariant get-up!
                vf_fl = torch.from_numpy(rng.uniform(0.35, 1.35, size=n_fl_c).astype(np.float32)).to(dev)
                vl_fl = torch.where(
                    torch.rand((n_fl_c,), device=dev) < 0.45,
                    torch.zeros_like(vf_fl),
                    torch.from_numpy(rng.uniform(-0.80, 0.80, size=n_fl_c).astype(np.float32)).to(dev),
                )
                yr_fl = torch.where(
                    torch.rand((n_fl_c,), device=dev) < 0.40,
                    torch.zeros_like(vf_fl),
                    torch.from_numpy(rng.uniform(-0.95, 0.95, size=n_fl_c).astype(np.float32)).to(dev),
                )
                hc_choices = torch.from_numpy(rng.choice([0.0, 0.054, -0.095, -0.16, -0.23], size=n_fl_c, p=[0.45, 0.20, 0.15, 0.10, 0.10]).astype(np.float32)).to(dev)
                c_fl = torch.stack((vf_fl, vl_fl, yr_fl, hc_choices), dim=-1)
                canon_m = torch.rand((n_fl_c,), device=dev) < 0.35
                c_fl[canon_m] = torch.tensor([0.65, 0.0, 0.0, 0.0], device=dev)
                c_new[world_is_fallen[idx]] = c_fl
            _assign_cmd_rows(idx, c_new)
            cmd_switch_ticks[idx] = torch.from_numpy(rng.integers(110, 190, size=len(idx))).to(dev)
            if roll_enabled and arena_curr is not None and not is_eval_mode[0]:
                rl_bar_m = (roll_seq_tick[idx] == 0) & (arena_curr.world_kind[idx] == 0) & (~world_is_fallen[idx])
                if bool(rl_bar_m.any()):
                    rl_idx = idx[rl_bar_m]
                    bar_info = arena_curr.configure_double_bar_roll(wp, mjw, wm, wd, rl_idx, dist_ahead=3.00, bar_bottom_z=1.25, lower_bar_top_z=0.32, with_corridor_walls=True)
                    if bar_info is not None:
                        roll_bar_xy[rl_idx] = bar_info
        for i_w in idx.tolist():
            world_use_teacher[i_w] = bool(rng.random() < cur_beta[0])

    getup_eval_enabled = bool(a.recoverable_falls and fallen_supine_local and fallen_prone_local)
    all_idx = torch.arange(n, device=dev, dtype=torch.int64)
    eval_profiles = list(DET_EVAL_PROFILES) + ([ROLL_EVAL_PROFILE] if roll_enabled else []) + (list(GETUP_EVAL_PROFILES) if getup_eval_enabled else [])
    n_prof = len(eval_profiles)
    prof_idx_map = {p[0]: i for i, p in enumerate(eval_profiles)}
    push_prof_idx = prof_idx_map['push_walk']
    frontal_jab_prof_idx = prof_idx_map.get('frontal_jab', -1)
    step_over_prof_idx = prof_idx_map.get('step_over', -1)
    roll_prof_idx = prof_idx_map.get('double_bar_roll', -1) if roll_enabled else -1
    getup_supine_prof_idx = prof_idx_map.get('getup_supine', -1) if getup_eval_enabled else -1
    getup_prone_prof_idx = prof_idx_map.get('getup_prone', -1) if getup_eval_enabled else -1
    getup_side_prof_idx = prof_idx_map.get('getup_side', -1) if getup_eval_enabled else -1

    def _run_det_dac_eval(*, silence_hubs: bool = False, n_ticks: int | None = None, eval_start_tick: int = 60, restore_train: bool = True) -> dict:
        if n_ticks is None:
            n_ticks = 400 if (getup_eval_enabled or a.recoverable_falls) else (280 if roll_enabled else 300)
        prev_beta = cur_beta[0]
        cur_beta[0] = 0.0
        recent_imp_sched.zero_()
        body_oh_sched.zero_()
        roll_grace_buf.zero_()
        prof_id = np.arange(n) % n_prof
        eval_roll_mask_ref[0] = torch.as_tensor(prof_id == roll_prof_idx, device=dev, dtype=torch.bool) if roll_enabled else None
        for wi in range(n):
            eval_fallen_idx[wi] = -1
        push_scheds = torch.zeros((n, sched_len, 3), device=dev, dtype=torch.float32)
        push_bids = torch.full((n, sched_len), body_id['thoracic1'], device=dev, dtype=torch.int64)
        for i_w in range(n):
            pname, vf, vl, yr, hc, fmag = eval_profiles[prof_id[i_w]]
            if pname == 'double_bar_roll':
                cmd4_tgt[i_w] = torch.tensor([1.80, 0.0, 0.0, 0.0], device=dev)
            else:
                cmd4_tgt[i_w] = torch.tensor([vf, vl, yr, hc], device=dev)
            if getup_eval_enabled:
                if pname == 'getup_supine' and fallen_supine_local:
                    eval_fallen_idx[i_w] = fallen_supine_local[i_w % len(fallen_supine_local)]
                elif pname == 'getup_prone' and fallen_prone_local:
                    eval_fallen_idx[i_w] = fallen_prone_local[i_w % len(fallen_prone_local)]
                elif pname == 'getup_side' and fallen_side_local:
                    eval_fallen_idx[i_w] = fallen_side_local[i_w % len(fallen_side_local)]
            if fmag > 0.0:
                f_np = np.zeros((sched_len, 3), dtype=np.float64)
                b_lp = ['thoracic1'] * len(f_np)
                f_np[45:52, 0] = fmag
                f_np[45:52, 1] = 0.35 * fmag
                b_lp[45:52] = ['thoracic1'] * 7
                rimp, _, boh = _schedule_aux_v3(f_np, b_lp)
                recent_imp_sched[i_w] = torch.from_numpy(rimp).to(dev)
                body_oh_sched[i_w] = torch.from_numpy(boh).to(dev)
                push_scheds[i_w] = torch.from_numpy(f_np).to(dev, dtype=torch.float32)
                push_bids[i_w] = torch.as_tensor([body_id[b] for b in b_lp], device=dev, dtype=torch.int64)
            elif fmag < 0.0:
                f_np = np.zeros((sched_len, 3), dtype=np.float64)
                b_lp = ['thoracic1'] * len(f_np)
                f_np[60:68, 0] = fmag
                b_lp[60:68] = ['head_neck'] * 8
                rimp, _, boh = _schedule_aux_v3(f_np, b_lp)
                recent_imp_sched[i_w] = torch.from_numpy(rimp).to(dev)
                body_oh_sched[i_w] = torch.from_numpy(boh).to(dev)
                push_scheds[i_w] = torch.from_numpy(f_np).to(dev, dtype=torch.float32)
                push_bids[i_w] = torch.as_tensor([body_id[b] for b in b_lp], device=dev, dtype=torch.int64)
        ub_ev, _, cq_ev = policy.codec.encode_cmd4(cmd4_tgt)
        u_bin_cur.copy_(ub_ev)
        cmd4_q_cur.copy_(cq_ev)
        u_roll_trig, _, _ = policy.codec.encode_cmd4(torch.tensor([[1.80, 0.0, 0.0, -0.23]], device=dev))
        u_roll_rec, _, _ = policy.codec.encode_cmd4(torch.tensor([[1.05, 0.0, 0.0, 0.0]], device=dev))

        # Evaluate slow_walk and half of normal_walk from symmetric standstill (quiet-start walk fidelity)
        quiet_eval_np = (prof_id == 0) | (prof_id == 1) | ((prof_id == 2) & ((np.arange(n) // n_prof) % 2 == 0))
        eval_quiet_mask_ref[0] = torch.as_tensor(quiet_eval_np, device=dev, dtype=torch.bool)
        backend.force.copy_(push_scheds)
        backend.force_body.copy_(push_bids)
        is_eval_mode[0] = True
        backend.needs_reset.fill_(True)
        raw_ev = backend.reset(all_idx)
        _reset_local(all_idx, resample_cmd=False)

        policy.eval()
        ever_fell = torch.zeros((n,), device=dev, dtype=torch.bool)
        ever_fell_any = torch.zeros((n,), device=dev, dtype=torch.bool)
        ef_v, el_v, ey_v, eh_v = [], [], [], []
        per_prof_vf = {i: [] for i in range(n_prof)}
        per_prof_vl = {i: [] for i in range(n_prof)}
        per_prof_wy = {i: [] for i in range(n_prof)}
        per_prof_pz = {i: [] for i in range(n_prof)}
        tr_w, tl_w, hr_w, hl_w, hz_w, elb_w, shr_w, shl_w, rst_w, lst_w, rh_w, lh_w, hdf_w = [], [], [], [], [], [], [], [], [], [], [], [], []
        hlat_w, hrout_w, hlout_w, shabdr_w, shabdl_w, tw_w, jfl_w, rh28_w, lh28_w, shpr_w, shpl_w, comlat_w, pz_w, r20_w = [], [], [], [], [], [], [], [], [], [], [], [], [], []
        stand_quiet_w = []
        stand_ev_mask = torch.as_tensor(prof_id == 0, device=dev, dtype=torch.bool)
        walk_mask = torch.as_tensor((prof_id == 1) | (prof_id == 2), device=dev, dtype=torch.bool)
        turn_mask = torch.as_tensor((prof_id == 6) | (prof_id == 7), device=dev, dtype=torch.bool)
        jog_mask = torch.as_tensor((prof_id == 3) | (prof_id == 4), device=dev, dtype=torch.bool)
        crouch_mask = torch.as_tensor(prof_id == prof_idx_map['crouch_walk'], device=dev, dtype=torch.bool)
        push_mask = torch.as_tensor(prof_id == push_prof_idx, device=dev, dtype=torch.bool)
        frontal_jab_mask = torch.as_tensor(prof_id == frontal_jab_prof_idx, device=dev, dtype=torch.bool) if frontal_jab_prof_idx >= 0 else torch.zeros((n,), device=dev, dtype=torch.bool)
        step_over_mask = torch.as_tensor(prof_id == step_over_prof_idx, device=dev, dtype=torch.bool) if step_over_prof_idx >= 0 else torch.zeros((n,), device=dev, dtype=torch.bool)
        step_toe_w = []
        roll_mask = torch.as_tensor(prof_id == roll_prof_idx, device=dev, dtype=torch.bool) if roll_enabled else torch.zeros((n,), device=dev, dtype=torch.bool)
        getup_mask = torch.as_tensor((prof_id == getup_supine_prof_idx) | (prof_id == getup_prone_prof_idx) | (prof_id == getup_side_prof_idx), device=dev, dtype=torch.bool) if getup_eval_enabled else torch.zeros((n,), device=dev, dtype=torch.bool)
        getup_rec_ev = torch.zeros((n,), device=dev, dtype=torch.int64)
        getup_done_tk = torch.full((n,), -1, device=dev, dtype=torch.int64)
        ev_down_ticks = torch.zeros((n,), device=dev, dtype=torch.int64)
        ev_was_down = torch.zeros((n,), device=dev, dtype=torch.bool)
        ev_fall_events = torch.zeros((n,), device=dev, dtype=torch.int64)
        roll_recov_ev = torch.zeros((n,), device=dev, dtype=torch.int64)
        roll_min_up_ev = torch.ones((n,), device=dev, dtype=torch.float32)
        roll_passed_bar = torch.zeros((n,), device=dev, dtype=torch.bool)
        wy_ev = torch.zeros((n,), device=dev, dtype=torch.float32)

        with torch.no_grad():
            for tk in range(n_ticks):
                if roll_enabled:
                    has_bar_ev = (roll_bar_xy[:, 2].abs() + roll_bar_xy[:, 3].abs()) > 0.1
                    bar_dx_ev = roll_bar_xy[:, 2] * (roll_bar_xy[:, 0] - qpos_live[:, 0]) + roll_bar_xy[:, 3] * (roll_bar_xy[:, 1] - qpos_live[:, 1])
                    in_bar_dive = torch.where(has_bar_ev, (bar_dx_ev >= -0.15) & (bar_dx_ev <= 1.05), torch.full_like(roll_mask, 45 <= tk < 100))
                    past_bar_ev = torch.where(has_bar_ev, bar_dx_ev < -0.15, torch.full_like(roll_mask, tk >= 100))
                    trig_ev_m = roll_mask & in_bar_dive & (~past_bar_ev)
                    rec_ev_m = roll_mask & past_bar_ev
                    if bool(trig_ev_m.any()):
                        u_bin_cur[trig_ev_m] = u_roll_trig
                    if bool(rec_ev_m.any()):
                        u_bin_cur[rec_ev_m] = u_roll_rec
                    roll_passed_bar |= roll_mask & (~ever_fell) & torch.where(has_bar_ev, bar_dx_ev < -0.55, torch.full_like(roll_mask, tk >= 110))
                    if tk >= 75:
                        ok_r_ev = past_bar_ev & (backend.mechanics['pelvis_height'] >= 0.78) & (backend.mechanics['upright'] >= 0.84)
                        roll_recov_ev = torch.where(ok_r_ev, roll_recov_ev + 1, torch.zeros_like(roll_recov_ev))
                    roll_grace_buf.copy_(roll_mask & (in_bar_dive | past_bar_ev) & (tk < min(370, n_ticks - 25)) & (roll_recov_ev < 15))
                else:
                    roll_grace_buf.zero_()
                if a.recoverable_falls:
                    pz_ev_c = backend.mechanics['pelvis_height']
                    up_ev_c = backend.mechanics['upright']
                    roll_grace_ev = (roll_mask & (in_bar_dive | past_bar_ev) & (tk < min(370, n_ticks - 25))) if roll_enabled else torch.zeros_like(getup_mask)
                    now_down_ev = ((pz_ev_c < 0.45) | (up_ev_c < 0.55)) & (~roll_grace_ev)
                    ever_fell_any |= now_down_ev & (~getup_mask)
                    ev_up_ok = (pz_ev_c >= 0.76) & (up_ev_c >= 0.82)
                    getup_rec_ev = torch.where(ev_up_ok, getup_rec_ev + 1, torch.zeros_like(getup_rec_ev))
                    newly_up_ev = getup_mask & (getup_done_tk < 0) & (getup_rec_ev >= 15)
                    getup_done_tk = torch.where(newly_up_ev, torch.full_like(getup_done_tk, tk), getup_done_tk)
                    ev_fall_events += (now_down_ev & (~ev_was_down) & (~getup_mask)).long()
                    ev_down_ticks = torch.where(now_down_ev, ev_down_ticks + 1, torch.where(getup_rec_ev >= 10, torch.zeros_like(ev_down_ticks), ev_down_ticks))
                    ev_was_down = now_down_ev | (ev_was_down & (getup_rec_ev < 10))
                    roll_grace_buf.logical_or_(((~getup_mask) & (ev_down_ticks < 300)) | (getup_mask & (tk < n_ticks - 20) & (getup_rec_ev < 15)))
                raw_ev_adj = _adj_raw(raw_ev)
                ev_down_or_roll = (raw_ev_adj[:, 0] < 0.50) | (raw_ev_adj[:, 6] < 0.65) | (roll_mask & roll_grace_buf)
                terr_ev = _sample_terrain_gaze(raw_ev_adj, is_roll_or_down=ev_down_or_roll)
                act_700, nxt_mem = policy.step(
                    raw_ev_adj, mem_state, u_binary=u_bin_cur,
                    terrain_obs=(terr_ev if policy.terrain_dim > 0 else None),
                    optogenetic_clamp=True, silence_hubs=silence_hubs,
                )
                mem_state.copy_(nxt_mem)
                obs_nx, _, term_e, trunc_e = backend.step(act_700)
                support_tr.update(xpos_live[:, pel_bid, 2], _foot_z4(), floor_z=floor_z)
                ever_fell |= term_e
                ever_fell_any |= term_e
                ok_m = (~ever_fell) & (~term_e)
                wy_ev.lerp_(obs_nx[:, 91], 0.15)
                if roll_enabled:
                    rm_ok = ok_m & roll_mask & (tk >= 45)
                    roll_min_up_ev = torch.where(rm_ok, torch.minimum(roll_min_up_ev, backend.mechanics['upright']), roll_min_up_ev)
                if tk >= eval_start_tick and bool(ok_m.any()):
                    vc = backend.mechanics['com_velocity']
                    hn = torch.hypot(obs_nx[:, 1], obs_nx[:, 3]).clamp_min(1e-6)
                    ch, sh = obs_nx[:, 1] / hn, obs_nx[:, 3] / hn
                    vf = ch * vc[:, 0] + sh * vc[:, 1]
                    vl = -sh * vc[:, 0] + ch * vc[:, 1]
                    pz = backend.mechanics['pelvis_height']
                    no_push = ok_m & (~push_mask) & (~frontal_jab_mask) & (~roll_mask) & (~(getup_mask & (tk < 200)))
                    if bool(no_push.any()):
                        ef_v.append(float((vf[no_push] - cmd4_q_cur[no_push, 0]).abs().mean()))
                        el_v.append(float((vl[no_push] - cmd4_q_cur[no_push, 1]).abs().mean()))
                        ey_v.append(float((wy_ev[no_push] - cmd4_q_cur[no_push, 2]).abs().mean()))
                        eh_v.append(float((pz[no_push] - (NOMINAL_PELVIS_Z + cmd4_q_cur[no_push, 3])).abs().mean()))
                    for p_i in range(n_prof):
                        pm = ok_m & torch.as_tensor(prof_id == p_i, device=dev, dtype=torch.bool)
                        if bool(pm.any()):
                            per_prof_vf[p_i].append(float(vf[pm].mean()))
                            per_prof_vl[p_i].append(float(vl[pm].mean()))
                            per_prof_wy[p_i].append(float(wy_ev[pm].mean()))
                            per_prof_pz[p_i].append(float(pz[pm].mean()))
                    kin_ev = compute_heading_rel_kinematics(xpos_live, qpos_live, obs_nx, floor_z, g_idx)
                    r_st_ev = torch.minimum(kin_ev['hr_toe'], kin_ev['hc_r']) < 0.038
                    l_st_ev = torch.minimum(kin_ev['hl_toe'], kin_ev['hc_l']) < 0.038
                    sw_toe_ev = torch.where((~r_st_ev) & l_st_ev, kin_ev['hr_toe'], torch.where((~l_st_ev) & r_st_ev, kin_ev['hl_toe'], torch.maximum(kin_ev['hr_toe'], kin_ev['hl_toe'])))
                    step_toe_w.append(sw_toe_ev.clone())
                    tr_w.append(kin_ev['tr_fwd'].clone()); tl_w.append(kin_ev['tl_fwd'].clone())
                    hr_w.append(kin_ev['hr_fwd'].clone()); hl_w.append(kin_ev['hl_fwd'].clone())
                    hz_w.append((0.5 * (kin_ev['hr_z'] + kin_ev['hl_z'])).clone())
                    elb_w.append((0.5 * (kin_ev['elb_r'] + kin_ev['elb_l'])).clone())
                    shr_w.append(kin_ev['sh_elv_r'].clone())
                    shl_w.append(kin_ev['sh_elv_l'].clone())
                    shpr_w.append(kin_ev['sh_pitch_r'].clone())
                    shpl_w.append(kin_ev['sh_pitch_l'].clone())
                    shabdr_w.append(kin_ev['sh_abd_r'].clone())
                    shabdl_w.append(kin_ev['sh_abd_l'].clone())
                    rst_w.append(torch.minimum(kin_ev['hr_toe'], kin_ev['hc_r']) < 0.038)
                    lst_w.append(torch.minimum(kin_ev['hl_toe'], kin_ev['hc_l']) < 0.038)
                    rh_w.append(kin_ev['hc_r'] < 0.048)
                    lh_w.append(kin_ev['hc_l'] < 0.048)
                    rh28_w.append(kin_ev['hc_r'] < 0.028)
                    lh28_w.append(kin_ev['hc_l'] < 0.028)
                    hdf_w.append(kin_ev['hd_f'].clone())
                    pel_p = xpos_live[:, g_idx['pelv_id']]
                    hr_rel_e = xpos_live[:, g_idx['hr_id']] - pel_p
                    hl_rel_e = xpos_live[:, g_idx['hl_id']] - pel_p
                    hr_lat_e = -kin_ev['s_h'] * hr_rel_e[:, 0] + kin_ev['c_h'] * hr_rel_e[:, 1]
                    hl_lat_e = -kin_ev['s_h'] * hl_rel_e[:, 0] + kin_ev['c_h'] * hl_rel_e[:, 1]
                    hlat_w.append((0.5 * (hr_lat_e.abs() + hl_lat_e.abs())).clone())
                    hrout_w.append((-hr_lat_e).clone())
                    hlout_w.append(hl_lat_e.clone())
                    hum_d_e = xpos_live[:, g_idx['hum_r_id']] - xpos_live[:, g_idx['hum_l_id']]
                    tw_w.append((kin_ev['c_h'] * hum_d_e[:, 0] + kin_ev['s_h'] * hum_d_e[:, 1]).clone())
                    r_off_e = torch.minimum(kin_ev['hr_toe'], kin_ev['hc_r']) > 0.042
                    l_off_e = torch.minimum(kin_ev['hl_toe'], kin_ev['hc_l']) > 0.042
                    jfl_w.append(r_off_e & l_off_e)
                    st_both_on = (torch.minimum(kin_ev['hr_toe'], kin_ev['hc_r']) < 0.040) & (torch.minimum(kin_ev['hl_toe'], kin_ev['hc_l']) < 0.040)
                    st_calm = (vf.abs() < 0.12) & (vl.abs() < 0.12) & (kin_ev['hr_toe'] < 0.045) & (kin_ev['hl_toe'] < 0.045)
                    stand_quiet_w.append(st_both_on & st_calm)
                    foot_mid_e = 0.25 * (
                        xpos_live[:, tr_id] + xpos_live[:, cr_id] + xpos_live[:, tl_id] + xpos_live[:, cl_id]
                    )
                    dcom_e = com_live - foot_mid_e
                    comlat_w.append((-kin_ev['s_h'] * dcom_e[:, 0] + kin_ev['c_h'] * dcom_e[:, 1]).clone())
                    pz_w.append(pz.clone())
                    r20_w.append(obs_nx[:, 5].clone())
                done_e = torch.nonzero(term_e | trunc_e, as_tuple=False).flatten()
                if len(done_e):
                    raw_ev = backend.reset(done_e)
                    if len(done_e) != n:
                        raw_ev = backend.observation
                    _reset_local(done_e, resample_cmd=False)
                else:
                    raw_ev = obs_nx

        walk_surv_m = (~ever_fell) & walk_mask
        turn_surv_m = (~ever_fell) & turn_mask
        jog_surv_m = (~ever_fell) & jog_mask
        gm = summarize_det_gait_metrics(
            tr_w, tl_w, hr_w, hl_w, hz_w, elb_w, walk_surv_m,
            sh_r_hist_l=shr_w, sh_l_hist_l=shl_w,
            r_st_hist_l=rst_w, l_st_hist_l=lst_w,
            r_heel_hist_l=rh_w, l_heel_hist_l=lh_w,
        )
        gm_turn = summarize_det_gait_metrics(
            tr_w, tl_w, hr_w, hl_w, hz_w, elb_w, turn_surv_m,
            sh_r_hist_l=shr_w, sh_l_hist_l=shl_w,
            r_st_hist_l=rst_w, l_st_hist_l=lst_w,
            r_heel_hist_l=rh_w, l_heel_hist_l=lh_w,
        ) if bool(turn_surv_m.any()) else dict(det_stride_T=0.0)
        bm = summarize_bilateral_walk_metrics(comlat_w, rst_w, lst_w, pz_w, walk_surv_m)
        det_walk_turn_stride_T = round(float(gm_turn['det_stride_T']), 3)
        if shpr_w and shpl_w and bool(walk_surv_m.any()):
            shpr_wt = torch.stack(shpr_w, dim=0)[:, walk_surv_m]
            shpl_wt = torch.stack(shpl_w, dim=0)[:, walk_surv_m]
            spr_span = torch.quantile(shpr_wt, 0.95, dim=0) - torch.quantile(shpr_wt, 0.05, dim=0)
            spl_span = torch.quantile(shpl_wt, 0.95, dim=0) - torch.quantile(shpl_wt, 0.05, dim=0)
            det_walk_sh_pitch_min = round(float(torch.minimum(spr_span, spl_span).mean().item()), 1)
        else:
            det_walk_sh_pitch_min = 0.0
        det_walk_hdf = round(float(torch.stack(hdf_w, dim=0)[:, walk_surv_m].mean().item()), 3) if (hdf_w and bool(walk_surv_m.any())) else 0.0
        det_walk_hand_lat = round(float(torch.stack(hlat_w, dim=0)[:, walk_surv_m].mean().item()), 3) if (hlat_w and bool(walk_surv_m.any())) else 0.45
        if hrout_w and hlout_w and bool(walk_surv_m.any()):
            hro_wt = torch.stack(hrout_w, dim=0)[:, walk_surv_m]
            hlo_wt = torch.stack(hlout_w, dim=0)[:, walk_surv_m]
            det_walk_hand_lat_p95 = round(float(0.5 * (torch.quantile(hro_wt, 0.95, dim=0) + torch.quantile(hlo_wt, 0.95, dim=0)).mean().item()), 3)
            tr_wt = torch.stack(tr_w, dim=0)[:, walk_surv_m]
            tl_wt = torch.stack(tl_w, dim=0)[:, walk_surv_m]
            det_walk_foot_fwd_max = round(float(torch.minimum(tr_wt.max(dim=0).values, tl_wt.max(dim=0).values).mean().item()), 3)
        else:
            det_walk_hand_lat_p95 = 0.50
            det_walk_foot_fwd_max = 0.0
        if shabdr_w and shabdl_w and bool(walk_surv_m.any()):
            abr_wt = torch.stack(shabdr_w, dim=0)[:, walk_surv_m]
            abl_wt = torch.stack(shabdl_w, dim=0)[:, walk_surv_m]
            abr_sp = torch.quantile(abr_wt, 0.95, dim=0) - torch.quantile(abr_wt, 0.05, dim=0)
            abl_sp = torch.quantile(abl_wt, 0.95, dim=0) - torch.quantile(abl_wt, 0.05, dim=0)
            det_walk_arm_abd_span = round(float(torch.maximum(abr_sp, abl_sp).mean().item()), 1)
        else:
            det_walk_arm_abd_span = 35.0
        det_jog_elb = round(float(torch.stack(elb_w, dim=0)[:, jog_surv_m].mean().item()), 3) if (elb_w and bool(jog_surv_m.any())) else 0.0
        det_jog_hand_lat = round(float(torch.stack(hlat_w, dim=0)[:, jog_surv_m].mean().item()), 3) if (hlat_w and bool(jog_surv_m.any())) else 0.40
        if hr_w and hl_w and bool(jog_surv_m.any()):
            hr_jt = torch.stack(hr_w, dim=0)[:, jog_surv_m]
            hl_jt = torch.stack(hl_w, dim=0)[:, jog_surv_m]
            hdiff_j = hr_jt - hl_jt
            det_jog_hand_amp = round(float((torch.quantile(hdiff_j, 0.95, dim=0) - torch.quantile(hdiff_j, 0.05, dim=0)).mean().item()), 3)
            det_jog_hand_fwd = round(float((0.5 * (hr_jt + hl_jt)).mean().item()), 3)
        else:
            det_jog_hand_amp = 0.0
            det_jog_hand_fwd = 0.0
        if shpr_w and shpl_w and bool(jog_surv_m.any()):
            shpr_jt = torch.stack(shpr_w, dim=0)[:, jog_surv_m]
            shpl_jt = torch.stack(shpl_w, dim=0)[:, jog_surv_m]
            spr_j = torch.quantile(shpr_jt, 0.95, dim=0) - torch.quantile(shpr_jt, 0.05, dim=0)
            spl_j = torch.quantile(shpl_jt, 0.95, dim=0) - torch.quantile(shpl_jt, 0.05, dim=0)
            det_jog_sh_pitch_min = round(float(torch.minimum(spr_j, spl_j).mean().item()), 1)
        else:
            det_jog_sh_pitch_min = 0.0
        det_walk_r20 = round(float(torch.stack(r20_w, dim=0)[:, walk_surv_m].mean().item()), 3) if (r20_w and bool(walk_surv_m.any())) else 0.0
        det_roll_surv = round(float((~ever_fell)[roll_mask].float().mean().item()), 3) if (roll_enabled and bool(roll_mask.any())) else None
        det_roll_clear = round(float((roll_mask & (~ever_fell) & roll_passed_bar & (backend.mechanics['pelvis_height'] >= 0.76) & (backend.mechanics['upright'] >= 0.82))[roll_mask].float().mean().item()), 3) if (roll_enabled and bool(roll_mask.any())) else None
        det_roll_min_up = round(float(roll_min_up_ev[roll_mask & (~ever_fell)].mean().item()), 3) if (roll_enabled and bool((roll_mask & (~ever_fell)).any())) else None
        getup_ok_ev = getup_mask & (~ever_fell) & (getup_done_tk >= 0)
        det_getup_rate = round(float(getup_ok_ev[getup_mask].float().mean().item()), 3) if (getup_eval_enabled and bool(getup_mask.any())) else None
        det_getup_time_s = round(float((getup_done_tk[getup_ok_ev].float() * 0.02).mean().item()), 3) if (getup_eval_enabled and bool(getup_ok_ev.any())) else None
        gs_m_ev = torch.as_tensor(prof_id == getup_supine_prof_idx, device=dev, dtype=torch.bool) if getup_eval_enabled else torch.zeros((n,), device=dev, dtype=torch.bool)
        gp_m_ev = torch.as_tensor(prof_id == getup_prone_prof_idx, device=dev, dtype=torch.bool) if getup_eval_enabled else torch.zeros((n,), device=dev, dtype=torch.bool)
        gsd_m_ev = torch.as_tensor(prof_id == getup_side_prof_idx, device=dev, dtype=torch.bool) if getup_eval_enabled else torch.zeros((n,), device=dev, dtype=torch.bool)
        det_getup_supine = round(float(getup_ok_ev[gs_m_ev].float().mean().item()), 3) if (getup_eval_enabled and bool(gs_m_ev.any())) else None
        det_getup_prone = round(float(getup_ok_ev[gp_m_ev].float().mean().item()), 3) if (getup_eval_enabled and bool(gp_m_ev.any())) else None
        det_getup_side = round(float(getup_ok_ev[gsd_m_ev].float().mean().item()), 3) if (getup_eval_enabled and bool(gsd_m_ev.any())) else None
        if a.recoverable_falls and bool((~getup_mask).any()):
            fall_cnt_mean = float(ev_fall_events[~getup_mask].float().mean().item())
            unrec_rate = float(ever_fell[~getup_mask].float().mean().item())
            det_fall_penalty = round(2.5 * fall_cnt_mean + 8.0 * unrec_rate, 3)
        else:
            det_fall_penalty = 0.0
        if tw_w and bool(walk_surv_m.any()):
            tw_s = torch.stack(tw_w, dim=0)[:, walk_surv_m]
            det_walk_sh_twist = round(float((torch.quantile(tw_s, 0.95, dim=0) - torch.quantile(tw_s, 0.05, dim=0)).mean().item()), 3)
        else:
            det_walk_sh_twist = 0.0
        det_jog_flight = round(float(torch.stack(jfl_w, dim=0)[:, jog_surv_m].float().mean().item()), 3) if (jfl_w and bool(jog_surv_m.any())) else 0.0
        step_surv_m = (~ever_fell) & step_over_mask
        det_step_over_surv = round(float(step_surv_m[step_over_mask].float().mean().item()), 3) if bool(step_over_mask.any()) else 0.0
        det_step_over_toe_z = round(float(torch.quantile(torch.stack(step_toe_w, dim=0)[:, step_surv_m], 0.95, dim=0).mean().item()), 3) if (step_toe_w and bool(step_surv_m.any())) else 0.0
        det_crouch_surv = round(float((~ever_fell)[crouch_mask].float().mean().item()), 3) if bool(crouch_mask.any()) else 0.0
        det_walk_heel_min = round(min(gm['det_r_heel'], gm['det_l_heel']), 3)
        det_walk_heel28_min = round(min(
            float(torch.stack(rh28_w, dim=0)[:, walk_surv_m].float().mean().item()),
            float(torch.stack(lh28_w, dim=0)[:, walk_surv_m].float().mean().item()),
        ), 3) if (rh28_w and bool(walk_surv_m.any())) else 0.0
        det_surv = round(float((~ever_fell).float().mean()), 4)
        det_zero_fall_surv = round(float((~ever_fell_any)[~getup_mask].float().mean()), 4) if bool((~getup_mask).any()) else det_surv
        det_push_surv = round(float((~ever_fell)[push_mask].float().mean()), 4) if bool(push_mask.any()) else 0.0
        det_push_zf = round(float((~ever_fell_any)[push_mask].float().mean()), 4) if bool(push_mask.any()) else det_push_surv
        det_frontal_jab_zf = round(float((~ever_fell_any)[frontal_jab_mask].float().mean()), 4) if bool(frontal_jab_mask.any()) else 1.0
        err_fwd = round(float(np.mean(ef_v)), 3) if ef_v else 9.9
        err_lat = round(float(np.mean(el_v)), 3) if el_v else 9.9
        err_yaw = round(float(np.mean(ey_v)), 3) if ey_v else 9.9
        err_h = round(float(np.mean(eh_v)), 3) if eh_v else 9.9
        per_profile = {}
        for p_i, (pnm, vf, vl, yr, hc, fmag) in enumerate(eval_profiles):
            pm_all = prof_id == p_i
            surv_p = float((~ever_fell).cpu().numpy()[pm_all].mean())
            per_profile[pnm] = dict(
                surv=round(surv_p, 3),
                cmd=dict(vf=vf, vl=vl, yr=yr, hc=hc, push_N=fmag),
                meas=dict(
                    vf=round(float(np.mean(per_prof_vf[p_i])), 3) if per_prof_vf[p_i] else None,
                    vl=round(float(np.mean(per_prof_vl[p_i])), 3) if per_prof_vl[p_i] else None,
                    yr=round(float(np.mean(per_prof_wy[p_i])), 3) if per_prof_wy[p_i] else None,
                    pz=round(float(np.mean(per_prof_pz[p_i])), 3) if per_prof_pz[p_i] else None,
                ),
            )
        crouch_pz_val = per_profile.get('crouch_walk', {}).get('meas', {}).get('pz')
        crouch_err = abs(float(crouch_pz_val) - 0.76) if crouch_pz_val is not None else 0.20
        det_jog_vf = round(float(per_profile.get('jog', {}).get('meas', {}).get('vf') or 0.0), 3)
        stand_surv_m = (~ever_fell) & stand_ev_mask
        det_stand_quiet_frac = round(float(torch.stack(stand_quiet_w, dim=0)[:, stand_surv_m].float().mean().item()), 3) if (stand_quiet_w and bool(stand_surv_m.any())) else 0.0
        slow_w_surv = float(per_profile.get('slow_walk', {}).get('surv') or 0.0)
        turn_l_surv = float(per_profile.get('turn_left', {}).get('surv') or 0.0)
        turn_r_surv = float(per_profile.get('turn_right', {}).get('surv') or 0.0)
        strafe_l_surv = float(per_profile.get('strafe_left', {}).get('surv') or 0.0)
        strafe_r_surv = float(per_profile.get('strafe_right', {}).get('surv') or 0.0)
        det_turn_l_zf = round(float((~ever_fell_any)[prof_id == 6].float().mean()), 3)
        det_turn_r_zf = round(float((~ever_fell_any)[prof_id == 7].float().mean()), 3)
        det_walk_vl_abs = round(abs(float(per_profile.get('normal_walk', {}).get('meas', {}).get('vl') or 0.0)), 3)
        min_walk_turn_surv = min(slow_w_surv, det_turn_l_zf, det_turn_r_zf)
        roll_score_term = (10.0 * (det_roll_clear or 0.0) + 5.0 * (det_roll_surv or 0.0) + 2.0 * (1.0 - max(0.0, float(det_roll_min_up or 1.0)))) if roll_enabled else 0.0
        getup_score_term = (8.0 * (det_getup_rate or 0.0) - float(det_fall_penalty)) if getup_eval_enabled else 0.0
        score = round(
            25.0 * det_zero_fall_surv + 1.5 * det_push_zf + 8.0 * min_walk_turn_surv
            + 6.0 * min(strafe_l_surv, strafe_r_surv) - 10.0 * max(0.0, 0.85 - min(strafe_l_surv, strafe_r_surv))
            + 8.0 * det_frontal_jab_zf - 12.0 * max(0.0, 0.70 - det_frontal_jab_zf)
            - 8.0 * max(0.0, 0.85 - min(det_turn_l_zf, det_turn_r_zf))
            - 4.0 * max(0.0, det_walk_vl_abs - 0.05)
            - 1.5 * err_fwd - 2.0 * err_lat - 1.5 * err_yaw
            - 6.0 * err_h - 4.0 * crouch_err - 2.5 * max(0.0, 0.85 - det_crouch_surv)
            - 4.0 * abs(gm['det_stride_T'] - 1.06) * (1.0 if gm['det_stride_T'] > 0.1 else 0.0)
            - 9.0 * max(0.0, 0.94 - gm['det_stride_T'])
            + 10.0 * min(det_walk_foot_fwd_max, 0.34) - 16.0 * max(0.0, 0.25 - det_walk_foot_fwd_max)
            - 3.5 * abs(det_walk_turn_stride_T - 1.05) * (1.0 if det_walk_turn_stride_T > 0.1 else 0.0)
            - 7.0 * max(0.0, 0.85 - det_walk_turn_stride_T)
            - 5.0 * abs(det_walk_hdf + 0.042) - 14.0 * max(0.0, det_walk_hdf + 0.028) - 8.0 * max(0.0, -0.075 - det_walk_r20)
            - 10.0 * bm['det_walk_st_asym_pw'] - 12.0 * bm['det_walk_ss_asym']
            - 18.0 * bm['det_walk_com_asym_pw'] - 4.0 * abs(bm['det_walk_com_frac_l'] - 0.50)
            - 25.0 * bm['det_walk_step_dt_asym'] - 100.0 * bm['det_walk_pz_lr_diff']
            + 3.0 * min(det_walk_heel28_min, 0.40) - 4.0 * max(0.0, 0.25 - det_walk_heel28_min)
            - 14.0 * max(0.0, det_walk_hand_lat - 0.28) - 14.0 * max(0.0, det_walk_hand_lat_p95 - 0.30)
            - 0.25 * max(0.0, det_walk_arm_abd_span - 13.0) + 1.0 * gm['det_arm_corr']
            + 0.25 * min(det_walk_sh_pitch_min, 34.0) - 0.45 * max(0.0, 24.0 - det_walk_sh_pitch_min)
            - 15.0 * max(0.0, det_walk_sh_twist - 0.19)
            + 2.5 * min(det_walk_sh_twist, 0.16) + 14.0 * min(det_jog_flight, 0.24)
            + 0.35 * min(det_jog_sh_pitch_min, 50.0) - 0.50 * max(0.0, 36.0 - det_jog_sh_pitch_min)
            + 5.0 * min(det_jog_hand_amp, 0.55) - 6.0 * max(0.0, det_jog_hand_fwd - 0.08)
            + 1.8 * min(det_jog_elb, 1.55) - 8.0 * max(0.0, det_jog_hand_lat - 0.26)
            + 8.0 * min(det_step_over_toe_z, 0.22) - 18.0 * max(0.0, 0.16 - det_step_over_toe_z) - 3.0 * max(0.0, 0.85 - det_step_over_surv)
            + 4.0 * det_stand_quiet_frac - 5.0 * max(0.0, 0.65 - det_stand_quiet_frac)
            - 1.8 * abs(det_jog_vf - 1.80) + roll_score_term + getup_score_term,
            4,
        )

        for wi in range(n):
            eval_fallen_idx[wi] = -1
        eval_roll_mask_ref[0] = None
        roll_grace_buf.zero_()
        eval_quiet_mask_ref[0] = None
        raw_reset = None
        cur_beta[0] = prev_beta
        is_eval_mode[0] = False
        if restore_train:
            f_tr, b_tr = zip(*[make_sched(i) for i in range(n)])
            backend.force.copy_(torch.stack(f_tr))
            backend.force_body.copy_(torch.stack(b_tr))
            backend.needs_reset.fill_(True)
            raw_reset = backend.reset(all_idx)
            _reset_local(all_idx, resample_cmd=True)

        return dict(
            det_surv=det_surv, det_zero_fall_surv=det_zero_fall_surv, det_push_surv=det_push_surv,
            det_push_zf=det_push_zf, det_frontal_jab_zf=det_frontal_jab_zf,
            det_slow_walk_surv=round(slow_w_surv, 3),
            det_turn_l_surv=round(turn_l_surv, 3),
            det_turn_r_surv=round(turn_r_surv, 3),
            det_turn_l_zf=det_turn_l_zf, det_turn_r_zf=det_turn_r_zf,
            det_walk_vl_abs=det_walk_vl_abs,
            err_fwd=err_fwd, err_lat=err_lat, err_yaw=err_yaw, err_h=err_h,
            det_crouch_surv=det_crouch_surv,
            det_crouch_pz=per_profile.get('crouch_walk', {}).get('meas', {}).get('pz'),
            det_jog_vf=det_jog_vf, det_stand_quiet_frac=det_stand_quiet_frac,
            det_strafe_l=per_profile.get('strafe_left', {}).get('meas', {}).get('vl'),
            det_strafe_r=per_profile.get('strafe_right', {}).get('meas', {}).get('vl'),
            det_strafe_l_surv=round(strafe_l_surv, 3), det_strafe_r_surv=round(strafe_r_surv, 3),
            det_walk_stride_T=gm['det_stride_T'], det_walk_turn_stride_T=det_walk_turn_stride_T,
            det_walk_foot_fwd_max=det_walk_foot_fwd_max,
            det_walk_r20=det_walk_r20,
            det_walk_st_asym=gm['det_st_asym'],
            det_walk_st_asym_pw=bm['det_walk_st_asym_pw'],
            det_walk_ss_asym=bm['det_walk_ss_asym'],
            det_walk_com_frac_l=bm['det_walk_com_frac_l'],
            det_walk_com_asym_pw=bm['det_walk_com_asym_pw'],
            det_walk_com_lat_mean=bm['det_walk_com_lat_mean'],
            det_walk_com_lat_abs_pw=bm['det_walk_com_lat_abs_pw'],
            det_walk_step_dt_asym=bm['det_walk_step_dt_asym'],
            det_walk_pz_lr_diff=bm['det_walk_pz_lr_diff'],
            det_walk_r_heel=gm['det_r_heel'], det_walk_l_heel=gm['det_l_heel'],
            det_walk_heel_min=det_walk_heel_min, det_walk_heel28_min=det_walk_heel28_min,
            det_walk_heel_asym=gm['det_heel_asym'],
            det_walk_hdf=det_walk_hdf, det_walk_arm_corr=gm['det_arm_corr'],
            det_walk_hand_lat=det_walk_hand_lat, det_walk_hand_lat_p95=det_walk_hand_lat_p95,
            det_walk_arm_abd_span=det_walk_arm_abd_span, det_walk_sh_pitch_min=det_walk_sh_pitch_min,
            det_walk_sh_twist=det_walk_sh_twist,
            det_jog_flight=det_jog_flight, det_jog_elb=det_jog_elb, det_jog_hand_lat=det_jog_hand_lat,
            det_jog_sh_pitch_min=det_jog_sh_pitch_min, det_jog_hand_amp=det_jog_hand_amp, det_jog_hand_fwd=det_jog_hand_fwd,
            det_roll_surv=det_roll_surv, det_roll_clear=det_roll_clear, det_roll_min_up=det_roll_min_up,
            det_step_over_surv=det_step_over_surv, det_step_over_toe_z=det_step_over_toe_z,
            det_getup_rate=det_getup_rate, det_getup_time_s=det_getup_time_s,
            det_getup_supine=det_getup_supine, det_getup_prone=det_getup_prone, det_getup_side=det_getup_side,
            det_fall_penalty=det_fall_penalty, det_recoverable_falls=bool(a.recoverable_falls),
            det_dac_score=score, per_profile=per_profile, raw_cur=raw_reset,
        )

    ring = BinaryDACRing(a.dagger_ring_size, dev, terrain_dim=int(policy.terrain_dim))
    opt = torch.optim.AdamW(trainable, lr=a.dagger_lr, weight_decay=1e-4)
    log = (a.out / 'metrics.jsonl').open('a')
    best_score = -999.0
    total_steps = it = 0

    backend.needs_reset.fill_(True)
    raw_cur = backend.reset(all_idx)
    _reset_local(all_idx, resample_cmd=True)

    if a.recalibrate_obs_norm and (a.resume is None or not a.resume.exists()):
        cal_s1 = torch.zeros(2289, dtype=torch.float64, device=dev)
        cal_s2 = torch.zeros(2289, dtype=torch.float64, device=dev)
        cal_n = 0
        with torch.no_grad():
            for cal_tk in range(140):
                if roll_enabled and bool((roll_seq_tick >= 0).any()):
                    in_r = roll_seq_tick >= 0
                    has_bar_d = in_r & ((roll_bar_xy[:, 2].abs() + roll_bar_xy[:, 3].abs()) > 0.1)
                    bar_dx_d = roll_bar_xy[:, 2] * (roll_bar_xy[:, 0] - qpos_live[:, 0]) + roll_bar_xy[:, 3] * (roll_bar_xy[:, 1] - qpos_live[:, 1])
                    in_b_d = has_bar_d & (bar_dx_d >= -0.15) & (bar_dx_d <= 1.05) & (roll_seq_tick < 115)
                    past_b_d = has_bar_d & ((bar_dx_d < -0.15) | (roll_seq_tick >= 115))
                    trig_s = (in_r & (~has_bar_d) & (roll_seq_tick == 45)) | in_b_d
                    rec_s = (in_r & (~has_bar_d) & (roll_seq_tick == 100)) | past_b_d
                    if bool(trig_s.any()):
                        ub_t, _, cq_t = policy.codec.encode_cmd4(torch.tensor([1.80, 0.0, 0.0, -0.23], device=dev).unsqueeze(0).expand(int(trig_s.sum()), -1))
                        cmd4_tgt[trig_s] = torch.tensor([1.80, 0.0, 0.0, -0.23], device=dev)
                        u_bin_cur[trig_s] = ub_t; cmd4_q_cur[trig_s] = cq_t
                    if bool(rec_s.any()):
                        ub_r, _, cq_r = policy.codec.encode_cmd4(torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev).unsqueeze(0).expand(int(rec_s.sum()), -1))
                        cmd4_tgt[rec_s] = torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev)
                        u_bin_cur[rec_s] = ub_r; cmd4_q_cur[rec_s] = cq_r
                    roll_grace_buf.copy_(has_bar_d & (bar_dx_d <= 1.08))
                    roll_seq_tick[in_r] += 1
                if a.recoverable_falls:
                    roll_grace_buf.fill_(True)
                raw_adj_c = _adj_raw(raw_cur)
                if policy.yaw_invariant_prop:
                    from human_fly.flywire_dac_policy import to_yaw_invariant_raw
                    raw_adj_c = to_yaw_invariant_raw(raw_adj_c, zero_oracle_linvel=policy.zero_oracle_linvel)
                x_c = raw_adj_c[:, :2289].double()
                cal_s1 += x_c.sum(dim=0)
                cal_s2 += (x_c * x_c).sum(dim=0)
                cal_n += len(x_c)
                obs164_c, _, _ = compute_axis_obs(
                    _raw2314(raw_adj_c), qpos_live, qvel_live, indep_q_t, indep_d_t,
                    q_def_t, half_rng_t, _fc4(), a_filt_t, cmd4_q_cur,
                )
                ur_c = (cmd4_q_cur[:, 3] < -0.20) if roll_t_actor is not None else torch.zeros((n,), device=dev, dtype=torch.bool)
                terr_c = _sample_terrain_gaze(raw_adj_c, is_roll_or_down=(ur_c | (raw_adj_c[:, 0] < 0.50) | (raw_adj_c[:, 6] < 0.65)))
                ac_c = t_actor.mean_only(t_norm(_teacher_obs(obs164_c, terr_c, t_obs_dim))).clamp(-1.0, 1.0)
                if roll_t_actor is not None and bool(ur_c.any()):
                    obs_rc = _teacher_obs(obs164_c[ur_c], (terr_c[ur_c] if terr_c is not None else None), roll_t_obs_dim)
                    ac_c[ur_c] = roll_t_actor.mean_only(roll_t_norm(obs_rc)).clamp(-1.0, 1.0)
                if gt_t_actor is not None:
                    is_cr_c = cmd4_q_cur[:, 3] <= -0.12
                    low_c = torch.where(is_cr_c, (raw_adj_c[:, 0] < 0.50) | (raw_adj_c[:, 6] < 0.62), (raw_adj_c[:, 0] < 0.68) | (raw_adj_c[:, 6] < 0.78))
                    ug_c = (~ur_c) & low_c
                    if bool(ug_c.any()):
                        og_c = obs164_c[ug_c].clone()
                        og_c[:, 148] = 0.65; og_c[:, 149:151] = 0.0; og_c[:, 163] = 0.0
                        obs_gc = _teacher_obs(og_c, (terr_c[ug_c] if terr_c is not None else None), gt_t_obs_dim)
                        ac_c[ug_c] = gt_t_actor.mean_only(gt_t_norm(obs_gc)).clamp(-1.0, 1.0)
                a_filt_t.copy_((1.0 - t_alpha) * a_filt_t + t_alpha * ac_c)
                qd_c = actions_to_qdes(a_filt_t, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                jm_c = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                t700_c = mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm_c, qd_c).clamp(-1.0, 1.0)
                if roll_mapper is not None and bool(ur_c.any()):
                    t700_c[ur_c] = roll_mapper.pd_targets_to_actions(qpos_live[ur_c], qvel_live[ur_c], actlen_live[ur_c], actvel_live[ur_c], jm_c[ur_c], qd_c[ur_c]).clamp(-1.0, 1.0)
                if gt_mapper is not None and gt_t_actor is not None and bool(ug_c.any()):
                    t700_c[ug_c] = gt_mapper.pd_targets_to_actions(qpos_live[ug_c], qvel_live[ug_c], actlen_live[ug_c], actvel_live[ug_c], jm_c[ug_c], qd_c[ug_c]).clamp(-1.0, 1.0)
                raw_cur, _, term_c, trunc_c = backend.step(t700_c)
                support_tr.update(xpos_live[:, pel_bid, 2], _foot_z4(), floor_z=floor_z)
                done_c = torch.nonzero(term_c | trunc_c, as_tuple=False).flatten()
                if len(done_c):
                    raw_cur = backend.reset(done_c)
                    if len(done_c) != n:
                        raw_cur = backend.observation
                    _reset_local(done_c, resample_cmd=True)
        emp_mean = (cal_s1 / max(1, cal_n)).float()
        emp_std = ((cal_s2 / max(1, cal_n)) - emp_mean.double().square()).clamp_min(1e-6).sqrt().float()
        emp_std = emp_std.clamp_min(0.05)
        emp_std[0] = emp_std[0].clamp_min(0.22)
        emp_std[1:7] = emp_std[1:7].clamp_min(0.30)
        emp_std[7:86] = emp_std[7:86].clamp_min(0.12)
        emp_std[2271:2289] = emp_std[2271:2289].clamp_min(0.12)
        policy.mean.copy_(emp_mean)
        policy.scale.copy_(emp_std)
        if a.mirror_augment:
            symmetrize_raw2289_norm_(policy, raw_p_t, raw_s_t)
        print(
            f'[DAC Norm Recalibrated] n={cal_n} pz=({float(emp_mean[0]):.3f}±{float(emp_std[0]):.3f}) '
            f'up=({float(emp_mean[6]):.3f}±{float(emp_std[6]):.3f}) '
            f'min_scale={float(emp_std.min()):.3f} med_qpos_scale={float(emp_std[7:86].median()):.3f}',
            flush=True,
        )
        backend.needs_reset.fill_(True)
        raw_cur = backend.reset(all_idx)
        _reset_local(all_idx, resample_cmd=True)

    try:
        while time.monotonic() - started < a.seconds and not (a.out / 'STOP').exists():
            t0 = time.monotonic()
            frac = min(1.0, (time.monotonic() - started) / max(1.0, a.seconds))
            b_start, b_end = float(a.dagger_beta_start), float(a.dagger_beta_end)
            if it < int(a.teacher_warmup_iters):
                cur_beta[0] = 1.0
            else:
                eff_frac = min(1.0, max(0.0, (frac - 0.10) / 0.70))
                cur_beta[0] = b_start + (b_end - b_start) * eff_frac
            lr_cur = a.dagger_lr * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups:
                pg['lr'] = lr_cur

            policy.eval()
            win_s = [0, 0]
            for _ in range(a.steps):
                sw = (backend.ticks >= cmd_switch_ticks) & (roll_seq_tick < 0)
                if arena_curr is not None:
                    sw = sw & (arena_curr.world_kind == 0)
                if bool(sw.any()):
                    sw_idx = torch.nonzero(sw, as_tuple=False).flatten()
                    c_new = sample_axis_commands(len(sw_idx), rng, dev, roll_prob=roll_prob_eff)
                    fast_now = cmd4_tgt[sw_idx, 0] >= 1.35
                    j2c_m = fast_now & (torch.rand((len(sw_idx),), device=dev) < 0.25)
                    if bool(j2c_m.any()):
                        c_new[j2c_m] = torch.tensor([0.55, 0.0, 0.0, -0.18], device=dev)
                    crouch_now = cmd4_tgt[sw_idx, 3] <= -0.10
                    c2r_m = crouch_now & (torch.rand((len(sw_idx),), device=dev) < 0.35)
                    if bool(c2r_m.any()):
                        n_c2r_s = int(c2r_m.sum())
                        vf_r_s = torch.from_numpy(rng.uniform(0.72, 1.00, size=n_c2r_s).astype(np.float32)).to(dev)
                        c_new[c2r_m] = torch.stack((vf_r_s, torch.zeros_like(vf_r_s), torch.zeros_like(vf_r_s), torch.zeros_like(vf_r_s)), dim=-1)
                    # Inject sharp walk -> strafe -> walk / crouch transitions matching dac-03 & dac-05
                    strafe_now = cmd4_tgt[sw_idx, 1].abs() >= 0.40
                    st_r = torch.rand((len(sw_idx),), device=dev)
                    st2c_m = strafe_now & (st_r < 0.28)
                    st2w_m = strafe_now & (st_r >= 0.28) & (st_r < 0.62)
                    if bool(st2c_m.any()):
                        c_new[st2c_m] = torch.tensor([0.55, 0.0, 0.0, -0.16], device=dev)
                    if bool(st2w_m.any()):
                        c_new[st2w_m] = torch.tensor([1.00, 0.0, 0.0, 0.0], device=dev)
                    w2st_m = (cmd4_tgt[sw_idx, 0] >= 0.70) & (cmd4_tgt[sw_idx, 1].abs() < 0.15) & (torch.rand((len(sw_idx),), device=dev) < 0.18)
                    if bool(w2st_m.any()):
                        sgn_s = torch.where(torch.rand((int(w2st_m.sum()),), device=dev) < 0.5, torch.ones((int(w2st_m.sum()),), device=dev), -torch.ones((int(w2st_m.sum()),), device=dev))
                        c_new[w2st_m] = torch.stack((torch.full_like(sgn_s, 0.08), 0.72 * sgn_s, torch.zeros_like(sgn_s), torch.zeros_like(sgn_s)), dim=-1)
                    _assign_cmd_rows(sw_idx, c_new)
                    is_turn_sw = c_new[:, 2].abs() >= 0.40
                    nxt_sw = torch.where(
                        is_turn_sw,
                        torch.from_numpy(rng.integers(220, 300, size=len(sw_idx))).to(dev),
                        torch.from_numpy(rng.integers(100, 180, size=len(sw_idx))).to(dev),
                    )
                    cmd_switch_ticks[sw_idx] = backend.ticks[sw_idx] + nxt_sw
                if arena_curr is not None and a.arena_curriculum:
                    ar_on = arena_curr.world_kind > 0
                    if bool(ar_on.any()):
                        desc_cue = arena_curr.active_descent_mask(qpos_live) & ar_on
                        step_cue = arena_curr.active_step_mask(qpos_live) & ar_on & (~desc_cue)
                        rgh_cue = arena_curr.active_rough_mask(qpos_live) & ar_on & (~desc_cue)
                        clear_cue = ar_on & (~step_cue) & (~rgh_cue) & (~desc_cue) & ((cmd4_tgt[:, 3] > 0.02) | (cmd4_tgt[:, 3] < -0.05))
                        if bool(desc_cue.any()):
                            rg_idx = torch.nonzero(desc_cue, as_tuple=False).flatten()
                            c_rg = cmd4_tgt[rg_idx].clone()
                            c_rg[:, 0] = c_rg[:, 0].clamp(0.55, 0.75)
                            c_rg[:, 3] = -0.095
                            _assign_cmd_rows(rg_idx, c_rg)
                        if bool((step_cue | rgh_cue).any()):
                            st_idx = torch.nonzero((step_cue | rgh_cue) & (~desc_cue), as_tuple=False).flatten()
                            if len(st_idx):
                                c_st = cmd4_tgt[st_idx].clone()
                                c_st[:, 0] = torch.where(rgh_cue[st_idx], c_st[:, 0].clamp(0.66, 0.92), c_st[:, 0].clamp(0.58, 0.80))
                                c_st[:, 3] = 0.054
                                _assign_cmd_rows(st_idx, c_st)
                        if bool(clear_cue.any()):
                            cl_idx = torch.nonzero(clear_cue, as_tuple=False).flatten()
                            c_cl = cmd4_tgt[cl_idx].clone()
                            c_cl[:, 0] = c_cl[:, 0].clamp(0.68, 1.38)
                            c_cl[:, 3] = 0.0
                            _assign_cmd_rows(cl_idx, c_cl)
                past_b_d_flag = torch.zeros((n,), device=dev, dtype=torch.bool)
                if roll_enabled and bool((roll_seq_tick >= 0).any()):
                    in_r = roll_seq_tick >= 0
                    has_bar_d = in_r & ((roll_bar_xy[:, 2].abs() + roll_bar_xy[:, 3].abs()) > 0.1)
                    bar_dx_d = roll_bar_xy[:, 2] * (roll_bar_xy[:, 0] - qpos_live[:, 0]) + roll_bar_xy[:, 3] * (roll_bar_xy[:, 1] - qpos_live[:, 1])
                    in_b_d = has_bar_d & (bar_dx_d >= -0.15) & (bar_dx_d <= 1.35) & (roll_seq_tick < 115)
                    past_b_d = has_bar_d & ((bar_dx_d < -0.15) | (roll_seq_tick >= 115))
                    past_b_d_flag = past_b_d | (in_r & (~has_bar_d) & (roll_seq_tick >= 100))
                    trig_s = (in_r & (~has_bar_d) & (roll_seq_tick == 45)) | in_b_d
                    rec_s = (in_r & (~has_bar_d) & (roll_seq_tick == 100)) | past_b_d
                    done_w = (in_r & (~has_bar_d) & (roll_seq_tick >= 190)) | (has_bar_d & (backend.ticks >= 370))
                    if bool(trig_s.any()):
                        ub_t, _, cq_t = policy.codec.encode_cmd4(torch.tensor([1.80, 0.0, 0.0, -0.23], device=dev).unsqueeze(0).expand(int(trig_s.sum()), -1))
                        cmd4_tgt[trig_s] = torch.tensor([1.80, 0.0, 0.0, -0.23], device=dev)
                        u_bin_cur[trig_s] = ub_t
                        cmd4_q_cur[trig_s] = cq_t
                    if bool(rec_s.any()):
                        ub_r, _, cq_r = policy.codec.encode_cmd4(torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev).unsqueeze(0).expand(int(rec_s.sum()), -1))
                        cmd4_tgt[rec_s] = torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev)
                        u_bin_cur[rec_s] = ub_r
                        cmd4_q_cur[rec_s] = cq_r
                    ok_rec_d = ((has_bar_d & past_b_d) | ((~has_bar_d) & (roll_seq_tick >= 80))) & (backend.mechanics['pelvis_height'] >= 0.78) & (backend.mechanics['upright'] >= 0.84)
                    roll_recov_streak.copy_(torch.where(ok_rec_d, roll_recov_streak + 1, torch.zeros_like(roll_recov_streak)))
                    grace_nb = (~has_bar_d) & (((roll_seq_tick >= 45) & (roll_seq_tick < 100)) | ((roll_seq_tick >= 100) & (roll_seq_tick < 155) & (roll_recov_streak < 15)))
                    grace_hb = has_bar_d & (bar_dx_d <= 1.08) & (backend.ticks < 370) & (roll_recov_streak < 15)
                    roll_grace_buf.copy_(grace_nb | grace_hb)
                    roll_seq_tick[in_r] += 1
                    if bool(done_w.any()):
                        roll_seq_tick[done_w] = -1
                        roll_recov_streak[done_w] = 0
                        roll_grace_buf[done_w] = False
                        roll_bar_xy[done_w] = 0.0
                else:
                    roll_grace_buf.zero_()
                if a.recoverable_falls:
                    pz_tr = raw_cur[:, 0]
                    up_tr = raw_cur[:, 6]
                    now_down_tr = ((pz_tr < 0.45) | (up_tr < 0.55)) & ((~roll_grace_buf) | past_b_d_flag)
                    up_ok_tr = (pz_tr >= 0.72) & (up_tr >= 0.80)
                    up_streak_buf.copy_(torch.where(up_ok_tr, up_streak_buf + 1, torch.zeros_like(up_streak_buf)))
                    down_ticks_buf.copy_(
                        torch.where(
                            now_down_tr,
                            down_ticks_buf + 1,
                            torch.where(up_streak_buf >= 10, torch.zeros_like(down_ticks_buf), down_ticks_buf),
                        )
                    )
                    # Non-terminating fall grace (6.0 s = 300 ticks) except unrecovered timeout
                    roll_grace_buf.logical_or_(down_ticks_buf < 300)

                raw_adj = _adj_raw(raw_cur)
                raw2314 = _raw2314(raw_adj)
                jm = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                fc4 = _fc4()
                with torch.no_grad():
                    obs164, _, _ = compute_axis_obs(
                        raw2314, qpos_live, qvel_live, indep_q_t, indep_d_t,
                        q_def_t, half_rng_t, fc4, a_filt_t, cmd4_q_cur,
                    )
                    use_roll_t = (cmd4_q_cur[:, 3] < -0.20) if roll_t_actor is not None else torch.zeros((n,), device=dev, dtype=torch.bool)
                    terr_cur = _sample_terrain_gaze(raw_adj, is_roll_or_down=(use_roll_t | in_getup_mode | (raw_adj[:, 0] < 0.50) | (raw_adj[:, 6] < 0.65)))
                    a_cmd = t_actor.mean_only(t_norm(_teacher_obs(obs164, terr_cur, t_obs_dim))).clamp(-1.0, 1.0)
                    if roll_t_actor is not None:
                        if bool(use_roll_t.any()):
                            obs_rt = _teacher_obs(obs164[use_roll_t], (terr_cur[use_roll_t] if terr_cur is not None else None), roll_t_obs_dim)
                            a_cmd[use_roll_t] = roll_t_actor.mean_only(roll_t_norm(obs_rt)).clamp(-1.0, 1.0)
                    use_so_t = torch.zeros((n,), device=dev, dtype=torch.bool)
                    if so_t_actor is not None:
                        st_near = arena_curr.active_step_mask(qpos_live) if arena_curr is not None else torch.zeros((n,), device=dev, dtype=torch.bool)
                        use_so_t = (~use_roll_t) & (~in_getup_mode) & ((cmd4_q_cur[:, 3] >= 0.038) | (st_near & (cmd4_q_cur[:, 3] >= -0.02)))
                        if bool(use_so_t.any()):
                            obs_so = _teacher_obs(obs164[use_so_t], (terr_cur[use_so_t] if terr_cur is not None else None), so_t_obs_dim)
                            a_cmd[use_so_t] = so_t_actor.mean_only(so_t_norm(obs_so)).clamp(-1.0, 1.0)
                    if gt_t_actor is not None:
                        pz_e = raw_adj[:, 0]
                        up_e = raw_adj[:, 6]
                        # Hysteresis get-up routing: NEVER hijack upright turns, strafes, rough-rock crouches, or mild stumbles.
                        # Enter get-up only when genuinely fallen (pz < 0.44 | up < 0.52) or post-dive on the floor,
                        # and ride gt_t_actor smoothly until fully upright (pz >= 0.76 & up >= 0.84).
                        enter_gt = (~use_roll_t) & (
                            (pz_e < 0.44) | (up_e < 0.52) | (past_b_d_flag & ((pz_e < 0.56) | (up_e < 0.68)))
                        )
                        exit_gt = (pz_e >= 0.76) & (up_e >= 0.84)
                        in_getup_mode.copy_(((in_getup_mode & (~exit_gt)) | enter_gt) & (~use_roll_t))
                        # On spawned-fallen worlds with randomized hc (incl. -0.23), STILL route to gt_t_actor so shunt learns!
                        use_gt_t = in_getup_mode | (world_is_fallen & (~exit_gt) & (backend.ticks < 220))
                        if bool(use_gt_t.any()):
                            # Zero impulse channels 2304:2314 matching gt_t_actor specialist training distribution!
                            r2314_gt = raw2314[use_gt_t].clone()
                            r2314_gt[:, 2304:2314] = 0.0
                            obs164_gt = obs164[use_gt_t].clone()
                            obs164_gt[:, 148] = 0.65
                            obs164_gt[:, 149:151] = 0.0
                            obs164_gt[:, 153:163] = 0.0
                            obs164_gt[:, 163] = 0.0
                            obs_gt = _teacher_obs(obs164_gt, (terr_cur[use_gt_t] if terr_cur is not None else None), gt_t_obs_dim)
                            a_cmd[use_gt_t] = gt_t_actor.mean_only(gt_t_norm(obs_gt)).clamp(-1.0, 1.0)
                    else:
                        use_gt_t = torch.zeros((n,), device=dev, dtype=torch.bool)
                    a_filt_t.copy_((1.0 - t_alpha) * a_filt_t + t_alpha * a_cmd)
                    qd = actions_to_qdes(a_filt_t, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                    targ_700 = mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm, qd).clamp(-1.0, 1.0)
                    if roll_mapper is not None and bool(use_roll_t.any()):
                        targ_700[use_roll_t] = roll_mapper.pd_targets_to_actions(qpos_live[use_roll_t], qvel_live[use_roll_t], actlen_live[use_roll_t], actvel_live[use_roll_t], jm[use_roll_t], qd[use_roll_t]).clamp(-1.0, 1.0)
                    if so_mapper is not None and bool(use_so_t.any()):
                        targ_700[use_so_t] = so_mapper.pd_targets_to_actions(qpos_live[use_so_t], qvel_live[use_so_t], actlen_live[use_so_t], actvel_live[use_so_t], jm[use_so_t], qd[use_so_t]).clamp(-1.0, 1.0)
                    if gt_mapper is not None and bool(use_gt_t.any()):
                        targ_700[use_gt_t] = gt_mapper.pd_targets_to_actions(qpos_live[use_gt_t], qvel_live[use_gt_t], actlen_live[use_gt_t], actvel_live[use_gt_t], jm[use_gt_t], qd[use_gt_t]).clamp(-1.0, 1.0)

                    x_n = policy.normalize(raw_adj)
                    d_f, nxt_mem = causal_delta_step(x_n, mem_state)
                    mem_state.copy_(nxt_mem)
                    pre_s, _, _ = policy.forward_pre_tanh(
                        raw_adj, u_binary=u_bin_cur,
                        terrain_obs=(terr_cur if policy.terrain_dim > 0 else None),
                        optogenetic_clamp=True, x_norm=x_n, d_feat=d_f,
                    )
                    s_700 = torch.tanh(pre_s).clamp(-1.0, 1.0)

                use_t_1d = torch.as_tensor(world_use_teacher, device=dev, dtype=torch.bool)
                if a.recoverable_falls and has_getup_support and float(a.getup_prob) > 0.0:
                    # Raised max_dt to 220 ticks (4.4 s) for BOTH spawned-fallen & mid-episode uneven falls!
                    ok_upright = (~use_gt_t) & (raw_adj[:, 6] > 0.70) & (raw_adj[:, 0] > 0.56)
                    ok_getup = use_gt_t & (raw_adj[:, 0] > 0.05) & (down_ticks_buf < 220)
                    ok_dive = use_roll_t & (raw_adj[:, 0] > 0.06) & (roll_seq_tick < 115)
                    ok_add = ok_upright | ok_getup | ok_dive
                else:
                    ok_add = ((roll_seq_tick >= 45) & roll_grace_buf & (raw_adj[:, 0] > 0.06)) | ((raw_adj[:, 6] > 0.72) & (raw_adj[:, 0] > 0.58) & (down_ticks_buf == 0))
                if bool(ok_add.any()):
                    ring.add_batch(
                        x_n[ok_add], d_f[ok_add], u_bin_cur[ok_add], targ_700[ok_add],
                        terr=(terr_cur[ok_add] if (policy.terrain_dim > 0 and terr_cur is not None) else None),
                    )
                    if roll_t_actor is not None:
                        add_rl = ok_add & use_roll_t & use_t_1d & (roll_seq_tick < 115)
                        if bool(add_rl.any()):
                            for _ in range(2):
                                ring.add_batch(
                                    x_n[add_rl], d_f[add_rl], u_bin_cur[add_rl], targ_700[add_rl],
                                    terr=(terr_cur[add_rl] if (policy.terrain_dim > 0 and terr_cur is not None) else None),
                                )
                use_t = use_t_1d.unsqueeze(-1)
                exec_700 = torch.where(use_t, targ_700, s_700).clamp(-1.0, 1.0)
                obs_nx, _, term, trunc = backend.step(exec_700)
                support_tr.update(xpos_live[:, pel_bid, 2], _foot_z4(), floor_z=floor_z)
                total_steps += n

                # Early-reset spawned-fallen worlds 45 ticks after standing so BinaryDACRing gets ~4x more get-up transitions!
                gt_early_done = world_is_fallen & (up_streak_buf >= 45) & (backend.ticks >= 80)
                if bool(gt_early_done.any()):
                    backend.needs_reset[gt_early_done] = True
                done_idx = torch.nonzero(term | trunc | gt_early_done, as_tuple=False).flatten()
                if len(done_idx):
                    for i_d in done_idx.tolist():
                        if not world_use_teacher[i_d]:
                            win_s[0] += 1
                            win_s[1] += int(not bool(term[i_d]))
                    raw_cur = backend.reset(done_idx)
                    if len(done_idx) != n:
                        raw_cur = backend.observation
                    _reset_local(done_idx, resample_cmd=True)
                else:
                    raw_cur = obs_nx

            collect_s = max(1e-3, time.monotonic() - t0)
            policy.train()
            loss_sum = rmse_sum = cnt = 0
            if ring.size >= max(256, a.dagger_batch // 4):
                def _bc_loss(pre_l: torch.Tensor, pred_l: torch.Tensor, targ_l: torch.Tensor):
                    e_act = (pred_l - targ_l).square().mean()
                    e_exc = (torch.sigmoid(5.0 * (pred_l - 0.5)) - torch.sigmoid(5.0 * (targ_l - 0.5))).square().mean()
                    p_targ = torch.atanh((targ_l * 0.98).clamp(-0.98, 0.98))
                    e_pre = F.smooth_l1_loss(pre_l, p_targ)
                    return e_act + 0.5 * e_exc + 0.05 * e_pre, e_act

                lv_drop_p = 0.0 if policy.zero_oracle_linvel else (float(a.linvel_drop_prob) if float(a.linvel_drop_prob) >= 0.0 else (0.20 if a.yaw_invariant_prop else 0.0))
                x_zero_lv2 = (-policy.mean[86:88] / policy.scale[86:88]).view(1, 2)
                for _ in range(a.dagger_updates):
                    xb, db, ub, yb, tb = ring.sample(a.dagger_batch)
                    if lv_drop_p > 0.0:
                        # Coherent pre-norm horizontal v_xy attenuation (NEVER drop v_z at 88, NEVER hallucinate +0.94 m/s mean,
                        # and consistently scale temporal velocity deltas db[:, 86:88] & db[:, 275:277]!)
                        m_lv = torch.rand((xb.shape[0], 1), device=dev) < lv_drop_p
                        if bool(m_lv.any()):
                            xb = xb.clone()
                            db = db.clone()
                            lv_scale = torch.where(
                                torch.rand((xb.shape[0], 1), device=dev) < 0.50,
                                torch.zeros((xb.shape[0], 1), device=dev),
                                torch.empty((xb.shape[0], 1), device=dev).uniform_(0.15, 0.50),
                            )
                            xb[:, 86:88] = torch.where(m_lv, x_zero_lv2 + (xb[:, 86:88] - x_zero_lv2) * lv_scale, xb[:, 86:88])
                            db[:, 86:88] = torch.where(m_lv, db[:, 86:88] * lv_scale, db[:, 86:88])
                            db[:, 275:277] = torch.where(m_lv, db[:, 275:277] * lv_scale, db[:, 275:277])
                    pre_700, _, _ = policy.forward_pre_tanh(
                        xb, u_binary=ub, terrain_obs=tb, optogenetic_clamp=True, x_norm=xb, d_feat=db,
                    )
                    pred_700 = torch.tanh(pre_700)
                    loss_orig, err_act = _bc_loss(pre_700, pred_700, yb)
                    # Stage 15: Explicit fallen-posture supervision on ascending postural shunt P -| H (0 when fallen, 1 when upright!)
                    loss_shunt = torch.zeros((), device=dev, dtype=torch.float32)
                    if policy.shunt_proj is not None and getattr(policy, '_last_shunt_gate', None) is not None:
                        pz_est = xb[:, 0] * policy.scale[0] + policy.mean[0]
                        up_est = xb[:, 6] * policy.scale[6] + policy.mean[6]
                        shunt_tgt = ((pz_est >= 0.56) & (up_est >= 0.68)).float().unsqueeze(-1).expand_as(policy._last_shunt_gate)
                        loss_shunt = F.binary_cross_entropy(policy._last_shunt_gate.clamp(1e-5, 1.0 - 1e-5), shunt_tgt)
                    if a.mirror_augment:
                        xb_m = xb[:, raw_p_t] * raw_s_t
                        db_m = db[:, d_p_t] * d_s_t
                        ub_m = mirror_u_binary(ub, u_lut_lat, u_lut_turn)
                        yb_m = yb[:, act700_p_t]
                        tb_m = (tb[:, terr_p_t] * terr_s_t) if (tb is not None and terr_p_t is not None) else tb
                        pre_700_m, _, _ = policy.forward_pre_tanh(
                            xb_m, u_binary=ub_m, terrain_obs=tb_m, optogenetic_clamp=True, x_norm=xb_m, d_feat=db_m,
                        )
                        pred_700_m = torch.tanh(pre_700_m)
                        loss_mir, _ = _bc_loss(pre_700_m, pred_700_m, yb_m)
                        if policy.shunt_proj is not None and getattr(policy, '_last_shunt_gate', None) is not None:
                            loss_shunt = 0.5 * (loss_shunt + F.binary_cross_entropy(policy._last_shunt_gate.clamp(1e-5, 1.0 - 1e-5), shunt_tgt))
                        loss = 0.5 * (loss_orig + loss_mir) + 0.05 * loss_shunt
                    else:
                        loss = loss_orig + 0.05 * loss_shunt
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    loss_sum += float(loss.detach())
                    rmse_sum += float(err_act.detach().sqrt())
                    cnt += 1

            if heartbeat is not None:
                heartbeat.beat()
            it += 1
            is_last = (time.monotonic() - started >= a.seconds) or (a.out / 'STOP').exists()
            det_m = {}
            if it % 15 == 0 or is_last:
                ev = _run_det_dac_eval(silence_hubs=False, restore_train=True)
                raw_cur = ev.pop('raw_cur')
                ev.pop('per_profile', None)
                det_m = ev
                save_flywire_dac_checkpoint(policy, a.out / 'dac-latest.pt', phase='dagger', iteration=it, steps=total_steps)
                gate_ok = (ev['det_zero_fall_surv'] >= 0.72 and ((not getup_eval_enabled) or float(ev.get('det_getup_rate') or 0.0) >= 0.45)) or (best_score <= -990.0 and ev['det_zero_fall_surv'] >= 0.65 and is_last)
                if ev['det_dac_score'] > best_score and gate_ok:
                    best_score = ev['det_dac_score']
                    save_flywire_dac_checkpoint(policy, a.out / 'dac-best.pt', phase='dagger', iteration=it, steps=total_steps)

            row = dict(
                algo='flywire_dac_v1', iteration=it, steps=total_steps,
                beta=round(cur_beta[0], 3), lr=round(lr_cur, 6),
                decisions_per_s=round((a.steps * n) / collect_s, 1),
                bc_loss=round(loss_sum / max(1, cnt), 5),
                bc_rmse=round(rmse_sum / max(1, cnt), 5),
                student_surv_rate=round(win_s[1] / win_s[0], 4) if win_s[0] > 0 else None,
                **det_m,
                ring_size=ring.size, wall=round(time.monotonic() - started, 1),
            )
            log.write(json.dumps(row) + '\n'); log.flush()
            print(json.dumps(row), flush=True)

        final_p = a.out / 'dac-final.pt'
        save_flywire_dac_checkpoint(policy, final_p, phase='dagger', iteration=it, steps=total_steps)
        del ring
        torch.cuda.empty_cache()

        # Run full binary-stimulation benchmark + causal silence_hubs=True ablation on best checkpoint
        best_p = a.out / 'dac-best.pt'
        eval_ckpt = best_p if best_p.exists() else final_p
        ck_ev = torch.load(eval_ckpt, map_location='cpu', weights_only=False)
        policy.load_state_dict(ck_ev['state_dict'], strict=True)
        ev_normal = _run_det_dac_eval(silence_hubs=False, n_ticks=380, eval_start_tick=60, restore_train=False)
        ev_normal.pop('raw_cur', None)
        ev_silenced = _run_det_dac_eval(silence_hubs=True, n_ticks=380, eval_start_tick=60, restore_train=False)
        ev_silenced.pop('raw_cur', None)
        report = dict(ckpt=str(eval_ckpt), normal_binary_dac=ev_normal, silence_hubs_ablation=ev_silenced)
        (a.out / 'eval_dac_s5.json').write_text(json.dumps(report, indent=2))
        print(f'[DAC Eval Summary] normal={ev_normal["det_surv"]:.3f} (err_fwd={ev_normal["err_fwd"]:.3f}, err_lat={ev_normal["err_lat"]:.3f}, err_yaw={ev_normal["err_yaw"]:.3f}, err_h={ev_normal["err_h"]:.3f}) | silence_hubs={ev_silenced["det_surv"]:.3f} (err_fwd={ev_silenced["err_fwd"]:.3f}, err_yaw={ev_silenced["err_yaw"]:.3f}, err_h={ev_silenced["err_h"]:.3f})', flush=True)
    finally:
        if heartbeat is not None:
            heartbeat.close()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cloud-unthrottled', action='store_true')
    p.add_argument('--teacher-ckpt', type=Path, required=True)
    p.add_argument('--roll-teacher-ckpt', type=Path, default=None)
    p.add_argument('--step-over-teacher-ckpt', type=Path, default=None)
    p.add_argument('--getup-teacher-ckpt', type=Path, default=None)
    p.add_argument('--ref-ckpt', type=Path, required=True)
    p.add_argument('--templates-npz', type=Path, required=True)
    p.add_argument('--omni-clips-npz', type=Path, default=None)
    p.add_argument('--dac-config', type=Path, default=DEFAULT_DAC_CONFIG)
    p.add_argument('--connectome-path', type=Path, default=None)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--worlds', type=int, default=512)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--horizon', type=int, default=750)
    p.add_argument('--push-prob', type=float, default=0.40)
    p.add_argument('--resume', type=Path, default=None)
    p.add_argument('--decoder-hidden', type=int, default=384)
    p.add_argument('--decoder-layers', type=int, default=1)
    p.add_argument('--prop-hidden', type=int, default=0)
    p.add_argument('--terrain-dim', type=int, default=0)
    p.add_argument('--norm-mode', choices=('clamp', 'soft_tail'), default='clamp')
    p.add_argument('--yaw-invariant-prop', action='store_true')
    p.add_argument('--zero-oracle-linvel', action='store_true')
    p.add_argument('--postural-shunt', action='store_true')
    p.add_argument('--linvel-drop-prob', type=float, default=-1.0)
    p.add_argument('--recalibrate-obs-norm', action='store_true')
    # Off by default: L/R mirrored templates + commands already balance MuJoCo physics cleanly, whereas
    # synthetic 700-muscle target relabeling introduces RMSE ~0.124 label noise from tendon/QP asymmetries.
    p.add_argument('--mirror-augment', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--enable-roll', action='store_true')
    p.add_argument('--roll-prob', type=float, default=0.14)
    p.add_argument('--arena-model', action='store_true')
    p.add_argument('--arena-curriculum', action='store_true')
    p.add_argument('--arena-prob', type=float, default=0.25)
    p.add_argument('--getup-clips-npz', type=Path, default=None)
    p.add_argument('--getup-prob', type=float, default=0.20)
    p.add_argument('--recoverable-falls', action='store_true')
    p.add_argument('--mapper-iters', type=int, default=15)
    p.add_argument('--seconds', type=float, default=1800.0)
    p.add_argument('--dagger-ring-size', type=int, default=160_000)
    p.add_argument('--dagger-updates', type=int, default=32)
    p.add_argument('--dagger-batch', type=int, default=1024)
    p.add_argument('--dagger-lr', type=float, default=1.0e-3)
    p.add_argument('--dagger-beta-start', type=float, default=0.85)
    p.add_argument('--dagger-beta-end', type=float, default=0.15)
    p.add_argument('--teacher-warmup-iters', type=int, default=8)
    p.add_argument('--pause-ms', type=float, default=9.0)
    p.add_argument('--substep-pause-ms', type=float, default=3.5)
    p.add_argument('--warp-limit', type=float, default=4.2e9)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261217)
    return p.parse_args()


def main():
    a = parse_args()
    _train_dac_main(a)


if __name__ == '__main__':
    main()
