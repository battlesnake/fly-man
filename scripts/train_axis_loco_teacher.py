"""Multi-Axis Locomotion & Recovery Teacher (`axis_loco_v1`) for Stage 5 FlyWire Binary-DAC.

Trains a 37-DOF heading-invariant `LatticeActor` conditioned on 4 continuous command axes:
  `cmd4 = [v_fwd_cmd (m/s), v_lat_cmd (m/s), yaw_rate_cmd (rad/s), height_cmd (m vs 0.92)]`
spanning standing, slow/normal/fast walking, jogging/running, backward stepping, lateral
strafing, left/right turning, crouch/tall posture modulation, and push recovery.

Initializes via Behavior Cloning on real mocap clips (`teacher_walk380.npz` + `omni_clip_bank_v2.npz`)
and refines with Warp GPU PPO + AMP + conditional `NaturalGaitSymTracker` (preserving 0.86 Hz
symmetric walk with arm swing on neutral-walk commands).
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.train_axis_loco_teacher', *sys.argv[1:]], _env)

import argparse
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from human_fly.axis_symmetry import (
    build_obs164_act37_mirror_maps,
    build_qpos_qvel_mirror_maps,
    build_symmetric_stand_qpos,
    mirror_qpos_qvel,
    summarize_bilateral_walk_metrics,
    symmetrize_obs_norm_,
)
from human_fly.muscle_mapper import (
    _ARM_DOFS,
    MuscleMapper,
    SkeletonStructure,
    arm_muscle_indices,
    extract_skeleton_structure,
    extract_warp_moment,
)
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
from scripts.train_bridge_walk_teacher import (
    DEFAULT_NATURAL_GAIT_TARGETS,
    NaturalGaitSymTracker,
    _setup_warp,
    compute_heading_rel_kinematics,
    natural_gait_indices,
    summarize_det_gait_metrics,
)
from scripts.train_gated_amp_teacher import AMP_FEAT_DIM, AMPDiscriminator, AMPReplayRing, update_amp_discriminator
from scripts.train_hier_omni_teacher import (
    ACT_DIM,
    LatticeActor,
    LatticeValueNet,
    RunningObsNorm,
    actions_to_qdes,
    build_default_pose_and_spans,
    compute_hier_obs,
    ppo_lattice_update,
    qdes_to_actions,
)
from scripts.train_standalone_teacher import _schedule_aux_v3

OBS_DIM_AXIS = 164
NOMINAL_PELVIS_Z = 0.92

AXIS_CLIPS = {
    'stand_to_walk', 'walk_backwards', 'walk_back_stop_fwd', 'retreat', 'quick_retreat',
    'stand_to_run_back', 'run_back_stop_fwd', 'turn_left_45', 'turn_right_45',
    'turn_left_90', 'turn_right_90', 'turn_around_180', 'run_turn_135',
    'ma_sidestep_left', 'ma_sidestep_right', 'dodge_left', 'dodge_right', 'quick_sidestep_r',
    'run_fwd', 'run_change_dir', 'run_jump_walk',
    'ma_duck_left', 'ma_duck_right', 'ma_crouch_ready', 'ma_bounce',
    'sway_recover', 'swing_arms', 'basketball_shuffle',
}

# Fixed 13 deterministic eval profiles: (name, v_fwd, v_lat, yaw_rate, height_cmd, push_N)
DET_EVAL_PROFILES = [
    ('stand', 0.00, 0.00, 0.00, 0.00, 0.0),
    ('slow_walk', 0.60, 0.00, 0.00, 0.00, 0.0),
    ('normal_walk', 1.05, 0.00, 0.00, 0.00, 0.0),
    ('jog', 1.80, 0.00, 0.00, 0.00, 0.0),
    ('fast_run', 2.10, 0.00, 0.00, 0.00, 0.0),
    ('back_step', -0.30, 0.00, 0.00, 0.00, 0.0),
    ('turn_left', 0.90, 0.00, 0.85, 0.00, 0.0),
    ('turn_right', 0.90, 0.00, -0.85, 0.00, 0.0),
    ('strafe_left', 0.05, 0.75, 0.00, 0.00, 0.0),
    ('strafe_right', 0.05, -0.75, 0.00, 0.00, 0.0),
    ('crouch_walk', 0.65, 0.00, 0.00, -0.16, 0.0),
    ('push_walk', 1.05, 0.00, 0.00, 0.00, 140.0),
    ('step_over', 0.72, 0.00, 0.00, 0.054, 0.0),
    ('frontal_jab', 1.05, 0.00, 0.00, 0.00, -165.0),
]
ROLL_EVAL_PROFILE = ('double_bar_roll', 1.80, 0.00, 0.00, -0.23, 0.0)
GETUP_EVAL_PROFILES = [
    ('getup_supine', 0.85, 0.00, 0.00, 0.00, 0.0),
    ('getup_prone', 0.85, 0.00, 0.00, 0.00, 0.0),
    ('getup_side', 0.85, 0.00, 0.00, 0.00, 0.0),
]


def _set_mj_human_state(model, d, qp, qv, act_v=0.05, floor_z: float = 0.0, *, forward_only: bool = False) -> None:
    """Write human slice (<=nq_h, <=nv_h) safely onto standard or Stage-6 arena MjData."""
    import mujoco
    mujoco.mj_resetData(model, d)
    d.qpos[:len(qp)] = qp
    d.qvel[:len(qv)] = qv
    d.act[:] = act_v
    d.xfrc_applied[:] = 0
    if model.nmocap > 0:
        d.mocap_pos[:, 2] = floor_z - 5.0
    if forward_only:
        mujoco.mj_forward(model, d)
    else:
        mujoco.mj_fwdPosition(model, d)
        mujoco.mj_fwdVelocity(model, d)


def _build_settled_fallen_templates(model, q_maps, floor_z: float, n_base: int | None = None) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Synthesize diverse supine/prone/lateral floor poses settled via MuJoCo contact physics."""
    import mujoco
    q_stand0, _ = build_symmetric_stand_qpos(model, q_maps, floor_z=floor_z)
    nq_h = min(86, model.nq)
    nv_h = min(85, model.nv)
    r_level = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    human_bids = [
        i for i in range(1, model.nbody)
        if not str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith('arena_')
    ]
    pelv_bid = int(model.body('pelvis').id)
    d = mujoco.MjData(model)
    out: list[tuple[np.ndarray, np.ndarray, str]] = []
    # 7 smooth biomechanical recovery tiers (36 base -> 72 mirrored) supporting asymmetric lunge & tripod bridges:
    # (world_roll_x_deg, world_pitch_y_deg, world_yaw_z_deg, knee_r, knee_l, hip_r, hip_l, sh_flex, elb_flex, kind)
    specs = [
        # Tier 0: Squat-to-stand bridges (4 base -> 8 mirrored)
        (0.0, 20.0, 0.0, 1.85, 1.85, 1.55, 1.55, 0.45, 0.60, 'squat'),
        (4.0, 24.0, 40.0, 1.95, 1.95, 1.65, 1.65, 0.55, 0.70, 'squat'),
        (-4.0, 22.0, -55.0, 1.80, 1.80, 1.50, 1.50, 0.40, 0.55, 'squat'),
        (0.0, 26.0, 145.0, 1.90, 1.90, 1.60, 1.60, 0.50, 0.65, 'squat'),
        # Tier 1: Half-kneel lunge bridge (6 base -> 12 mirrored)
        (0.0, 32.0, 0.0, 1.75, 2.10, 1.80, 0.55, 0.70, 0.55, 'lunge'),
        (4.0, 34.0, 45.0, 1.80, 2.15, 1.85, 0.50, 0.80, 0.50, 'lunge'),
        (-4.0, 30.0, -50.0, 1.70, 2.05, 1.75, 0.60, 0.65, 0.60, 'lunge'),
        (5.0, 36.0, 120.0, 1.85, 2.15, 1.85, 0.55, 0.90, 0.50, 'lunge'),
        (-5.0, 32.0, -125.0, 1.75, 2.10, 1.75, 0.50, 0.75, 0.55, 'lunge'),
        (0.0, 35.0, 175.0, 1.80, 2.10, 1.80, 0.55, 0.85, 0.50, 'lunge'),
        # Tier 2: Tripod bridge — one foot + hands planted (6 base -> 12 mirrored)
        (0.0, 46.0, 0.0, 1.95, 2.15, 1.85, 0.85, 1.30, 0.35, 'tripod'),
        (5.0, 48.0, 50.0, 2.00, 2.20, 1.90, 0.90, 1.35, 0.40, 'tripod'),
        (-5.0, 44.0, -55.0, 1.90, 2.10, 1.80, 0.80, 1.25, 0.35, 'tripod'),
        (6.0, 50.0, 130.0, 2.00, 2.20, 1.90, 0.95, 1.40, 0.40, 'tripod'),
        (-6.0, 46.0, -135.0, 1.95, 2.15, 1.85, 0.85, 1.30, 0.35, 'tripod'),
        (0.0, 52.0, 90.0, 2.05, 2.20, 1.90, 0.95, 1.45, 0.40, 'tripod'),
        # Tier 2b: Low-tripod & bear-crawl bridges (8 base -> 16 mirrored) filling [0.45, 0.55] m
        (0.0, 52.0, 0.0, 2.22, 2.22, 1.95, 1.25, 1.35, 0.45, 'low_tripod'),
        (5.0, 55.0, 55.0, 2.25, 2.25, 1.95, 1.25, 1.38, 0.45, 'low_tripod'),
        (-5.0, 56.0, -55.0, 2.22, 2.25, 1.95, 1.25, 1.35, 0.45, 'low_tripod'),
        (0.0, 58.0, 130.0, 2.25, 2.25, 1.98, 1.28, 1.40, 0.48, 'low_tripod'),
        (0.0, 68.0, 0.0, 2.10, 2.10, 1.95, 1.95, 1.40, 0.45, 'bear_crawl'),
        (5.0, 72.0, 60.0, 2.12, 2.08, 1.95, 1.95, 1.42, 0.48, 'bear_crawl'),
        (-5.0, 74.0, -65.0, 2.12, 2.15, 1.95, 1.95, 1.40, 0.52, 'bear_crawl'),
        (0.0, 76.0, 140.0, 2.05, 2.05, 1.95, 1.95, 1.42, 0.45, 'bear_crawl'),
        # Tier 3: Quadruped hands-and-knees (4 base -> 8 mirrored)
        (0.0, 56.0, 0.0, 2.05, 2.05, 1.40, 1.40, 1.35, 0.45, 'kneel'),
        (6.0, 60.0, 55.0, 2.15, 2.15, 1.50, 1.50, 1.45, 0.55, 'kneel'),
        (-6.0, 58.0, -65.0, 2.00, 2.00, 1.35, 1.35, 1.30, 0.40, 'kneel'),
        (0.0, 64.0, 135.0, 2.15, 2.15, 1.55, 1.55, 1.50, 0.50, 'kneel'),
        # Tier 4: High prone push-up / side-elbow prop (4 base -> 8 mirrored)
        (0.0, 72.0, 0.0, 1.25, 1.25, 0.90, 0.90, 1.30, 0.70, 'pushup'),
        (8.0, 74.0, 60.0, 1.35, 1.15, 0.95, 0.80, 1.35, 0.75, 'pushup'),
        (55.0, 25.0, 20.0, 1.30, 1.10, 0.95, 0.80, 0.95, 0.85, 'pushup'),
        (-55.0, -20.0, -35.0, 1.10, 1.30, 0.80, 0.95, 0.95, 0.85, 'pushup'),
        # Tier 5: Side & prone eval tiers (6 base -> 12 mirrored)
        (82.0, 8.0, 15.0, 0.85, 0.85, 0.65, 0.65, 0.55, 1.00, 'side'),
        (-82.0, -8.0, -25.0, 0.80, 0.80, 0.60, 0.60, 0.45, 1.00, 'side'),
        (0.0, 84.0, 0.0, 0.65, 0.65, 0.35, 0.35, 1.20, 1.15, 'prone'),
        (8.0, 82.0, 45.0, 0.90, 0.90, 0.60, 0.60, 1.35, 1.20, 'prone'),
        (-8.0, 86.0, -60.0, 0.45, 0.45, 0.20, 0.20, 1.05, 1.25, 'prone'),
        (6.0, 83.0, 145.0, 1.10, 1.10, 0.80, 0.80, 1.25, 1.10, 'prone'),
        # Tier 6: Half-rolled supine + exact flat supine eval tier (6 base -> 12 mirrored)
        (50.0, -62.0, 15.0, 1.15, 0.75, 0.85, 0.45, 0.35, 0.85, 'supine_roll'),
        (-50.0, -62.0, -25.0, 0.75, 1.15, 0.45, 0.85, 0.35, 0.85, 'supine_roll'),
        (0.0, -86.0, 0.0, 0.55, 0.55, 0.35, 0.35, -0.25, 0.65, 'supine'),
        (10.0, -84.0, 35.0, 0.95, 0.95, 0.75, 0.75, -0.20, 0.85, 'supine'),
        (-12.0, -88.0, -45.0, 1.25, 1.25, 0.95, 0.95, -0.35, 0.55, 'supine'),
        (8.0, -82.0, 110.0, 0.75, 0.75, 0.50, 0.50, -0.30, 0.95, 'supine'),
    ]
    j_map = {model.joint(i).name: int(model.jnt_qposadr[i]) for i in range(model.njnt)}
    n_use = len(specs) if n_base is None else int(n_base)
    for k in range(n_use):
        rx_d, ry_d, rz_d, kf_r, kf_l, hf_r, hf_l, sf, ef, kind = specs[k % len(specs)]
        q = q_stand0[:nq_h].copy()
        v = np.zeros((nv_h,), dtype=np.float64)
        q[0] = 0.0
        q[1] = 0.0
        cx, sx = math.cos(math.radians(rx_d)), math.sin(math.radians(rx_d))
        cy, sy = math.cos(math.radians(ry_d)), math.sin(math.radians(ry_d))
        cz, sz = math.cos(math.radians(rz_d)), math.sin(math.radians(rz_d))
        rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
        ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        r_tot = rz_m @ ry_m @ rx_m @ r_level
        q_quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_quat, r_tot.reshape(-1))
        q[3:7] = q_quat
        jit = 0.06 * ((k // len(specs)) - 0.5)
        elv_a = 1.25 if kind in ('tripod', 'low_tripod', 'bear_crawl', 'kneel', 'pushup', 'prone') else 0.0
        for nm, val in (
            ('knee_angle_r', max(0.2, kf_r + jit)), ('knee_angle_l', max(0.2, kf_l - jit)),
            ('hip_flexion_r', max(0.0, hf_r + jit)), ('hip_flexion_l', max(0.0, hf_l - jit)),
            ('shoulder_elv_r', sf + jit), ('shoulder_elv_l', sf - jit),
            ('elv_angle_r', elv_a), ('elv_angle_l', elv_a),
            ('elbow_flexion_r', ef), ('elbow_flexion_l', ef),
        ):
            if nm in j_map and j_map[nm] < nq_h:
                q[j_map[nm]] = float(val)
        # Lift just above ground before settling so no limb starts penetrated
        _set_mj_human_state(model, d, q, v, act_v=0.05, floor_z=floor_z, forward_only=True)
        min_bz = min(float(d.xpos[bid, 2]) for bid in human_bids)
        q[2] += (float(floor_z) + 0.04) - min_bz
        _set_mj_human_state(model, d, q, v, act_v=0.05, floor_z=floor_z, forward_only=True)
        for st_i in range(100):
            mujoco.mj_step(model, d)
            if st_i % 10 == 9:
                d.qvel[:nv_h] *= 0.65
        q_s = d.qpos[:nq_h].copy()
        v_s = np.clip(d.qvel[:nv_h].copy(), -1.0, 1.0) * 0.15
        pz_s = float(d.xpos[pelv_bid, 2]) - float(floor_z)
        if np.isfinite(q_s).all() and np.isfinite(v_s).all() and pz_s < 0.68:
            q_s[0] = 0.0
            q_s[1] = 0.0
            out.append((q_s, v_s, kind))
            qm_s, vm_s = mirror_qpos_qvel(q_s, v_s, q_maps)
            qm_s[0] = 0.0
            qm_s[1] = 0.0
            out.append((qm_s, vm_s, kind))
    return out


def compute_axis_obs(
    raw_2314: torch.Tensor,
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    indep_qpos_idx: torch.Tensor,
    indep_dof_idx: torch.Tensor,
    q_def: torch.Tensor,
    q_half_rng: torch.Tensor,
    foot_clr_4: torch.Tensor,
    a_prev: torch.Tensor,
    cmd4: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 164-D heading-invariant multi-axis observation (`obs163` w/ cue=0 + `height_cmd`)."""
    cue_zeros = torch.zeros((len(cmd4),), device=cmd4.device, dtype=cmd4.dtype)
    obs163, c_h, s_h = compute_hier_obs(
        raw_2314, qpos, qvel, indep_qpos_idx, indep_dof_idx,
        q_def, q_half_rng, foot_clr_4, a_prev, cmd4[:, :3], cue_zeros,
    )
    obs164 = torch.cat((obs163, cmd4[:, 3:4]), dim=-1)
    return obs164, c_h, s_h


def load_axis_mocap_data(
    model,
    struct: SkeletonStructure,
    body_id: dict[str, int],
    key_ids: list[int],
    walk_clip_npz: Path,
    omni_clips_npz: Path | None,
    dev: torch.device,
    jog_clips_npz: Path | None = None,
    extra_clips_npz: Path | None = None,
) -> dict[str, torch.Tensor]:
    """Extract 164-D BC transitions and AMP reference frames from walk + agile mocap clips."""
    import mujoco
    from human_fly.warp_observations import physical_batch

    q_def_np, pos_span_np, neg_span_np, half_rng_np = build_default_pose_and_spans(struct)
    q_def_t = torch.from_numpy(q_def_np).to(dev)
    pos_span_t = torch.from_numpy(pos_span_np).to(dev)
    neg_span_t = torch.from_numpy(neg_span_np).to(dev)
    half_rng_t = torch.from_numpy(half_rng_np).to(dev)
    indep_q_t = torch.from_numpy(struct.indep_qpos_idx).to(dev)
    indep_d_t = torch.from_numpy(struct.indep_dof_idx).to(dev)
    jnt_lo_t = torch.from_numpy(struct.jnt_lo).to(dev)
    jnt_hi_t = torch.from_numpy(struct.jnt_hi).to(dev)

    pelv_id = body_id['pelvis']
    floor_z = float(model.geom_pos[model.geom('floor').id, 2])
    tr_id, cr_id = body_id['toes_r'], body_id['calcn_r']
    tl_id, cl_id = body_id['toes_l'], body_id['calcn_l']
    q_maps = build_qpos_qvel_mirror_maps(model)
    d_cpu = mujoco.MjData(model)

    def _extract(
        npz_path: Path,
        allowed_clips: set[str] | None,
        fixed_walk: bool,
        force_hc: float | None = None,
        fixed_cmd4: tuple[float, float, float, float] | None = None,
    ):
        z = np.load(npz_path, allow_pickle=True)
        q_all = z['qpos']
        v_all = z['qvel']
        act_const = z['act'] if 'act' in z.files else np.full((model.nu,), 0.05, dtype=np.float64)
        ranges = json.loads(str(z['ranges'].item() if hasattr(z['ranges'], 'item') else z['ranges']))
        keep_ranges = [it for it in ranges if allowed_clips is None or it['clip'] in allowed_clips]
        if not keep_ranges:
            keep_ranges = ranges

        sel_idx, orig_pairs = [], []
        map_idx = {}
        for item in keep_ranges:
            s_i, e_i = int(item['start']), int(item['end'])
            for fi in range(s_i, e_i):
                map_idx[fi] = len(sel_idx)
                sel_idx.append(fi)
            for fi in range(s_i, e_i - 2):
                orig_pairs.append((map_idx[fi], map_idx[fi + 1], map_idx[fi + 2]))

        nf_orig = len(sel_idx)
        sel_arr = np.asarray(sel_idx, dtype=np.int64)
        q_orig = q_all[sel_arr]
        v_orig = v_all[sel_arr]
        q_mir, v_mir = mirror_qpos_qvel(q_orig, v_orig, q_maps)
        q_in = np.concatenate((q_orig, q_mir), axis=0)
        v_in = np.concatenate((v_orig, v_mir), axis=0)
        if act_const.ndim == 2:
            a_orig = act_const[sel_arr]
            a_in = np.concatenate((a_orig, a_orig), axis=0)
        else:
            a_in = act_const
        frame_pairs = list(orig_pairs) + [(p[0] + nf_orig, p[1] + nf_orig, p[2] + nf_orig) for p in orig_pairs]

        nf = len(q_in)
        qpos_c = np.zeros((nf, model.nq), dtype=np.float32)
        qvel_c = np.zeros((nf, model.nv), dtype=np.float32)
        act_c = np.zeros((nf, model.nu), dtype=np.float32)
        xpos_c = np.zeros((nf, model.nbody, 3), dtype=np.float32)
        xmat_c = np.zeros((nf, model.nbody, 3, 3), dtype=np.float32)
        alen_c = np.zeros((nf, model.nu), dtype=np.float32)
        avel_c = np.zeros((nf, model.nu), dtype=np.float32)

        for out_i in range(nf):
            _set_mj_human_state(
                model,
                d_cpu,
                q_in[out_i],
                v_in[out_i],
                a_in[out_i] if a_in.ndim == 2 else a_in,
                floor_z=floor_z,
                forward_only=True,
            )
            qpos_c[out_i] = d_cpu.qpos
            qvel_c[out_i] = d_cpu.qvel
            act_c[out_i] = d_cpu.act
            xpos_c[out_i] = d_cpu.xpos
            xmat_c[out_i] = d_cpu.xmat.reshape(model.nbody, 3, 3)
            alen_c[out_i] = d_cpu.actuator_length
            avel_c[out_i] = d_cpu.actuator_velocity

        vals = dict(
            qpos=torch.from_numpy(qpos_c).to(dev),
            qvel=torch.from_numpy(qvel_c).to(dev),
            act=torch.from_numpy(act_c).to(dev),
            xpos=torch.from_numpy(xpos_c).to(dev),
            xmat=torch.from_numpy(xmat_c).to(dev),
            actuator_length=torch.from_numpy(alen_c).to(dev),
            actuator_velocity=torch.from_numpy(avel_c).to(dev),
        )
        phys = physical_batch(vals, key_ids, pelv_id)
        raw_all = torch.cat((phys, torch.zeros((nf, 25), device=dev, dtype=torch.float32)), dim=1)
        fc4 = torch.stack((
            vals['xpos'][:, tr_id, 2] - floor_z, vals['xpos'][:, cr_id, 2] - floor_z,
            vals['xpos'][:, tl_id, 2] - floor_z, vals['xpos'][:, cl_id, 2] - floor_z,
        ), dim=-1)
        hn = torch.hypot(phys[:, 1], phys[:, 3]).clamp_min(1e-6)
        c_h, s_h = phys[:, 1] / hn, phys[:, 3] / hn
        if fixed_walk:
            cmd4 = torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32).unsqueeze(0).expand(nf, -1)
        elif fixed_cmd4 is not None:
            cmd4 = torch.tensor(list(fixed_cmd4), device=dev, dtype=torch.float32).unsqueeze(0).expand(nf, -1)
        else:
            vf_m = (c_h * phys[:, 86] + s_h * phys[:, 87]).clamp(-0.45, 2.30)
            vl_m = (-s_h * phys[:, 86] + c_h * phys[:, 87]).clamp(-0.65, 0.65)
            wy_m = phys[:, 91].clamp(-1.30, 1.30)
            hc_m = torch.full((nf,), float(force_hc), device=dev, dtype=torch.float32) if force_hc is not None else (phys[:, 0] - NOMINAL_PELVIS_Z).clamp(-0.20, 0.05)
            cmd4 = torch.stack((vf_m, vl_m, wy_m, hc_m), dim=-1)

        q_ind = vals['qpos'][:, indep_q_t].float()
        a_cur = qdes_to_actions(q_ind, q_def_t, pos_span_t, neg_span_t)
        obs164, _, _ = compute_axis_obs(
            raw_all, vals['qpos'], vals['qvel'], indep_q_t, indep_d_t,
            q_def_t, half_rng_t, fc4, a_cur, cmd4,
        )
        phi = obs164[:, :AMP_FEAT_DIM]
        ic = torch.as_tensor([p[0] for p in frame_pairs], device=dev, dtype=torch.long)
        in_ = torch.as_tensor([p[1] for p in frame_pairs], device=dev, dtype=torch.long)
        ila = torch.as_tensor([p[2] for p in frame_pairs], device=dev, dtype=torch.long)
        q_des_la = (q_ind[ic] + 1.4 * (q_ind[ila] - q_ind[ic])).clamp(jnt_lo_t, jnt_hi_t)
        a_targ = qdes_to_actions(q_des_la, q_def_t, pos_span_t, neg_span_t)
        return dict(obs=obs164[ic], act=a_targ, phi_curr=phi[ic], phi_next=phi[in_])

    wd = _extract(walk_clip_npz, None, True)
    if omni_clips_npz is not None and omni_clips_npz.exists():
        od = _extract(omni_clips_npz, AXIS_CLIPS, False)
        obs_all = torch.cat((wd['obs'], od['obs']), dim=0)
        act_all = torch.cat((wd['act'], od['act']), dim=0)
        phi_c = torch.cat((wd['phi_curr'], od['phi_curr']), dim=0)
        phi_n = torch.cat((wd['phi_next'], od['phi_next']), dim=0)
    else:
        obs_all, act_all, phi_c, phi_n = wd['obs'], wd['act'], wd['phi_curr'], wd['phi_next']

    if jog_clips_npz is not None and jog_clips_npz.exists():
        jd = _extract(jog_clips_npz, None, False, force_hc=0.0)
        jd_obs = jd['obs'].clone()
        jd_obs[:, 148] = jd_obs[:, 148].clamp(1.60, 2.35)
        jd_180 = jd_obs.clone()
        jd_180[:, 148] = 1.80
        jd_180[:, 149:151] = 0.0
        jd_210 = jd_obs.clone()
        jd_210[:, 148] = 2.10
        jd_210[:, 149:151] = 0.0
        run_fwd_obs = torch.cat((jd_obs, jd_180, jd_210), dim=0)
        run_fwd_act = torch.cat((jd['act'], jd['act'], jd['act']), dim=0)
        run_fwd_phi_c = jd['phi_curr']
        run_fwd_phi_n = jd['phi_next']
        obs_all = torch.cat((obs_all, jd_obs), dim=0)
        act_all = torch.cat((act_all, jd['act']), dim=0)
        phi_c = torch.cat((phi_c, jd['phi_curr']), dim=0)
        phi_n = torch.cat((phi_n, jd['phi_next']), dim=0)
    elif omni_clips_npz is not None and omni_clips_npz.exists():
        rfd = _extract(omni_clips_npz, {'run_fwd'}, False, fixed_cmd4=(1.80, 0.0, 0.0, 0.0))
        rf_obs_210 = rfd['obs'].clone()
        rf_obs_210[:, 148] = 2.10
        run_fwd_obs = torch.cat((rfd['obs'], rf_obs_210), dim=0)
        run_fwd_act = torch.cat((rfd['act'], rfd['act']), dim=0)
        run_fwd_phi_c = rfd['phi_curr']
        run_fwd_phi_n = rfd['phi_next']
    else:
        run_fwd_obs, run_fwd_act = wd['obs'], wd['act']
        run_fwd_phi_c, run_fwd_phi_n = wd['phi_curr'], wd['phi_next']
    if extra_clips_npz is not None and extra_clips_npz.exists():
        ed = _extract(extra_clips_npz, None, False)
        obs_all = torch.cat((obs_all, ed['obs']), dim=0)
        act_all = torch.cat((act_all, ed['act']), dim=0)
        phi_c = torch.cat((phi_c, ed['phi_curr']), dim=0)
        phi_n = torch.cat((phi_n, ed['phi_next']), dim=0)
        bt_m = (ed['obs'][:, 163] < -0.05) | (ed['obs'][:, 148] < 0.45)
        brake_trans_obs = ed['obs'][bt_m] if bool(bt_m.any()) else ed['obs']
        brake_trans_act = ed['act'][bt_m] if bool(bt_m.any()) else ed['act']
    else:
        brake_trans_obs = torch.empty((0, OBS_DIM_AXIS), device=dev, dtype=torch.float32)
        brake_trans_act = torch.empty((0, ACT_DIM), device=dev, dtype=torch.float32)
    return dict(
        obs=obs_all,
        act=act_all,
        phi_curr=phi_c,
        phi_next=phi_n,
        walk_obs=wd['obs'],
        walk_act=wd['act'],
        walk_phi_curr=wd['phi_curr'],
        walk_phi_next=wd['phi_next'],
        run_fwd_obs=run_fwd_obs,
        run_fwd_act=run_fwd_act,
        run_fwd_phi_curr=run_fwd_phi_c,
        run_fwd_phi_next=run_fwd_phi_n,
        brake_trans_obs=brake_trans_obs,
        brake_trans_act=brake_trans_act,
    )


def sample_axis_commands(n: int, rng: np.random.Generator, dev: torch.device, roll_prob: float = 0.0) -> torch.Tensor:
    """Sample diverse 4-axis locomotion targets `[v_fwd, v_lat, yaw_rate, height_cmd]`."""
    out = np.zeros((n, 4), dtype=np.float32)
    rp = max(0.0, min(0.25, float(roll_prob)))
    scale = 1.0 - rp
    names = ['walk_clean', 'turn_sweep', 'run_sweep', 'height_sweep', 'step_over', 'strafe_sweep', 'stand_quiet', 'speed_sweep', 'brake_sweep', 'combo_all']
    probs = [0.15 * scale, 0.15 * scale, 0.16 * scale, 0.10 * scale, 0.11 * scale, 0.08 * scale, 0.12 * scale, 0.04 * scale, 0.05 * scale, 0.04 * scale]
    if rp > 0.0:
        names.append('roll_sweep')
        probs.append(rp)
    cats = rng.choice(names, size=n, p=probs)
    for i, cat in enumerate(cats):
        if cat == 'walk_clean':
            out[i] = [float(rng.uniform(0.90, 1.20)), 0.0, 0.0, 0.0]
        elif cat == 'stand_quiet':
            out[i] = [0.0, 0.0, 0.0, 0.0]
        elif cat == 'run_sweep':
            out[i] = [float(rng.uniform(1.70, 2.30)), 0.0, 0.0, 0.0]
        elif cat == 'speed_sweep':
            r = rng.random()
            if r < 0.50:
                vf = 0.0
            elif r < 0.78:
                vf = float(rng.uniform(-0.42, -0.10))
            else:
                vf = float(rng.uniform(0.35, 2.15))
            out[i] = [vf, 0.0, 0.0, float(rng.uniform(-0.02, 0.02))]
        elif cat == 'brake_sweep':
            r_bk = rng.random()
            if r_bk < 0.55:
                out[i] = [float(rng.uniform(-0.42, -0.14)), 0.0, 0.0, 0.0]
            elif r_bk < 0.80:
                out[i] = [0.0, 0.0, float(rng.uniform(-0.20, 0.20)), float(rng.uniform(-0.14, 0.0))]
            else:
                out[i] = [float(rng.uniform(0.15, 0.45)), 0.0, 0.0, float(rng.uniform(-0.12, 0.0))]
        elif cat == 'turn_sweep':
            vf = float(rng.uniform(0.65, 1.25))
            yr = float(rng.uniform(0.25, 1.05) * rng.choice([-1.0, 1.0]))
            out[i] = [vf, 0.0, yr, 0.0]
        elif cat == 'strafe_sweep':
            vf = float(rng.uniform(-0.08, 0.25))
            vl = float(rng.uniform(0.45, 0.85) * rng.choice([-1.0, 1.0]))
            out[i] = [vf, vl, 0.0, 0.0]
        elif cat == 'step_over':
            out[i] = [float(rng.uniform(0.60, 0.85)), 0.0, 0.0, 0.054]
        elif cat == 'height_sweep':
            vf = float(rng.uniform(0.0, 0.90))
            hc = float(rng.uniform(-0.17, -0.10)) if rng.random() < 0.82 else float(rng.uniform(0.036, 0.054))
            out[i] = [vf, 0.0, 0.0, hc]
        elif cat == 'roll_sweep':
            out[i] = [1.80, 0.0, 0.0, -0.23]
        else:
            out[i] = [
                float(rng.uniform(-0.20, 1.75)),
                float(rng.uniform(-0.65, 0.65)),
                float(rng.uniform(-0.85, 0.85)),
                float(rng.uniform(-0.16, 0.03)),
            ]
    return torch.from_numpy(out).to(dev)


def _train_main(a):
    import mujoco
    from human_fly.batched_task import advantages
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.free_mocap import BODY, PREPARED
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.mocap_learning import rate_command
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_resident_reset import ResidentResetBank
    from scripts.gpu_dapg import load_graph_student

    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    wp, mjw, put_pinned_model, versions, heartbeat = _setup_warp(a.device, a.cloud_unthrottled, a.warp_limit)
    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(int(rng.integers(2**62)))

    if a.arena_model:
        from human_fly.terrain_arena import ArenaWarpCurriculum, build_or_load_arena_model
        model = build_or_load_arena_model()
    else:
        ArenaWarpCurriculum = None
        model = mujoco.MjModel.from_binary_path(str(BODY))
    floor_z_init = float(model.geom_pos[model.geom('floor').id, 2])
    struct = extract_skeleton_structure(model)
    mapper = MuscleMapper(
        struct,
        reg=1e-3,
        n_iters=a.mapper_iters,
        compensate_passive=True,
        arm_kp_scale=a.arm_kp_scale,
        arm_kd_scale=a.arm_kd_scale,
        elv_kp_scale=a.elv_kp_scale,
    ).to(dev)
    arm_m_idx = torch.from_numpy(arm_muscle_indices(struct, model)).to(dev)
    arm_dof_idx = torch.as_tensor([i for i, nm in enumerate(struct.indep_names) if nm in _ARM_DOFS], device=dev, dtype=torch.long)
    roll_enabled = a.roll_clips_npz is not None and a.roll_clips_npz.exists()
    roll_prob_eff = float(a.roll_prob) if roll_enabled else 0.0
    head_id = int(model.body('head_neck').id)
    print(
        f'[Axis Mapper] arm_kp_scale={a.arm_kp_scale}, arm_kd_scale={a.arm_kd_scale}, '
        f'elv_kp_scale={a.elv_kp_scale}, arm_muscles={len(arm_m_idx)}, arm_dofs={len(arm_dof_idx)}, roll_enabled={roll_enabled}',
        flush=True,
    )
    key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
    body_id = {model.body(i).name: i for i in range(model.nbody)}
    cmd_vec = rate_command('walk_forward', (1.0, 0.0), 1.0)
    helper = BalanceFeatures(model)

    obs_dim_eff = OBS_DIM_AXIS + int(a.extra_obs_dim)

    def _pad_obs_static(x164: torch.Tensor) -> torch.Tensor:
        if int(a.extra_obs_dim) <= 0 or x164.shape[-1] == obs_dim_eff:
            return x164
        pad = x164.new_zeros((*x164.shape[:-1], obs_dim_eff - x164.shape[-1]))
        if int(a.extra_obs_dim) >= EXTRA_SENSORY_DIM:
            pad[..., TERRAIN_SCAN_DIM] = -0.05  # relaxed level gaze pitch default
        return torch.cat((x164, pad), dim=-1)

    def _load_obs_norm_compat(dst_norm: RunningObsNorm, sd_src: dict) -> None:
        m_src = sd_src['mean'].to(dev).float()
        v_src = sd_src['var'].to(dev).float()
        c_src = sd_src['count'].to(dev)
        if m_src.shape[0] == dst_norm.mean.shape[0]:
            dst_norm.load_state_dict(sd_src)
        else:
            d0 = min(m_src.shape[0], dst_norm.mean.shape[0])
            dst_norm.mean.zero_()
            dst_norm.var.fill_(0.04)  # well-scaled ~0.2 std for terrain elevation & gaze radians
            dst_norm.mean[:d0].copy_(m_src[:d0])
            dst_norm.var[:d0].copy_(v_src[:d0])
            dst_norm.count.copy_(c_src)

    def _load_net_compat(net: nn.Module, sd_src: dict) -> None:
        cur = net.state_dict()
        for k, v in sd_src.items():
            if k not in cur:
                continue
            v_d = v.to(dev)
            if cur[k].shape == v_d.shape:
                cur[k].copy_(v_d)
            elif cur[k].ndim == 2 and v_d.ndim == 2 and cur[k].shape[0] == v_d.shape[0] and cur[k].shape[1] > v_d.shape[1]:
                cur[k].zero_()
                cur[k][:, :v_d.shape[1]].copy_(v_d)
        net.load_state_dict(cur)

    mocap_d = load_axis_mocap_data(
        model, struct, body_id, key_ids, a.walk_clip_npz, a.omni_clips_npz, dev,
        jog_clips_npz=a.jog_clips_npz, extra_clips_npz=a.extra_clips_npz,
    )
    if int(a.extra_obs_dim) > 0:
        for mk in ('obs', 'walk_obs', 'run_fwd_obs', 'brake_trans_obs'):
            if mk in mocap_d and mocap_d[mk] is not None and mocap_d[mk].ndim == 2:
                mocap_d[mk] = _pad_obs_static(mocap_d[mk])
    obs_norm = RunningObsNorm(obs_dim_eff).to(dev)
    actor = LatticeActor(obs_dim=obs_dim_eff, act_dim=ACT_DIM).to(dev)
    critic = LatticeValueNet(obs_dim=obs_dim_eff).to(dev)

    old_gt_mean = old_gt_std = None
    is_getup_resume = False
    resumed_asym_gate = False
    if a.resume is not None:
        ck = torch.load(a.resume, map_location='cpu', weights_only=False)
        resumed_asym_gate = bool(ck.get('asym_low_gate') is not None)
        is_getup_resume = bool(a.getup_specialist and float(ck['obs_norm_state_dict']['var'][0].sqrt().item()) > 0.25)
        if (not a.getup_specialist) or is_getup_resume:
            _load_obs_norm_compat(obs_norm, ck['obs_norm_state_dict'])
        else:
            old_gt_mean = ck['obs_norm_state_dict']['mean'].to(dev).float()
            old_gt_std = ck['obs_norm_state_dict']['var'].to(dev).float().clamp_min(1e-6).sqrt()
            obs_norm.update(mocap_d['obs'])
            obs_norm.update(mocap_d['walk_obs'])
            obs_norm.var.clamp_min_(2e-2)
        _load_net_compat(actor, ck['actor_state_dict'])
        if 'critic_state_dict' in ck and (not a.jog_specialist or a.skip_spec_bc) and (not a.roll_specialist or a.skip_spec_bc) and ((not a.getup_specialist) or is_getup_resume) and a.fuse_jog_ckpt is None:
            _load_net_compat(critic, ck['critic_state_dict'])
        actor.log_std_h.data.clamp_(math.log(0.14), math.log(0.24))
        actor.log_std_a.data.clamp_(math.log(0.10), math.log(0.16))
        if a.fuse_getup_ckpt is not None:
            old_m_f = obs_norm.mean.float().clone()
            old_s_f = obs_norm.var.float().clamp_min(1e-6).sqrt().clone()
            obs_norm.var[0].clamp_min_(0.09)
            obs_norm.var[1:5].clamp_min_(0.25)
            with torch.no_grad():
                new_m_f = obs_norm.mean.float()
                new_s_f = obs_norm.var.float().clamp_min(1e-6).sqrt()
                w0 = actor.trunk[0].weight
                b0 = actor.trunk[0].bias
                b0.copy_(b0 + w0 @ ((new_m_f - old_m_f) / old_s_f))
                w0.copy_(w0 * (new_s_f / old_s_f).unsqueeze(0))
        if a.getup_specialist:
            if is_getup_resume and (not a.getup_backward_chain):
                actor.log_std_h.data.clamp_(math.log(0.14), math.log(0.20))
                actor.log_std_a.data.clamp_(math.log(0.12), math.log(0.17))
            elif is_getup_resume:
                actor.log_std_h.data.fill_(math.log(0.18))
                actor.log_std_a.data.fill_(math.log(0.20))
            else:
                actor.log_std_h.data.fill_(math.log(0.18))
                actor.log_std_a.data.fill_(math.log(0.16))
    elif a.init_bridge is not None:
        ck_b = torch.load(a.init_bridge, map_location='cpu', weights_only=False)
        sd_n = ck_b['obs_norm_state_dict']
        obs_norm.mean[:163].copy_(sd_n['mean'][:163].to(dev))
        obs_norm.var[:163].copy_(sd_n['var'][:163].to(dev))
        obs_norm.count.copy_(sd_n['count'].to(dev))
        obs_norm.mean[148:151] = torch.tensor([1.0, 0.0, 0.0], device=dev)
        obs_norm.var[148:151] = torch.tensor([0.36, 0.09, 0.36], device=dev)
        obs_norm.mean[163] = 0.0
        obs_norm.var[163] = 0.01

        sd_a = ck_b['actor_state_dict']
        cur_a = actor.state_dict()
        for k, v in sd_a.items():
            if k == 'trunk.0.weight':
                cur_a[k][:, :163].copy_(v.to(dev))
                cur_a[k][:, 148:152].zero_()
                cur_a[k][:, 163].zero_()
            elif k in cur_a and cur_a[k].shape == v.shape:
                cur_a[k].copy_(v.to(dev))
        actor.load_state_dict(cur_a)
        actor.log_std_h.data.fill_(math.log(0.20))
        actor.log_std_a.data.fill_(math.log(0.12))

        if 'critic_state_dict' in ck_b:
            sd_c = ck_b['critic_state_dict']
            cur_c = critic.state_dict()
            for k, v in sd_c.items():
                if k == 'net.0.weight':
                    cur_c[k][:, :163].copy_(v.to(dev))
                    cur_c[k][:, 148:152].zero_()
                    cur_c[k][:, 163].zero_()
                elif k in cur_c and cur_c[k].shape == v.shape:
                    cur_c[k].copy_(v.to(dev))
            critic.load_state_dict(cur_c)
        print(f'[Axis Teacher Warm-Start] Loaded closed-loop bridge weights from {a.init_bridge.name} (expanded 163->164)', flush=True)
    else:
        obs_norm.update(mocap_d['obs'])
        obs_norm.update(mocap_d['walk_obs'])
        obs_norm.var.clamp_min_(1e-2)
        if a.getup_specialist:
            actor.log_std_h.data.fill_(math.log(0.45))
            actor.log_std_a.data.fill_(math.log(0.45 if a.getup_discovery else 0.35))
    q_maps = build_qpos_qvel_mirror_maps(model)
    m_maps = build_obs164_act37_mirror_maps(struct, extra_obs_dim=int(a.extra_obs_dim))
    op_t = torch.from_numpy(m_maps['obs_perm']).to(dev)
    osgn_t = torch.from_numpy(m_maps['obs_sign']).to(dev)
    ap_t = torch.from_numpy(m_maps['act_perm']).to(dev)
    asgn_t = torch.from_numpy(m_maps['act_sign']).to(dev)
    def _obs_norm_asym_gate(onorm) -> list[float]:
        return [
            float(onorm.mean[0].item()),
            float(onorm.var[0].clamp_min(1e-4).sqrt().item()),
            float(onorm.mean[3].item()),
            float(onorm.var[3].clamp_min(1e-4).sqrt().item()),
        ]

    use_asym_low_gate = bool(a.mirror_equivariant and (a.getup_specialist or a.roll_specialist or (a.fuse_getup_ckpt is not None and a.fuse_getup_ckpt.exists()) or resumed_asym_gate))
    asym_low_gate_cfg: list[float] | None = None
    if a.mirror_equivariant:
        symmetrize_obs_norm_(obs_norm, op_t, osgn_t)
        if use_asym_low_gate:
            asym_low_gate_cfg = _obs_norm_asym_gate(obs_norm)
            actor.set_mirror_maps(op_t, osgn_t, ap_t, asgn_t, asym_low_gate=asym_low_gate_cfg)
            print('[Axis Teacher Mirror] Enabled height-gated mirror equivariance (asym below pz=0.58/up=0.62)', flush=True)
        else:
            actor.set_mirror_maps(op_t, osgn_t, ap_t, asgn_t)
            print('[Axis Teacher Mirror] Enabled exact L/R mirror equivariance on actor + obs_norm', flush=True)
    obs_norm.eval()
    crouch_mc_idx = torch.nonzero(mocap_d['obs'][:, 163] < -0.06, as_tuple=False).flatten()
    run_mc_idx = torch.nonzero(mocap_d['obs'][:, 148] >= 1.45, as_tuple=False).flatten()
    print(f'[Axis Teacher Mocap] crouch_frames={len(crouch_mc_idx)} (hc<-0.06), run_frames={len(run_mc_idx)} (vf>=1.45)', flush=True)

    amp_disc = AMPDiscriminator(AMP_FEAT_DIM).to(dev)
    amp_disc.fit_normalizer(mocap_d['walk_phi_curr'])
    amp_opt = torch.optim.AdamW(amp_disc.parameters(), lr=1.5e-5, weight_decay=1e-4)
    fake_ring = AMPReplayRing(200_000, AMP_FEAT_DIM, dev)

    run_phi_c = mocap_d['run_fwd_phi_curr']
    run_phi_n = mocap_d['run_fwd_phi_next']
    run_amp_disc = AMPDiscriminator(AMP_FEAT_DIM).to(dev)
    run_amp_disc.fit_normalizer(run_phi_c)
    run_amp_opt = torch.optim.AdamW(run_amp_disc.parameters(), lr=1.5e-5, weight_decay=1e-4)
    run_fake_ring = AMPReplayRing(120_000, AMP_FEAT_DIM, dev)
    print(f'[Axis Teacher RunFwd Mocap] run_fwd_bc={len(mocap_d["run_fwd_obs"])}, run_amp_frames={len(run_phi_c)}', flush=True)

    roll_mc_d = None
    roll_amp_disc = None
    roll_amp_opt = None
    roll_fake_ring = None
    if roll_enabled:
        from human_fly.warp_observations import physical_batch
        q_def_np2, pos_span_np2, neg_span_np2, half_rng_np2 = build_default_pose_and_spans(struct)
        z_rc = np.load(a.roll_clips_npz, allow_pickle=True)
        r_rgs = json.loads(str(z_rc['ranges'].item() if hasattr(z_rc['ranges'], 'item') else z_rc['ranges']))
        rc_sel, rc_pairs, rc_local_t = [], [], []
        rc_map = {}
        for it_r in r_rgs:
            if 'dive_roll' not in str(it_r.get('clip', '')):
                continue
            s_r, e_r = int(it_r['start']), int(it_r['end'])
            e_r = min(e_r, s_r + max(10, int(0.75 * (e_r - s_r))))
            for fi in range(s_r, e_r):
                rc_map[fi] = len(rc_sel)
                rc_sel.append(fi)
                rc_local_t.append(fi - s_r)
            for fi in range(s_r, e_r - 2):
                rc_pairs.append((rc_map[fi], rc_map[fi + 1], rc_map[fi + 2]))
        nf_r0 = len(rc_sel)
        rc_local_t_all = np.asarray(rc_local_t + rc_local_t, dtype=np.int64)
        q_r0 = z_rc['qpos'][np.asarray(rc_sel, dtype=np.int64)]
        v_r0 = z_rc['qvel'][np.asarray(rc_sel, dtype=np.int64)]
        q_rm, v_rm = mirror_qpos_qvel(q_r0, v_r0, q_maps)
        q_rin = np.concatenate((q_r0, q_rm), axis=0)
        v_rin = np.concatenate((v_r0, v_rm), axis=0)
        rc_pairs_all = list(rc_pairs) + [(p[0] + nf_r0, p[1] + nf_r0, p[2] + nf_r0) for p in rc_pairs]
        nf_r = len(q_rin)
        d_rc = mujoco.MjData(model)
        fl_z_rc = float(model.geom_pos[model.geom('floor').id, 2])
        q_rc = np.zeros((nf_r, model.nq), dtype=np.float32)
        qv_rc = np.zeros((nf_r, model.nv), dtype=np.float32)
        ac_rc = np.full((nf_r, model.nu), 0.05, dtype=np.float32)
        xp_rc = np.zeros((nf_r, model.nbody, 3), dtype=np.float32)
        xm_rc = np.zeros((nf_r, model.nbody, 3, 3), dtype=np.float32)
        al_rc = np.zeros((nf_r, model.nu), dtype=np.float32)
        av_rc = np.zeros((nf_r, model.nu), dtype=np.float32)
        for oi in range(nf_r):
            _set_mj_human_state(model, d_rc, q_rin[oi], v_rin[oi], act_v=0.05, floor_z=fl_z_rc, forward_only=True)
            q_rc[oi], qv_rc[oi] = d_rc.qpos, d_rc.qvel
            xp_rc[oi], xm_rc[oi] = d_rc.xpos, d_rc.xmat.reshape(model.nbody, 3, 3)
            al_rc[oi], av_rc[oi] = d_rc.actuator_length, d_rc.actuator_velocity
        rv_t = dict(
            qpos=torch.from_numpy(q_rc).to(dev), qvel=torch.from_numpy(qv_rc).to(dev),
            act=torch.from_numpy(ac_rc).to(dev), xpos=torch.from_numpy(xp_rc).to(dev),
            xmat=torch.from_numpy(xm_rc).to(dev), actuator_length=torch.from_numpy(al_rc).to(dev),
            actuator_velocity=torch.from_numpy(av_rc).to(dev),
        )
        r_phys = physical_batch(rv_t, key_ids, body_id['pelvis'])
        r_raw = torch.cat((r_phys, torch.zeros((nf_r, 25), device=dev, dtype=torch.float32)), dim=1)
        r_fc4 = torch.stack((
            rv_t['xpos'][:, body_id['toes_r'], 2] - fl_z_rc, rv_t['xpos'][:, body_id['calcn_r'], 2] - fl_z_rc,
            rv_t['xpos'][:, body_id['toes_l'], 2] - fl_z_rc, rv_t['xpos'][:, body_id['calcn_l'], 2] - fl_z_rc,
        ), dim=-1)
        rc_lt_t = torch.as_tensor(rc_local_t_all, device=dev, dtype=torch.int64)
        r_cmd4_dive = torch.tensor([1.80, 0.0, 0.0, -0.23], device=dev, dtype=torch.float32).unsqueeze(0).expand(nf_r, -1)
        r_cmd4_rec = torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32).unsqueeze(0).expand(nf_r, -1)
        r_cmd4 = torch.where((rc_lt_t < 55).unsqueeze(-1), r_cmd4_dive, r_cmd4_rec)
        iq_t2 = torch.from_numpy(struct.indep_qpos_idx).to(dev)
        id_t2 = torch.from_numpy(struct.indep_dof_idx).to(dev)
        qd_t2 = torch.from_numpy(q_def_np2).to(dev)
        ps_t2 = torch.from_numpy(pos_span_np2).to(dev)
        ns_t2 = torch.from_numpy(neg_span_np2).to(dev)
        hr_t2 = torch.from_numpy(half_rng_np2).to(dev)
        jl_t2 = torch.from_numpy(struct.jnt_lo).to(dev)
        jh_t2 = torch.from_numpy(struct.jnt_hi).to(dev)
        rq_ind = rv_t['qpos'][:, iq_t2].float()
        ra_cur = qdes_to_actions(rq_ind, qd_t2, ps_t2, ns_t2)
        robs164, _, _ = compute_axis_obs(r_raw, rv_t['qpos'], rv_t['qvel'], iq_t2, id_t2, qd_t2, hr_t2, r_fc4, ra_cur, r_cmd4)
        rphi = robs164[:, :AMP_FEAT_DIM]
        ric = torch.as_tensor([p[0] for p in rc_pairs_all], device=dev, dtype=torch.long)
        rin = torch.as_tensor([p[1] for p in rc_pairs_all], device=dev, dtype=torch.long)
        rila = torch.as_tensor([p[2] for p in rc_pairs_all], device=dev, dtype=torch.long)
        rq_des_la = (rq_ind[ric] + 1.4 * (rq_ind[rila] - rq_ind[ric])).clamp(jl_t2, jh_t2)
        ra_targ = qdes_to_actions(rq_des_la, qd_t2, ps_t2, ns_t2)
        entry_mask = rc_lt_t[ric] < 12
        entry_act = ra_targ[entry_mask] if bool(entry_mask.any()) else ra_targ
        roll_mc_d = dict(obs=robs164[ric], act=ra_targ, entry_act=entry_act, phi_curr=rphi[ric], phi_next=rphi[rin])
        roll_amp_disc = AMPDiscriminator(AMP_FEAT_DIM).to(dev)
        roll_amp_disc.fit_normalizer(roll_mc_d['phi_curr'])
        roll_amp_opt = torch.optim.AdamW(roll_amp_disc.parameters(), lr=1.5e-5, weight_decay=1e-4)
        roll_fake_ring = AMPReplayRing(80_000, AMP_FEAT_DIM, dev)
        print(f'[Axis Teacher Roll Mocap] transitions={len(roll_mc_d["obs"])} (mirrored)', flush=True)

    human_bids_gt = [
        i for i in range(1, model.nbody)
        if not str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith('arena_')
    ]
    nq_h_gt = min(86, int(model.nq))
    nv_h_gt = min(85, int(model.nv))
    getup_mc_d = None
    getup_amp_disc = None
    getup_amp_opt = None
    getup_fake_ring = None
    gt_ref_pz_t = None
    gt_ref_q_t = None
    gt_clip_q_all = None
    gt_clip_pz_all = None
    gt_clip_up_all = None
    gt_clip_hz_all = None
    gt_clip_end_t = None
    gt_raw_to_seq_idx = {}
    if a.getup_clips_npz is not None and a.getup_clips_npz.exists() and (a.getup_specialist or a.roll_specialist or (a.fuse_getup_ckpt is not None and a.fuse_getup_ckpt.exists())):
        from human_fly.warp_observations import physical_batch
        q_def_g, ps_g, ns_g, hr_g = build_default_pose_and_spans(struct)
        z_gt = np.load(a.getup_clips_npz, allow_pickle=True)
        gt_rgs = json.loads(str(z_gt['ranges'].item() if hasattr(z_gt['ranges'], 'item') else z_gt['ranges']))
        gt_sel, gt_pairs, gt_end_l = [], [], []
        gt_map = {}
        for it_g in gt_rgs:
            s_g, e_g = int(it_g['start']), int(it_g['end'])
            s_g_use = (s_g + 5) if (e_g - s_g) > 15 else s_g
            end_seq0 = len(gt_sel) + max(0, e_g - s_g_use - 1)
            for fi in range(s_g_use, e_g):
                gt_map[fi] = len(gt_sel)
                gt_sel.append(fi)
                gt_end_l.append(end_seq0)
            for fi in range(s_g_use, e_g - 2):
                gt_pairs.append((gt_map[fi], gt_map[fi + 1], gt_map[fi + 2]))
        nf_g0 = len(gt_sel)
        gt_end_all = list(gt_end_l) + [e_idx + nf_g0 for e_idx in gt_end_l]
        gt_raw_to_seq_idx = dict(gt_map)
        q_g0 = z_gt['qpos'][np.asarray(gt_sel, dtype=np.int64)]
        v_g0 = z_gt['qvel'][np.asarray(gt_sel, dtype=np.int64)]
        q_gm, v_gm = mirror_qpos_qvel(q_g0, v_g0, q_maps)
        q_gin = np.concatenate((q_g0, q_gm), axis=0)
        v_gin = np.concatenate((v_g0, v_gm), axis=0)
        gt_pairs_all = list(gt_pairs) + [(p[0] + nf_g0, p[1] + nf_g0, p[2] + nf_g0) for p in gt_pairs]
        nf_g = len(q_gin)
        d_gc = mujoco.MjData(model)
        fl_z_gc = float(model.geom_pos[model.geom('floor').id, 2])
        q_gc = np.zeros((nf_g, model.nq), dtype=np.float32)
        qv_gc = np.zeros((nf_g, model.nv), dtype=np.float32)
        ac_gc = np.full((nf_g, model.nu), 0.05, dtype=np.float32)
        xp_gc = np.zeros((nf_g, model.nbody, 3), dtype=np.float32)
        xm_gc = np.zeros((nf_g, model.nbody, 3, 3), dtype=np.float32)
        al_gc = np.zeros((nf_g, model.nu), dtype=np.float32)
        av_gc = np.zeros((nf_g, model.nu), dtype=np.float32)
        for oi in range(nf_g):
            q_go = q_gin[oi]
            _set_mj_human_state(model, d_gc, q_go, v_gin[oi], act_v=0.05, floor_z=fl_z_gc, forward_only=True)
            min_bz_g = min(float(d_gc.xpos[bid, 2]) for bid in human_bids_gt)
            if min_bz_g < fl_z_gc + 0.025:
                q_go = q_go.copy()
                q_go[2] += (fl_z_gc + 0.025) - min_bz_g
                _set_mj_human_state(model, d_gc, q_go, v_gin[oi], act_v=0.05, floor_z=fl_z_gc, forward_only=True)
            q_gc[oi], qv_gc[oi] = d_gc.qpos, d_gc.qvel
            xp_gc[oi], xm_gc[oi] = d_gc.xpos, d_gc.xmat.reshape(model.nbody, 3, 3)
            al_gc[oi], av_gc[oi] = d_gc.actuator_length, d_gc.actuator_velocity
        gv_t = dict(
            qpos=torch.from_numpy(q_gc).to(dev), qvel=torch.from_numpy(qv_gc).to(dev),
            act=torch.from_numpy(ac_gc).to(dev), xpos=torch.from_numpy(xp_gc).to(dev),
            xmat=torch.from_numpy(xm_gc).to(dev), actuator_length=torch.from_numpy(al_gc).to(dev),
            actuator_velocity=torch.from_numpy(av_gc).to(dev),
        )
        g_phys = physical_batch(gv_t, key_ids, body_id['pelvis'])
        g_raw = torch.cat((g_phys, torch.zeros((nf_g, 25), device=dev, dtype=torch.float32)), dim=1)
        g_fc4 = torch.stack((
            gv_t['xpos'][:, body_id['toes_r'], 2] - fl_z_gc, gv_t['xpos'][:, body_id['calcn_r'], 2] - fl_z_gc,
            gv_t['xpos'][:, body_id['toes_l'], 2] - fl_z_gc, gv_t['xpos'][:, body_id['calcn_l'], 2] - fl_z_gc,
        ), dim=-1)
        g_cmd4 = torch.tensor([0.30 if (a.getup_gravity_curriculum or a.getup_height_ladder) else 0.85, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32).unsqueeze(0).expand(nf_g, -1)
        iq_tg = torch.from_numpy(struct.indep_qpos_idx).to(dev)
        id_tg = torch.from_numpy(struct.indep_dof_idx).to(dev)
        qd_tg = torch.from_numpy(q_def_g).to(dev)
        ps_tg = torch.from_numpy(ps_g).to(dev)
        ns_tg = torch.from_numpy(ns_g).to(dev)
        hr_tg = torch.from_numpy(hr_g).to(dev)
        jl_tg = torch.from_numpy(struct.jnt_lo).to(dev)
        jh_tg = torch.from_numpy(struct.jnt_hi).to(dev)
        gq_ind = gv_t['qpos'][:, iq_tg].float()
        ga_cur = qdes_to_actions(gq_ind, qd_tg, ps_tg, ns_tg)
        gobs164, _, _ = compute_axis_obs(g_raw, gv_t['qpos'], gv_t['qvel'], iq_tg, id_tg, qd_tg, hr_tg, g_fc4, ga_cur, g_cmd4)
        gphi = gobs164[:, :AMP_FEAT_DIM]
        gic = torch.as_tensor([p[0] for p in gt_pairs_all], device=dev, dtype=torch.long)
        gin = torch.as_tensor([p[1] for p in gt_pairs_all], device=dev, dtype=torch.long)
        gila = torch.as_tensor([p[2] for p in gt_pairs_all], device=dev, dtype=torch.long)
        gq_des_la = (gq_ind[gic] + 1.4 * (gq_ind[gila] - gq_ind[gic])).clamp(jl_tg, jh_tg)
        ga_targ = qdes_to_actions(gq_des_la, qd_tg, ps_tg, ns_tg)
        getup_mc_d = dict(obs=gobs164[gic], act=ga_targ, phi_curr=gphi[gic], phi_next=gphi[gin])
        ref_ids = torch.linspace(0, nf_g - 1, min(256, nf_g), device=dev, dtype=torch.long)
        gt_ref_pz_t = (gv_t['xpos'][ref_ids, body_id['pelvis'], 2] - fl_z_gc).clone()
        gt_ref_q_t = gq_ind[ref_ids].clone()
        gt_clip_q_all = gq_ind.clone()
        gt_clip_pz_all = (gv_t['xpos'][:, body_id['pelvis'], 2] - fl_z_gc).clone()
        gt_clip_up_all = gv_t['xmat'][:, body_id['pelvis'], 2, 1].clone()
        gt_clip_hz_all = (gv_t['xpos'][:, head_id, 2] - fl_z_gc).clone()
        gt_clip_end_t = torch.as_tensor(gt_end_all, device=dev, dtype=torch.int64)
        gt_nf_half = nf_g0
        if a.getup_specialist and (not is_getup_resume):
            obs_norm.train()
            obs_norm.update(getup_mc_d['obs'])
            obs_norm.var.clamp_min_(2e-2)
            if a.mirror_equivariant:
                symmetrize_obs_norm_(obs_norm, op_t, osgn_t)
            obs_norm.eval()
            if old_gt_mean is not None and old_gt_std is not None:
                with torch.no_grad():
                    new_m = obs_norm.mean.float()
                    new_s = obs_norm.var.float().clamp_min(1e-6).sqrt()
                    sc_t = new_s / old_gt_std
                    sh_t = (new_m - old_gt_mean) / old_gt_std
                    w0 = actor.trunk[0].weight
                    b0 = actor.trunk[0].bias
                    b0.copy_(b0 + w0 @ sh_t)
                    w0.copy_(w0 * sc_t.unsqueeze(0))
            if use_asym_low_gate:
                asym_low_gate_cfg = _obs_norm_asym_gate(obs_norm)
                actor.set_mirror_maps(op_t, osgn_t, ap_t, asgn_t, asym_low_gate=asym_low_gate_cfg)
                print('[Axis Teacher Mirror] Enabled height-gated mirror equivariance (asym below pz=0.58/up=0.62)', flush=True)
            print(f'[Getup Norm] Refit obs_norm + exact trunk affine rescale (pz std={float(obs_norm.var[0].sqrt()):.3f})', flush=True)
        getup_amp_disc = AMPDiscriminator(AMP_FEAT_DIM).to(dev)
        getup_amp_disc.fit_normalizer(getup_mc_d['phi_curr'])
        getup_amp_opt = torch.optim.AdamW(getup_amp_disc.parameters(), lr=1.5e-5, weight_decay=1e-4)
        getup_fake_ring = AMPReplayRing(80_000, AMP_FEAT_DIM, dev)
        print(f'[Axis Teacher Getup Mocap] clips={len(gt_rgs)} transitions={len(getup_mc_d["obs"])} (mirrored)', flush=True)

    # Warm-start BC over multi-axis mocap clips (skipped when warm-starting from closed-loop bridge)
    if a.resume is None and a.init_bridge is None and not (a.getup_specialist and a.skip_spec_bc):
        with torch.no_grad():
            nobs_mc = obs_norm(mocap_d['obs'])
            nobs_wk = obs_norm(mocap_d['walk_obs'])
        bc_opt = torch.optim.AdamW(actor.parameters(), lr=1e-3, weight_decay=1e-4)
        bc_sched = torch.optim.lr_scheduler.CosineAnnealingLR(bc_opt, T_max=50, eta_min=1e-4)
        n_mc, n_wk = len(nobs_mc), len(nobs_wk)
        for ep in range(1, 51):
            actor.train()
            for _ in range(80):
                i_mc = torch.randint(0, n_mc, (384,), device=dev)
                i_wk = torch.randint(0, n_wk, (128,), device=dev)
                xb = torch.cat((nobs_mc[i_mc], nobs_wk[i_wk]), dim=0)
                yb = torch.cat((mocap_d['act'][i_mc], mocap_d['walk_act'][i_wk]), dim=0)
                pred = actor.mean_only(xb)
                loss = 0.5 * F.mse_loss(pred, yb) + 0.5 * F.smooth_l1_loss(pred, yb, beta=0.1)
                bc_opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0); bc_opt.step()
            bc_sched.step()
            if ep in (1, 25, 50):
                actor.eval()
                with torch.no_grad():
                    wm = float(F.mse_loss(actor.mean_only(nobs_mc), mocap_d['act']))
                print(f'[Axis Teacher BC ep {ep:2d}/50] mse={wm:.5f}', flush=True)
        actor.log_std_h.data.fill_(math.log(0.18))
        actor.log_std_a.data.fill_(math.log(0.12))
    elif a.resume is not None and a.jog_specialist and not a.skip_spec_bc:
        _jidx_re = {nm: i for i, nm in enumerate(struct.indep_names)}
        i_er_re, i_el_re = _jidx_re['elbow_flexion_r'], _jidx_re['elbow_flexion_l']
        qd_re_np, ps_re_np, ns_re_np, hr_re_np = build_default_pose_and_spans(struct)
        e_t_r = float(qdes_to_actions(torch.tensor(1.55), torch.tensor(qd_re_np[i_er_re]), torch.tensor(ps_re_np[i_er_re]), torch.tensor(ns_re_np[i_er_re])))
        e_t_l = float(qdes_to_actions(torch.tensor(1.55), torch.tensor(qd_re_np[i_el_re]), torch.tensor(ps_re_np[i_el_re]), torch.tensor(ns_re_np[i_el_re])))
        n_elb_r = float((1.55 - qd_re_np[i_er_re]) / hr_re_np[i_er_re])
        n_elb_l = float((1.55 - qd_re_np[i_el_re]) / hr_re_np[i_el_re])
        interp_levels = torch.tensor([0.0, 0.25, 0.50, 0.75, 1.0], device=dev, dtype=torch.float32)
        with torch.no_grad():
            nobs_rf = obs_norm(mocap_d['run_fwd_obs'])
        re_opt = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-4)
        re_bs_rf = min(256, len(nobs_rf))
        actor.train()
        for stp in range(1, 201):
            ir = torch.randint(0, len(nobs_rf), (re_bs_rf,), device=dev)
            iw = torch.randint(0, len(mocap_d['walk_obs']), (min(256, len(mocap_d['walk_obs'])),), device=dev)
            w2r_b = mocap_d['walk_obs'][iw].clone()
            lv = interp_levels[torch.randint(0, len(interp_levels), (len(iw),), device=dev)]
            vf_u = 1.70 + (2.30 - 1.70) * torch.rand((len(iw),), device=dev)
            w2r_b[:, 148] = vf_u
            w2r_b[:, 149:151] = 0.0
            w2r_b[:, 163] = 0.0
            w2r_b[:, 5] = w2r_b[:, 5] + lv * (vf_u - w2r_b[:, 5])
            w2r_b[:, 11 + i_er_re] = w2r_b[:, 11 + i_er_re] + lv * (n_elb_r - w2r_b[:, 11 + i_er_re])
            w2r_b[:, 11 + i_el_re] = w2r_b[:, 11 + i_el_re] + lv * (n_elb_l - w2r_b[:, 11 + i_el_re])
            w2r_b[:, 111 + i_er_re] = w2r_b[:, 111 + i_er_re] + lv * (e_t_r - w2r_b[:, 111 + i_er_re])
            w2r_b[:, 111 + i_el_re] = w2r_b[:, 111 + i_el_re] + lv * (e_t_l - w2r_b[:, 111 + i_el_re])
            with torch.no_grad():
                nobs_w2r = obs_norm(w2r_b)
                w2r_tgt = actor.mean_only(nobs_w2r).detach().clone()
                w2r_tgt[:, i_er_re] = e_t_r
                w2r_tgt[:, i_el_re] = e_t_l
            lr_f = F.smooth_l1_loss(actor.mean_only(nobs_rf[ir]), mocap_d['run_fwd_act'][ir], beta=0.1)
            lw2r = F.smooth_l1_loss(actor.mean_only(nobs_w2r), w2r_tgt, beta=0.1)
            loss_js = 1.0 * lr_f + 0.4 * lw2r
            re_opt.zero_grad(set_to_none=True)
            loss_js.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            re_opt.step()
            if stp in (1, 100, 200):
                print(f'[Jog Spec BC step {stp:3d}/200] l_run={float(lr_f.detach()):.4f} l_w2r={float(lw2r.detach()):.4f}', flush=True)
        actor.log_std_h.data.fill_(math.log(0.22))
        actor.log_std_a.data.fill_(math.log(0.16))
    elif a.roll_specialist and not a.skip_spec_bc and roll_mc_d is not None:
        ref_actor_rs = copy.deepcopy(actor).eval()
        for prm in ref_actor_rs.parameters():
            prm.requires_grad_(False)
        with torch.no_grad():
            o_upr_all = torch.cat((mocap_d['obs'], mocap_d['walk_obs'], mocap_d['run_fwd_obs']), dim=0)
            o_upr_filt = o_upr_all[o_upr_all[:, 163] >= -0.18]
            w_app = mocap_d['walk_obs'].clone()
            w_app[:, 148] = 1.35
            w_app[:, 149:151] = 0.0
            w_app[:, 163] = 0.0
            upr_obs_pool = torch.cat((o_upr_filt, w_app), dim=0)
            if getup_mc_d is not None:
                gt_anc_obs = getup_mc_d['obs'][:max(1, len(getup_mc_d['obs']) // 2)] if use_asym_low_gate else getup_mc_d['obs']
                upr_obs_pool = torch.cat((upr_obs_pool, gt_anc_obs), dim=0)
            nobs_upr_rs = obs_norm(upr_obs_pool)
            y_upr_rs = ref_actor_rs.mean_only(nobs_upr_rs).detach().clamp(-1.0, 1.0)
            w2roll_obs = torch.cat((mocap_d['walk_obs'], mocap_d['run_fwd_obs']), dim=0).clone()
            w2roll_obs[:, 148] = 1.35
            w2roll_obs[:, 149:151] = 0.0
            w2roll_obs[:, 163] = -0.23
            nobs_w2r_rs = obs_norm(w2roll_obs)
            nobs_rl_bc = obs_norm(roll_mc_d['obs'])
            ent_act_rs = roll_mc_d['entry_act']
        rl_opt = torch.optim.AdamW(actor.parameters(), lr=2e-4, weight_decay=1e-4)
        bs_u_rs = min(256, len(nobs_upr_rs))
        bs_w_rs = min(128, len(nobs_w2r_rs))
        bs_e_rs = len(ent_act_rs)
        bs_rl_bc = min(128, len(nobs_rl_bc))
        actor.train()
        for stp in range(1, 181):
            iu_bc = torch.randint(0, len(nobs_upr_rs), (bs_u_rs,), device=dev)
            iw_bc = torch.randint(0, len(nobs_w2r_rs), (bs_w_rs,), device=dev)
            ie_bc = torch.randint(0, bs_e_rs, (bs_w_rs,), device=dev)
            ir_bc = torch.randint(0, len(nobs_rl_bc), (bs_rl_bc,), device=dev)
            xb_bc = torch.cat((nobs_upr_rs[iu_bc], nobs_w2r_rs[iw_bc], nobs_rl_bc[ir_bc]), dim=0)
            yb_bc = torch.cat((y_upr_rs[iu_bc], ent_act_rs[ie_bc], roll_mc_d['act'][ir_bc]), dim=0)
            pr_bc = actor.mean_only(xb_bc)
            l_anc = 1.5 * F.smooth_l1_loss(pr_bc[:bs_u_rs], yb_bc[:bs_u_rs], beta=0.1)
            l_rl = 0.5 * F.mse_loss(pr_bc[bs_u_rs:], yb_bc[bs_u_rs:]) + 0.5 * F.smooth_l1_loss(pr_bc[bs_u_rs:], yb_bc[bs_u_rs:], beta=0.1)
            l_rs = l_anc + l_rl
            rl_opt.zero_grad(set_to_none=True)
            l_rs.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            rl_opt.step()
            if stp in (1, 90, 180):
                print(f'[Roll Spec BC step {stp:3d}/180] loss={float(l_rs.detach()):.4f} (anc={float(l_anc.detach()):.4f})', flush=True)
        actor.log_std_h.data.fill_(math.log(0.18))
        actor.log_std_a.data.fill_(math.log(0.14))
    elif a.roll_specialist and a.skip_spec_bc:
        actor.log_std_h.data.clamp_min_(math.log(0.18))
        actor.log_std_a.data.clamp_min_(math.log(0.14))
    elif a.getup_specialist and not a.skip_spec_bc and getup_mc_d is not None:
        gt_norm_src = None
        if a.resume is not None:
            ck_res_gt = torch.load(a.resume, map_location='cpu', weights_only=False)
            ref_actor_gt = LatticeActor(OBS_DIM_AXIS, ACT_DIM).to(dev).eval()
            ref_actor_gt.load_state_dict(ck_res_gt['actor_state_dict'])
            if ck_res_gt.get('mirror_equivariant', False):
                ref_actor_gt.set_mirror_maps(op_t, osgn_t, ap_t, asgn_t, asym_low_gate=ck_res_gt.get('asym_low_gate'))
            gt_norm_src = RunningObsNorm(OBS_DIM_AXIS).to(dev).eval()
            gt_norm_src.load_state_dict(ck_res_gt['obs_norm_state_dict'])
        else:
            ref_actor_gt = copy.deepcopy(actor).eval()
        for prm in ref_actor_gt.parameters():
            prm.requires_grad_(False)
        with torch.no_grad():
            o_upr_all_gt = torch.cat((mocap_d['obs'], mocap_d['walk_obs'], mocap_d['run_fwd_obs']), dim=0)
            nobs_upr_gt = obs_norm(o_upr_all_gt)
            y_upr_gt = ref_actor_gt.mean_only(gt_norm_src(o_upr_all_gt) if gt_norm_src is not None else nobs_upr_gt).detach().clamp(-1.0, 1.0)
            if (not a.mirror_equivariant) or use_asym_low_gate:
                n_gt_half = max(1, len(getup_mc_d['obs']) // 2)
                gt_obs_pool = getup_mc_d['obs'][:n_gt_half]
                gt_act_pool = getup_mc_d['act'][:n_gt_half]
            else:
                gt_obs_pool = getup_mc_d['obs']
                gt_act_pool = getup_mc_d['act']
            is_gt_clean_bc = bool(a.getup_gravity_curriculum or a.getup_height_ladder)
            gt_low_m = gt_obs_pool[:, 0] < (0.78 if is_gt_clean_bc else 0.60)
            gt_obs_src = gt_obs_pool[gt_low_m] if bool(gt_low_m.any()) else gt_obs_pool
            gt_act_src = gt_act_pool[gt_low_m] if bool(gt_low_m.any()) else gt_act_pool
            nobs_gt_bc = obs_norm(gt_obs_src)
        gt_bc_opt = torch.optim.AdamW(actor.parameters(), lr=(3e-4 if is_gt_clean_bc else 2e-4), weight_decay=1e-4)
        bs_gt = min(256, len(nobs_gt_bc))
        bs_upr_g = min(256, len(nobs_upr_gt))
        actor.train()
        n_gt_bc_st = 300 if is_gt_clean_bc else 250
        for stp in range(1, n_gt_bc_st + 1):
            iu_bc = torch.randint(0, len(nobs_upr_gt), (bs_upr_g,), device=dev)
            ig_bc = torch.randint(0, len(nobs_gt_bc), (bs_gt,), device=dev)
            l_upr = 0.5 * F.mse_loss(actor.mean_only(nobs_upr_gt[iu_bc]), y_upr_gt[iu_bc]) + 0.5 * F.smooth_l1_loss(actor.mean_only(nobs_upr_gt[iu_bc]), y_upr_gt[iu_bc], beta=0.1)
            l_fl = 0.5 * F.mse_loss(actor.mean_only(nobs_gt_bc[ig_bc]), gt_act_src[ig_bc]) + 0.5 * F.smooth_l1_loss(actor.mean_only(nobs_gt_bc[ig_bc]), gt_act_src[ig_bc], beta=0.1)
            l_gt = (2.0 * l_upr + 1.5 * l_fl) if is_gt_clean_bc else (4.0 * l_upr + 1.0 * l_fl)
            gt_bc_opt.zero_grad(set_to_none=True)
            l_gt.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            gt_bc_opt.step()
            if stp in (1, n_gt_bc_st // 2, n_gt_bc_st):
                print(f'[Getup Spec BC step {stp:3d}/{n_gt_bc_st}] l_upr={float(l_upr.detach()):.4f} l_fl={float(l_fl.detach()):.4f}', flush=True)
        actor.log_std_h.data.fill_(math.log(0.22 if is_gt_clean_bc else 0.20))
        actor.log_std_a.data.fill_(math.log(0.22))
    elif a.getup_specialist and a.skip_spec_bc and a.getup_height_ladder:
        actor.log_std_h.data.clamp_(math.log(0.18), math.log(0.25))
        actor.log_std_a.data.clamp_(math.log(0.18), math.log(0.25))
    elif a.getup_specialist and a.skip_spec_bc and a.getup_discovery and a.resume is not None:
        _disc_zero_init = bool(a.disc_init_slots and max(float(x) for x in a.disc_init_slots.split(',') if x.strip()) <= 0.1)
        if _disc_zero_init:
            actor.log_std_h.data.clamp_(math.log(0.04), math.log(0.14))
            actor.log_std_a.data.clamp_(math.log(0.04), math.log(0.14))
        else:
            actor.log_std_h.data.clamp_(math.log(0.14), math.log(0.24))
            actor.log_std_a.data.clamp_(math.log(0.14), math.log(0.24))
    elif a.resume is not None and a.hybrid_mocap_reanchor:
        ref_actor = copy.deepcopy(actor).eval()
        for prm in ref_actor.parameters():
            prm.requires_grad_(False)
        o_all = mocap_d['obs']
        other_mask = (
            (o_all[:, 163] < -0.06)
            | (o_all[:, 149].abs() > 0.25)
            | (o_all[:, 150].abs() > 0.25)
            | (o_all[:, 148] < 0.35)
        )
        other_idx = torch.nonzero(other_mask, as_tuple=False).flatten()
        _jidx_re = {nm: i for i, nm in enumerate(struct.indep_names)}
        i_er_re, i_el_re = _jidx_re['elbow_flexion_r'], _jidx_re['elbow_flexion_l']
        qd_re_np, ps_re_np, ns_re_np, hr_re_np = build_default_pose_and_spans(struct)
        e_t_r = float(qdes_to_actions(torch.tensor(1.55), torch.tensor(qd_re_np[i_er_re]), torch.tensor(ps_re_np[i_er_re]), torch.tensor(ns_re_np[i_er_re])))
        e_t_l = float(qdes_to_actions(torch.tensor(1.55), torch.tensor(qd_re_np[i_el_re]), torch.tensor(ps_re_np[i_el_re]), torch.tensor(ns_re_np[i_el_re])))
        n_elb_r = float((1.55 - qd_re_np[i_er_re]) / hr_re_np[i_er_re])
        n_elb_l = float((1.55 - qd_re_np[i_el_re]) / hr_re_np[i_el_re])
        interp_levels = torch.tensor([0.0, 0.25, 0.50, 0.75, 1.0], device=dev, dtype=torch.float32)
        with torch.no_grad():
            nobs_wk = obs_norm(mocap_d['walk_obs'])
            nobs_rf = obs_norm(mocap_d['run_fwd_obs'])
            nobs_oth = obs_norm(o_all[other_idx]) if len(other_idx) >= 16 else obs_norm(o_all[:64])
            ref_oth = ref_actor.mean_only(nobs_oth)
        re_opt = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-4)
        re_bs_oth = min(256, len(nobs_oth))
        re_bs_rf = min(256, len(nobs_rf))
        actor.train()
        for stp in range(1, 251):
            iw = torch.randint(0, len(nobs_wk), (min(256, len(nobs_wk)),), device=dev)
            ir = torch.randint(0, len(nobs_rf), (re_bs_rf,), device=dev)
            io = torch.randint(0, len(nobs_oth), (re_bs_oth,), device=dev)
            w2r_b = mocap_d['walk_obs'][iw].clone()
            lv = interp_levels[torch.randint(0, len(interp_levels), (len(iw),), device=dev)]
            vf_u = 1.65 + (2.20 - 1.65) * torch.rand((len(iw),), device=dev)
            w2r_b[:, 148] = vf_u
            w2r_b[:, 149:151] = 0.0
            w2r_b[:, 163] = 0.0
            w2r_b[:, 5] = w2r_b[:, 5] + lv * (vf_u - w2r_b[:, 5])
            w2r_b[:, 11 + i_er_re] = w2r_b[:, 11 + i_er_re] + lv * (n_elb_r - w2r_b[:, 11 + i_er_re])
            w2r_b[:, 11 + i_el_re] = w2r_b[:, 11 + i_el_re] + lv * (n_elb_l - w2r_b[:, 11 + i_el_re])
            w2r_b[:, 111 + i_er_re] = w2r_b[:, 111 + i_er_re] + lv * (e_t_r - w2r_b[:, 111 + i_er_re])
            w2r_b[:, 111 + i_el_re] = w2r_b[:, 111 + i_el_re] + lv * (e_t_l - w2r_b[:, 111 + i_el_re])
            with torch.no_grad():
                nobs_w2r = obs_norm(w2r_b)
                w2r_tgt = ref_actor.mean_only(nobs_w2r).detach().clone()
                w2r_tgt[:, i_er_re] = e_t_r
                w2r_tgt[:, i_el_re] = e_t_l
            lw = F.smooth_l1_loss(actor.mean_only(nobs_wk[iw]), mocap_d['walk_act'][iw], beta=0.1)
            lr_f = F.smooth_l1_loss(actor.mean_only(nobs_rf[ir]), mocap_d['run_fwd_act'][ir], beta=0.1)
            lw2r = F.smooth_l1_loss(actor.mean_only(nobs_w2r), w2r_tgt, beta=0.1)
            lo = F.smooth_l1_loss(actor.mean_only(nobs_oth[io]), ref_oth[io], beta=0.1)
            loss_re = 1.0 * lw + 1.0 * lr_f + 0.8 * lw2r + 1.2 * lo
            re_opt.zero_grad(set_to_none=True)
            loss_re.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            re_opt.step()
            if stp in (1, 125, 250):
                print(
                    f'[Hybrid Re-Anchor step {stp:3d}/250] l_walk={float(lw.detach()):.4f} l_run={float(lr_f.detach()):.4f} l_w2r={float(lw2r.detach()):.4f} l_other={float(lo.detach()):.4f}',
                    flush=True,
                )
        actor.log_std_h.data.fill_(math.log(0.20))
        actor.log_std_a.data.fill_(math.log(0.14))

    # Build GPU backend from mirror-balanced walk/omni templates
    ncon_tpl = 256 if a.arena_model else 128
    njmax_tpl = 768 if a.arena_model else 512
    wm, _ = put_pinned_model(model, mjw, wp)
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

    n_run_tpl = 0
    n_stand_tpl = 0
    if a.jog_clips_npz is not None and a.jog_clips_npz.exists():
        zj = np.load(a.jog_clips_npz, allow_pickle=True)
        n_jf = len(zj['qpos'])
        if n_jf > 0:
            jog_fids = np.linspace(0, n_jf - 1, min(24, n_jf), dtype=int)
            for fi in jog_fids:
                qj0, vj0 = zj['qpos'][int(fi)], zj['qvel'][int(fi)]
                qjm, vjm = mirror_qpos_qvel(qj0, vj0, q_maps)
                for qj_cur, vj_cur in ((qj0, vj0), (qjm, vjm)):
                    d = mujoco.MjData(model)
                    _set_mj_human_state(model, d, qj_cur, vj_cur, act_v=0.05, floor_z=floor_z_init)
                    one = mjw.put_data(model, d, nworld=1, nconmax=ncon_tpl, njmax=njmax_tpl)
                    wp.synchronize()
                    arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
                    template_arrays = {nm: template_arrays[nm] + [arrays[nm]] for nm in arrays}
                    n_run_tpl += 1
        templates = {nm: torch.cat(v) for nm, v in template_arrays.items()}
    if a.omni_clips_npz is not None and a.omni_clips_npz.exists():
        zc = np.load(a.omni_clips_npz, allow_pickle=True)
        rgs = json.loads(str(zc['ranges'].item() if hasattr(zc['ranges'], 'item') else zc['ranges']))
        if n_run_tpl == 0:
            run_items = [it for it in rgs if it['clip'] == 'run_fwd']
            if run_items:
                rs_i, re_i = int(run_items[0]['start']), int(run_items[0]['end'])
                run_fids = np.linspace(rs_i, re_i - 1, min(24, max(1, re_i - rs_i)), dtype=int)
                for fi in run_fids:
                    d = mujoco.MjData(model)
                    _set_mj_human_state(model, d, zc['qpos'][int(fi)], zc['qvel'][int(fi)], act_v=0.05, floor_z=floor_z_init)
                    one = mjw.put_data(model, d, nworld=1, nconmax=ncon_tpl, njmax=njmax_tpl)
                    wp.synchronize()
                    arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
                    template_arrays = {nm: template_arrays[nm] + [arrays[nm]] for nm in arrays}
                    n_run_tpl += 1
        for k_st in range(12):
            q_sym_st, v_sym_st = build_symmetric_stand_qpos(model, q_maps, floor_z=float(model.geom_pos[model.geom('floor').id, 2]))
            d = mujoco.MjData(model)
            _set_mj_human_state(model, d, q_sym_st, v_sym_st, act_v=0.05, floor_z=floor_z_init)
            one = mjw.put_data(model, d, nworld=1, nconmax=ncon_tpl, njmax=njmax_tpl)
            wp.synchronize()
            arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
            template_arrays = {nm: template_arrays[nm] + [arrays[nm]] for nm in arrays}
            n_stand_tpl += 1
        templates = {nm: torch.cat(v) for nm, v in template_arrays.items()}
    n_roll_tpl = 0
    roll_tpl_ticks_l, roll_tpl_tucked_l = [], []
    if roll_enabled:
        zr_t = np.load(a.roll_clips_npz, allow_pickle=True)
        rgs_t = json.loads(str(zr_t['ranges'].item() if hasattr(zr_t['ranges'], 'item') else zr_t['ranges']))
        for it_rt in rgs_t:
            if 'dive_roll' not in str(it_rt.get('clip', '')):
                continue
            rs_r, re_r = int(it_rt['start']), int(it_rt['end'])
            L_r = max(1, re_r - rs_r)
            s_lo = rs_r
            s_hi = max(s_lo, rs_r + int(0.80 * L_r))
            fids_r = np.linspace(s_lo, s_hi, 16, dtype=int)
            tks_r = np.linspace(45, 130, len(fids_r), dtype=np.int64)
            for k_r_i, fi_r in enumerate(fids_r):
                qr0, vr0 = zr_t['qpos'][int(fi_r)], zr_t['qvel'][int(fi_r)]
                qrm, vrm = mirror_qpos_qvel(qr0, vr0, q_maps)
                tk_r_val = int(tks_r[k_r_i])
                for q_rc_cur, v_rc_cur in ((qr0, vr0), (qrm, vrm)):
                    d = mujoco.MjData(model)
                    _set_mj_human_state(model, d, q_rc_cur, v_rc_cur, act_v=0.05, floor_z=floor_z_init)
                    pz_rt = float(d.xpos[body_id['pelvis'], 2])
                    up_rt = float(d.xmat[body_id['pelvis'], 7])
                    one = mjw.put_data(model, d, nworld=1, nconmax=ncon_tpl, njmax=njmax_tpl)
                    wp.synchronize()
                    arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
                    template_arrays = {nm: template_arrays[nm] + [arrays[nm]] for nm in arrays}
                    roll_tpl_ticks_l.append(tk_r_val)
                    roll_tpl_tucked_l.append(bool((pz_rt < 0.50) or (up_rt < 0.35)))
                    n_roll_tpl += 1
        if n_roll_tpl > 0:
            templates = {nm: torch.cat(v) for nm, v in template_arrays.items()}
    roll_tpl_ticks_t = torch.as_tensor(roll_tpl_ticks_l, device=dev, dtype=torch.int64) if n_roll_tpl > 0 else torch.empty((0,), device=dev, dtype=torch.int64)
    roll_tpl_tucked_t = torch.as_tensor(roll_tpl_tucked_l, device=dev, dtype=torch.bool) if n_roll_tpl > 0 else torch.empty((0,), device=dev, dtype=torch.bool)
    n_fallen_tpl = 0
    fallen_supine_local, fallen_prone_local, fallen_side_local = [], [], []
    fallen_mocap_flat_local, fallen_mocap_mid_local = [], []
    fallen_tpl_prog_l = []
    fallen_tpl_seq_l = []
    fallen_tpl_end_l = []
    _GT_FAM_NAMES = ('supine', 'supine_roll', 'prone', 'side', 'pushup', 'kneel', 'tripod', 'lunge', 'squat', 'cmu_flat', 'cmu_mid')
    _GT_FAM_INIT_N = (540.0, 500.0, 420.0, 520.0, 380.0, 420.0, 420.0, 380.0, 120.0, 520.0, 400.0)
    _GT_FAM_PROBS = (0.14, 0.06, 0.14, 0.12, 0.08, 0.08, 0.08, 0.08, 0.06, 0.08, 0.08)
    _GT_FAM_TO_IDX = {nm: idx_f for idx_f, nm in enumerate(_GT_FAM_NAMES)}
    fallen_tpl_fam_l = []
    fallen_tpl_pz0_l = []
    if a.getup_specialist or (a.fuse_getup_ckpt is not None and a.fuse_getup_ckpt.exists()):
        fallen_list = _build_settled_fallen_templates(model, q_maps, floor_z=floor_z_init, n_base=None)
        _tier_prog = {
            'supine': 0.00, 'supine_roll': 0.08, 'prone': 0.16, 'side': 0.24,
            'pushup': 0.34, 'kneel': 0.45, 'bear_crawl': 0.47, 'low_tripod': 0.50,
            'tripod': 0.55, 'lunge': 0.66, 'squat': 0.76,
        }
        if a.getup_specialist and a.getup_backward_chain:
            _tier_prog.update({'supine': 0.00, 'supine_roll': 0.00, 'prone': 0.00, 'side': 0.00, 'squat': 0.85})
        for q_fl, v_fl, fl_kind in fallen_list:
            if a.getup_specialist and a.getup_backward_chain and fl_kind in ('tripod', 'kneel', 'pushup', 'lunge'):
                continue
            d = mujoco.MjData(model)
            _set_mj_human_state(model, d, q_fl, v_fl, act_v=0.05, floor_z=floor_z_init)
            pz_fl = float(d.xpos[body_id['pelvis'], 2]) - floor_z_init
            one = mjw.put_data(model, d, nworld=1, nconmax=ncon_tpl, njmax=njmax_tpl)
            wp.synchronize()
            arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
            template_arrays = {nm: template_arrays[nm] + [arrays[nm]] for nm in arrays}
            if fl_kind == 'supine':
                fallen_supine_local.append(n_fallen_tpl)
                fallen_mocap_flat_local.append(n_fallen_tpl)
            elif fl_kind == 'supine_roll':
                fallen_mocap_flat_local.append(n_fallen_tpl)
            elif fl_kind == 'prone':
                fallen_prone_local.append(n_fallen_tpl)
                fallen_mocap_flat_local.append(n_fallen_tpl)
            elif fl_kind == 'side':
                fallen_side_local.append(n_fallen_tpl)
                fallen_mocap_flat_local.append(n_fallen_tpl)
            else:
                fallen_mocap_mid_local.append(n_fallen_tpl)
            fallen_tpl_prog_l.append(_tier_prog.get(fl_kind, float(np.clip((pz_fl - 0.12) / 0.70, 0.0, 1.0))))
            fallen_tpl_seq_l.append(-1)
            fallen_tpl_end_l.append(-1)
            _fam_alias = {'low_tripod': 'tripod', 'bear_crawl': 'kneel'}
            fallen_tpl_fam_l.append(_GT_FAM_TO_IDX.get(_fam_alias.get(fl_kind, fl_kind), 4))
            fallen_tpl_pz0_l.append(float(pz_fl))
            n_fallen_tpl += 1
        if a.getup_clips_npz is not None and a.getup_clips_npz.exists():
            z_g2 = np.load(a.getup_clips_npz, allow_pickle=True)
            g2_rgs = json.loads(str(z_g2['ranges'].item() if hasattr(z_g2['ranges'], 'item') else z_g2['ranges']))
            n_samp_g = 16 if (a.getup_specialist and a.getup_height_ladder) else (2 if (int(a.max_fallen_tpl) <= 96) else (12 if int(a.max_fallen_tpl) >= 200 else 5))
            for it_g2 in g2_rgs:
                if n_fallen_tpl >= int(a.max_fallen_tpl):
                    break
                if a.getup_specialist and (a.getup_backward_chain or a.getup_height_ladder) and ('cmu_' not in str(it_g2.get('clip', ''))):
                    continue
                s_g2, e_g2 = int(it_g2['start']), int(it_g2['end'])
                if a.getup_specialist and a.getup_backward_chain:
                    L_g2 = max(1, e_g2 - s_g2)
                    t_flat = min(e_g2 - 20, s_g2 + max(5, int(0.18 * L_g2)))
                    t_stand = e_g2 - 5
                    if gt_clip_pz_all is not None and gt_clip_up_all is not None:
                        for fi_sc in range(t_flat, e_g2):
                            sq_sc = gt_raw_to_seq_idx.get(fi_sc, -1)
                            if sq_sc >= 0 and float(gt_clip_pz_all[sq_sc].item()) >= 0.84 and float(gt_clip_up_all[sq_sc].item()) >= 0.85:
                                t_stand = fi_sc
                                break
                    f_grid = np.linspace(t_flat, max(t_flat + 1, t_stand - 2), 20, dtype=int)
                else:
                    span_lo = (s_g2 + int(0.15 * (e_g2 - s_g2))) if a.getup_height_ladder else ((s_g2 + 4) if (e_g2 - s_g2) > 15 else s_g2)
                    span_hi = max(span_lo, (e_g2 - 5) if a.getup_height_ladder else (s_g2 + int(0.92 * (e_g2 - s_g2))))
                    f_grid = np.linspace(span_lo, span_hi, n_samp_g, dtype=int)
                    t_flat, t_stand = span_lo, e_g2 - 5
                for fi_g2 in f_grid:
                    if n_fallen_tpl >= int(a.max_fallen_tpl):
                        break
                    qg0, vg0 = z_g2['qpos'][int(fi_g2)], z_g2['qvel'][int(fi_g2)]
                    qgm, vgm = mirror_qpos_qvel(qg0, vg0, q_maps)
                    base_seq = gt_raw_to_seq_idx.get(int(fi_g2), -1)
                    base_end = int(gt_clip_end_t[base_seq].item()) if (base_seq >= 0 and gt_clip_end_t is not None) else -1
                    if a.getup_specialist and a.getup_backward_chain:
                        st_seq = gt_raw_to_seq_idx.get(int(t_stand), -1)
                        if st_seq >= 0:
                            base_end = max(base_seq, st_seq)
                    mir_seq = (base_seq + gt_nf_half) if (base_seq >= 0 and gt_clip_q_all is not None) else -1
                    mir_end = int(gt_clip_end_t[mir_seq].item()) if (mir_seq >= 0 and gt_clip_end_t is not None) else -1
                    pairs_g2 = (((qg0, vg0), (base_seq, base_end)),) if (a.getup_specialist and ((not a.mirror_equivariant) or use_asym_low_gate)) else zip(((qg0, vg0), (qgm, vgm)), ((base_seq, base_end), (mir_seq, mir_end)))
                    for (q_gc_cur, v_gc_cur), (sq_i, ed_i) in pairs_g2:
                        d = mujoco.MjData(model)
                        q_set = q_gc_cur[:nq_h_gt].copy()
                        v_set = v_gc_cur[:nv_h_gt].copy()
                        _set_mj_human_state(model, d, q_set, v_set, act_v=0.05, floor_z=floor_z_init, forward_only=True)
                        min_bz = min(float(d.xpos[bid, 2]) for bid in human_bids_gt)
                        if min_bz < floor_z_init + 0.03:
                            q_set[2] += (floor_z_init + 0.03) - min_bz
                            _set_mj_human_state(model, d, q_set, v_set, act_v=0.05, floor_z=floor_z_init, forward_only=True)
                        for st_i2 in range(20):
                            mujoco.mj_step(model, d)
                            if st_i2 % 5 == 4:
                                d.qvel[:nv_h_gt] *= 0.70
                        q_s2 = d.qpos[:nq_h_gt].copy()
                        v_s2 = np.clip(d.qvel[:nv_h_gt].copy(), -1.0, 1.0) * 0.15
                        pz_g2 = float(d.xpos[body_id['pelvis'], 2]) - floor_z_init
                        up_chk_g2 = float(d.xmat[body_id['pelvis'], 7])
                        pz_lim_g2 = 0.85 if (a.getup_specialist and a.getup_backward_chain) else 0.80
                        if (not np.isfinite(q_s2).all()) or (not np.isfinite(v_s2).all()) or pz_g2 >= pz_lim_g2:
                            continue
                        if a.getup_height_ladder and pz_g2 >= 0.38 and up_chk_g2 < 0.15:
                            continue
                        q_s2[0] = 0.0
                        q_s2[1] = 0.0
                        _set_mj_human_state(model, d, q_s2, v_s2, act_v=0.05, floor_z=floor_z_init, forward_only=True)
                        one = mjw.put_data(model, d, nworld=1, nconmax=ncon_tpl, njmax=njmax_tpl)
                        wp.synchronize()
                        arrays = {nm: wp.to_torch(v).clone() for nm, v in world_arrays(one, wp)}
                        template_arrays = {nm: template_arrays[nm] + [arrays[nm]] for nm in arrays}
                        if pz_g2 < 0.34:
                            fallen_mocap_flat_local.append(n_fallen_tpl)
                        else:
                            fallen_mocap_mid_local.append(n_fallen_tpl)
                        if a.getup_specialist and a.getup_backward_chain:
                            tau_prog = float(np.clip((int(fi_g2) - t_flat) / max(1, t_stand - t_flat), 0.0, 0.96))
                            fallen_tpl_prog_l.append(round(tau_prog, 3))
                        else:
                            up_g2 = float(d.xmat[body_id['pelvis'], 7])
                            pz_frac = float(np.clip((pz_g2 - 0.12) / 0.70, 0.0, 1.0))
                            up_frac = float(np.clip((up_g2 + 0.20) / 1.15, 0.0, 1.0))
                            fallen_tpl_prog_l.append(round(min(pz_frac, 0.5 * pz_frac + 0.5 * up_frac), 3))
                        fallen_tpl_seq_l.append(sq_i)
                        fallen_tpl_end_l.append(ed_i)
                        fallen_tpl_fam_l.append(9 if pz_g2 < 0.34 else 10)
                        fallen_tpl_pz0_l.append(float(pz_g2))
                        n_fallen_tpl += 1
        if n_fallen_tpl > 0:
            templates = {nm: torch.cat(v) for nm, v in template_arrays.items()}
    print(f'[Axis Teacher Templates] walk={n_walk_tpl}, run_rsi={n_run_tpl}, stand_rsi={n_stand_tpl}, roll_rsi={n_roll_tpl}, fallen_rsi={n_fallen_tpl}', flush=True)

    n = a.worlds
    wd = mjw.put_data(model, first, nworld=n, nconmax=ncon_tpl, njmax=njmax_tpl)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=2_000_000_000)

    base_student = None
    if a.base_ckpt is not None and a.base_ckpt.exists():
        base_student = load_graph_student(str(a.base_ckpt), arithmetic=('dense' if cuda else 'sparse')).to(dev).eval()
        for prm in base_student.parameters():
            prm.requires_grad_(False)

    sched_len = max(int(a.horizon), 400) + 75
    recent_imp_sched = torch.zeros((n, sched_len, 3), dtype=torch.float32, device=dev)
    body_oh_sched = torch.zeros((n, sched_len, 4), dtype=torch.float32, device=dev)

    push_prob_ref = [0.0 if (a.jog_specialist or a.roll_specialist or a.step_over_specialist) else (0.45 if a.resume is not None else 0.0)]

    def make_sched(i: int, push_prob: float | None = None):
        p_use = push_prob_ref[0] if push_prob is None else float(push_prob)
        force = np.zeros((sched_len, 3), dtype=np.float64)
        bodies = ['thoracic1'] * len(force)
        if a.getup_specialist:
            bids = np.asarray([body_id[b] for b in bodies], dtype=np.int64)
            return torch.from_numpy(force).to(dev, dtype=torch.float32), torch.from_numpy(bids).to(dev)
        elif rng.random() < p_use and a.horizon > 160:
            n_p = int(rng.choice((1, 2)))
            t_p = int(rng.integers(75, min(220, a.horizon - 30)))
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
                elif rng.random() < 0.14:
                    # Stage 13: Bottomless pit rim-edge lateral tip recovery drill
                    bname = 'thoracic1'
                    dur = int(rng.integers(10, 18))
                    strength = float(rng.uniform(120.0, 180.0))
                    ang = float(rng.choice((-0.5 * math.pi, 0.5 * math.pi)) + rng.uniform(-0.35, 0.35))
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                elif rng.random() < 0.55:
                    # 55% of head_neck strikes are frontal jabs (~180 deg opposing +X) to drill crossing-free backward catch
                    bname, dur, strength = 'head_neck', int(rng.integers(4, 10)), float(rng.uniform(130.0, 220.0))
                    ang = float(rng.uniform(math.pi - 0.45, math.pi + 0.45)) if rng.random() < 0.55 else float(rng.uniform(-math.pi, math.pi))
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                else:
                    bname, dur, strength = str(rng.choice(('thoracic1', 'humerus_l', 'humerus_r'))), int(rng.integers(8, 22)), float(rng.uniform(70.0, 175.0))
                    ang = float(rng.uniform(-math.pi, math.pi))
                    force[t_p:t_p + dur, :2] = [strength * math.cos(ang), strength * math.sin(ang)]
                bodies[t_p:t_p + dur] = [bname] * dur
                t_p += dur + int(rng.integers(140, 240))
        rimp, _, boh = _schedule_aux_v3(force, bodies)
        recent_imp_sched[i] = torch.from_numpy(rimp).to(dev)
        body_oh_sched[i] = torch.from_numpy(boh).to(dev)
        bids = np.asarray([body_id[b] for b in bodies], dtype=np.int64)
        return torch.from_numpy(force).to(dev, dtype=torch.float32), torch.from_numpy(bids).to(dev)

    cmd_scale_ref = [0.50 if a.init_bridge is not None else 1.0]
    walk_ref_t = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32)
    disc_zero_ready = [False]

    def _sample_curr(m: int) -> torch.Tensor:
        if a.getup_specialist:
            out_g = torch.zeros((m, 4), device=dev, dtype=torch.float32)
            if a.getup_discovery:
                if a.getup_discovery_all_poses:
                    if disc_zero_ready[0]:
                        vf_g = np.where(rng.random(m) < 0.25, rng.uniform(0.0, 0.35, size=m), rng.uniform(0.65, 0.95, size=m))
                    else:
                        vf_g = rng.uniform(0.0, 0.35, size=m)
                else:
                    vf_g = np.zeros((m,), dtype=np.float64)
            elif a.getup_gravity_curriculum or a.getup_height_ladder:
                vf_g = rng.uniform(0.0, 0.55, size=m)
            else:
                vf_g = rng.uniform(0.75, 1.05, size=m)
            out_g[:, 0] = torch.from_numpy(vf_g.astype(np.float32)).to(dev)
            return out_g
        if a.jog_specialist:
            out_j = torch.zeros((m, 4), device=dev, dtype=torch.float32)
            out_j[:, 0] = torch.from_numpy(rng.uniform(1.70, 2.35, size=m).astype(np.float32)).to(dev)
            return out_j
        if a.roll_specialist:
            return torch.tensor([1.80, 0.0, 0.0, -0.23], device=dev, dtype=torch.float32).unsqueeze(0).expand(m, -1).clone()
        if a.step_over_specialist:
            out_so = torch.zeros((m, 4), device=dev, dtype=torch.float32)
            out_so[:, 0] = torch.from_numpy(rng.uniform(0.55, 0.90, size=m).astype(np.float32)).to(dev)
            out_so[:, 3] = 0.054
            return out_so
        c_full = sample_axis_commands(m, rng, dev, roll_prob=roll_prob_eff)
        sc = float(cmd_scale_ref[0])
        if sc >= 0.999:
            return c_full
        return walk_ref_t.unsqueeze(0) + sc * (c_full - walk_ref_t.unsqueeze(0))

    cmd4_cur = _sample_curr(n)
    cmd4_tgt = cmd4_cur.clone()
    cmd_switch_ticks = torch.from_numpy(rng.integers(140, 240, size=n)).to(dev)
    roll_seq_tick = torch.full((n,), -1, device=dev, dtype=torch.int64)
    roll_recov_streak = torch.zeros((n,), device=dev, dtype=torch.int64)
    roll_did_tuck = torch.zeros((n,), device=dev, dtype=torch.bool)
    roll_grace_buf = torch.zeros((n,), device=dev, dtype=torch.bool)
    getup_active = torch.zeros((n,), device=dev, dtype=torch.bool)
    getup_recov_streak = torch.zeros((n,), device=dev, dtype=torch.int64)
    ever_stood_gt = torch.zeros((n,), device=dev, dtype=torch.bool)
    getup_prev_pz = torch.full((n,), 0.92, device=dev, dtype=torch.float32)
    is_eval_mode = [False]
    eval_fallen_idx = [-1] * n

    def _init_cmd_rows(idx, new_c: torch.Tensor, *, snap_all: bool = True) -> None:
        is_rl = (new_c[:, 3] < -0.20) & (not a.roll_specialist)
        roll_seq_tick[idx] = torch.where(is_rl, torch.zeros_like(roll_seq_tick[idx]), torch.full_like(roll_seq_tick[idx], -1))
        roll_recov_streak[idx] = 0
        roll_did_tuck[idx] = False
        roll_grace_buf[idx] = False
        app = torch.tensor([1.80, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32).unsqueeze(0).expand(len(idx), -1)
        c_use = torch.where(is_rl.unsqueeze(-1), app, new_c)
        cmd4_tgt[idx] = c_use
        if snap_all:
            cmd4_cur[idx] = c_use
        else:
            snap_m = is_rl | (torch.rand((len(idx),), device=dev) < 0.50)
            if bool(snap_m.any()):
                cmd4_cur[idx[snap_m]] = c_use[snap_m]

    _init_cmd_rows(torch.arange(n, device=dev, dtype=torch.int64), cmd4_cur.clone(), snap_all=True)

    it_ref = [0]
    flat_gt_t = torch.as_tensor(fallen_mocap_flat_local, device=dev, dtype=torch.int64) if fallen_mocap_flat_local else None
    mid_gt_t = torch.as_tensor(fallen_mocap_mid_local, device=dev, dtype=torch.int64) if fallen_mocap_mid_local else None
    fallen_prog_np = np.asarray(fallen_tpl_prog_l, dtype=np.float32) if fallen_tpl_prog_l else np.empty((0,), dtype=np.float32)
    fallen_prog_t = torch.from_numpy(fallen_prog_np).to(dev) if len(fallen_prog_np) else torch.empty((0,), device=dev, dtype=torch.float32)
    fallen_tpl_seq_t = torch.as_tensor(fallen_tpl_seq_l, device=dev, dtype=torch.int64) if fallen_tpl_seq_l else torch.empty((0,), device=dev, dtype=torch.int64)
    fallen_tpl_end_t = torch.as_tensor(fallen_tpl_end_l, device=dev, dtype=torch.int64) if fallen_tpl_end_l else torch.empty((0,), device=dev, dtype=torch.int64)
    world_gt_seq_pos = torch.full((n,), -1, device=dev, dtype=torch.int64)
    world_gt_seq_end = torch.full((n,), -1, device=dev, dtype=torch.int64)
    getup_stage_lo = [0.72 if (a.getup_specialist and a.getup_backward_chain) else 0.0]
    world_is_flat_gt = torch.zeros((n,), device=dev, dtype=torch.bool)
    world_in_frontier_gt = torch.zeros((n,), device=dev, dtype=torch.bool)
    world_fallen_local = torch.full((n,), -1, device=dev, dtype=torch.int64)
    world_assist_scale = torch.ones((n,), device=dev, dtype=torch.float32)
    tpl_assist_N = None
    wm_grav = wp.to_torch(wm.opt.gravity)
    getup_g_ref = [1.50 if (a.getup_specialist and a.getup_gravity_curriculum) else 9.81]
    grav_earth_reset_done = [False]
    if a.getup_specialist and a.getup_gravity_curriculum:
        wm_grav[0, 2] = -float(getup_g_ref[0])
        wp.synchronize()
    getup_assist_ref = [0.0 if (a.getup_specialist and (a.getup_backward_chain or a.getup_gravity_curriculum or a.getup_height_ladder or a.getup_discovery)) else (480.0 if a.getup_specialist else 0.0)]
    n_gt_fam = len(_GT_FAM_NAMES)
    fam_assist_N = torch.tensor(_GT_FAM_INIT_N, device=dev, dtype=torch.float32) if (a.getup_specialist and (not a.getup_backward_chain) and (not a.getup_gravity_curriculum) and (not a.getup_height_ladder) and (not a.getup_discovery)) else None
    fallen_pz0_np = np.asarray(fallen_tpl_pz0_l, dtype=np.float32) if fallen_tpl_pz0_l else np.empty((0,), dtype=np.float32)
    fallen_pz0_t = torch.from_numpy(fallen_pz0_np).to(dev) if len(fallen_pz0_np) else torch.empty((0,), device=dev, dtype=torch.float32)
    ladder_pz_lo = [float(a.ladder_pz_lo)]
    ladder_next_step_it = [0]
    ladder_zero_reset_done = [False]
    tpl_ema_sr = np.full((max(1, n_fallen_tpl),), 0.35, dtype=np.float32)
    tpl_ep_cnt = np.zeros((max(1, n_fallen_tpl),), dtype=np.int32)
    win_gt_fr = [0, 0]
    win_gt_fr_pz = [0.0, 0]
    fam_tpl_tensors = []
    fam_active_ids = []
    if len(fallen_tpl_fam_l) == n_fallen_tpl and n_fallen_tpl > 0:
        for fi_k in range(n_gt_fam):
            idxs_f = [ti_f for ti_f, ff_v in enumerate(fallen_tpl_fam_l) if ff_v == fi_k]
            fam_tpl_tensors.append(torch.as_tensor(idxs_f, device=dev, dtype=torch.int64) if idxs_f else None)
            if idxs_f:
                fam_active_ids.append(fi_k)
    fam_sample_p = np.asarray([_GT_FAM_PROBS[fi_k] for fi_k in fam_active_ids], dtype=np.float64) if fam_active_ids else np.empty((0,), dtype=np.float64)
    if len(fam_sample_p):
        fam_sample_p = fam_sample_p / fam_sample_p.sum()
    _GT_GRAV_PROBS = (0.20, 0.04, 0.20, 0.12, 0.08, 0.08, 0.08, 0.08, 0.00, 0.04, 0.08)
    grav_active_ids = [fi_k for fi_k in fam_active_ids if _GT_GRAV_PROBS[fi_k] > 0.0]
    grav_sample_p = np.asarray([_GT_GRAV_PROBS[fi_k] for fi_k in grav_active_ids], dtype=np.float64) if grav_active_ids else np.empty((0,), dtype=np.float64)
    if len(grav_sample_p):
        grav_sample_p = grav_sample_p / grav_sample_p.sum()
    world_fam_gt = torch.zeros((n,), device=dev, dtype=torch.int64)
    fam_win = [[0, 0] for _ in range(n_gt_fam)]
    fam_last_sr = [0.0 for _ in range(n_gt_fam)]
    fam_zero_reset_done = [False]
    if fam_assist_N is not None:
        getup_assist_ref[0] = round(float(fam_assist_N[fam_active_ids].mean().item()) if fam_active_ids else float(fam_assist_N.mean().item()), 1)
    disc_canon_ids = [
        int(fallen_supine_local[0]) if fallen_supine_local else 0,
        int(fallen_prone_local[0]) if fallen_prone_local else 0,
        int(fallen_side_local[0]) if fallen_side_local else 0,
        int(fam_tpl_tensors[5][0].item()) if (len(fam_tpl_tensors) > 5 and fam_tpl_tensors[5] is not None) else 0,
    ]
    disc_ep_max_pz = torch.zeros((n,), device=dev, dtype=torch.float32)
    disc_slot_win = [[0, 0, 0.0, 0.0] for _ in range(4)]
    world_disc_slot = torch.zeros((n,), device=dev, dtype=torch.int64)
    disc_zero_reset_done = [False]
    if a.getup_specialist and a.getup_discovery and a.disc_init_slots:
        slots_v = [float(x.strip()) for x in a.disc_init_slots.split(',') if x.strip()]
        if len(slots_v) != 4:
            raise ValueError(f'Expected 4 values for --disc-init-slots, got {slots_v}')
        disc_assist_N = torch.tensor(slots_v, device=dev, dtype=torch.float32)
        getup_assist_ref[0] = round(float(disc_assist_N.mean().item()), 1)
    elif a.getup_specialist and a.getup_discovery and float(a.disc_init_assist) > 0.0:
        _da0 = float(a.disc_init_assist)
        disc_assist_N = torch.tensor([_da0, max(0.0, _da0 - 55.0), _da0, max(0.0, _da0 - 50.0)], device=dev, dtype=torch.float32)
        getup_assist_ref[0] = round(float(disc_assist_N.mean().item()), 1)
    else:
        disc_assist_N = None
    disc_zero_ready[0] = bool(disc_assist_N is None or float(disc_assist_N.max().item()) <= 0.1)
    roll_bar_xy = torch.zeros((n, 4), device=dev, dtype=torch.float32)
    roll_passed_bar = torch.zeros((n,), device=dev, dtype=torch.bool)
    roll_ever_cleared = torch.zeros((n,), device=dev, dtype=torch.bool)
    prev_bar_dx = torch.full((n,), 3.00, device=dev, dtype=torch.float32)
    roll_ep_min_dx = torch.full((n,), 3.00, device=dev, dtype=torch.float32)
    roll_spec_win = [0, 0, 0, 0.0, 0]
    roll_assist_N = [0.0]
    _has_roll_demos = bool(a.roll_specialist and ((a.bc_demos_pt is not None and a.bc_demos_pt.exists()) or a.skip_spec_bc))
    roll_bar_lo_z = [0.32 if (not a.roll_specialist or _has_roll_demos) else 0.02]
    roll_bar_up_z = [1.25 if (not a.roll_specialist or _has_roll_demos) else 1.68]
    roll_zero_ready = [bool((not a.roll_specialist) or _has_roll_demos)]
    roll_zero_reset_done = [bool(_has_roll_demos)]
    roll_zero_it = [0]
    eval_roll_mask_ref = [None]
    arena_curr = (
        ArenaWarpCurriculum(model, n, dev, floor_z=floor_z_init)
        if (ArenaWarpCurriculum is not None and a.arena_model and (a.arena_curriculum or a.roll_specialist or roll_enabled))
        else None
    )
    use_terrain_curr = bool(arena_curr is not None and a.arena_curriculum and (not a.getup_specialist) and (not a.jog_specialist) and (not a.roll_specialist))
    last_det_getup = [0.0]

    def _choose_tpl(idx):
        w_t = torch.randint(0, n_walk_tpl, (len(idx),), device=dev)
        if is_eval_mode[0]:
            if n_fallen_tpl > 0:
                fa_lo_ev = n_walk_tpl + n_run_tpl + n_stand_tpl + n_roll_tpl
                out_ev = w_t.clone()
                for pos_i, wi in enumerate(idx.tolist()):
                    ft_local = eval_fallen_idx[wi]
                    if ft_local >= 0:
                        out_ev[pos_i] = fa_lo_ev + (ft_local % n_fallen_tpl)
                        roll_grace_buf[wi] = True
                return out_ev
            return w_t
        if a.getup_specialist and n_fallen_tpl > 0:
            fa_lo = n_walk_tpl + n_run_tpl + n_stand_tpl + n_roll_tpl
            use_fl = (torch.rand((len(idx),), device=dev) < 0.85) if a.getup_backward_chain else torch.ones((len(idx),), device=dev, dtype=torch.bool)
            out_gt = w_t
            getup_active[idx] = use_fl
            getup_recov_streak[idx] = 0
            ever_stood_gt[idx] = False
            roll_grace_buf[idx] = use_fl
            if bool(use_fl.any()):
                if a.getup_backward_chain and len(fallen_prog_np) == n_fallen_tpl:
                    s_lo = float(getup_stage_lo[0])
                    if s_lo <= 0.02:
                        pool = np.arange(n_fallen_tpl, dtype=np.int64)
                        flat_pool = np.nonzero(fallen_prog_np <= 0.12)[0]
                        if len(flat_pool) > 0:
                            r_p = rng.random(len(idx))
                            pick_fl = r_p < 0.75
                            sel_fl = rng.choice(flat_pool, size=len(idx))
                            sel_all = rng.choice(pool, size=len(idx))
                            fl_k = torch.from_numpy(np.where(pick_fl, sel_fl, sel_all).astype(np.int64)).to(dev)
                        else:
                            fl_k = torch.randint(0, n_fallen_tpl, (len(idx),), device=dev)
                        world_in_frontier_gt[idx] = use_fl & (fallen_prog_t[fl_k] <= 0.12)
                    else:
                        band_pool = np.nonzero((fallen_prog_np >= s_lo) & (fallen_prog_np <= min(1.0, s_lo + 0.16)))[0]
                        wide_pool = np.nonzero(fallen_prog_np >= s_lo)[0]
                        use_pool = wide_pool if len(band_pool) == 0 else (band_pool if rng.random() < 0.85 else wide_pool)
                        if len(use_pool) == 0:
                            use_pool = np.arange(n_fallen_tpl, dtype=np.int64)
                        fl_k = torch.from_numpy(rng.choice(use_pool, size=len(idx)).astype(np.int64)).to(dev)
                        world_in_frontier_gt[idx] = use_fl & ((fallen_prog_t[fl_k] >= s_lo) & (fallen_prog_t[fl_k] <= min(1.0, s_lo + 0.16)))
                    world_is_flat_gt[idx] = use_fl & (fallen_prog_t[fl_k] <= 0.12)
                elif a.getup_discovery:
                    if not a.getup_discovery_all_poses:
                        disc_canon_t = torch.as_tensor(disc_canon_ids, device=dev, dtype=torch.int64)
                        slot_w = idx % 4
                        fl_k = disc_canon_t[slot_w]
                        world_disc_slot[idx] = slot_w
                        world_fam_gt[idx] = torch.as_tensor([0, 2, 3, 5], device=dev, dtype=torch.int64)[slot_w]
                        world_is_flat_gt[idx] = use_fl & (slot_w < 3)
                        world_in_frontier_gt[idx] = use_fl
                    else:
                        _disc_spec = ((0, 0.28), (2, 0.28), (3, 0.22), (1, 0.05), (4, 0.05), (5, 0.06), (6, 0.06))
                        _d_fams = [fi_d for fi_d, _ in _disc_spec if fi_d < len(fam_tpl_tensors) and fam_tpl_tensors[fi_d] is not None]
                        if _d_fams:
                            _d_probs = np.asarray([pw for fi_d, pw in _disc_spec if fi_d in _d_fams], dtype=np.float64)
                            _d_probs /= _d_probs.sum()
                            picked_fams = rng.choice(_d_fams, size=len(idx), p=_d_probs)
                            fl_k_l, is_fl_l, sl_l = [], [], []
                            for f_id_i in picked_fams.tolist():
                                t_f = fam_tpl_tensors[f_id_i]
                                fl_k_l.append(int(t_f[int(rng.integers(0, len(t_f)))].item()))
                                is_fl_l.append(f_id_i in (0, 1, 2, 3))
                                sl_l.append(0 if f_id_i == 0 else (1 if f_id_i == 2 else (2 if f_id_i == 3 else 3)))
                            fl_k = torch.as_tensor(fl_k_l, device=dev, dtype=torch.int64)
                            world_fam_gt[idx] = torch.as_tensor(picked_fams, device=dev, dtype=torch.int64)
                            world_disc_slot[idx] = torch.as_tensor(sl_l, device=dev, dtype=torch.int64)
                            world_is_flat_gt[idx] = use_fl & torch.as_tensor(is_fl_l, device=dev, dtype=torch.bool)
                        else:
                            fl_k = torch.randint(0, n_fallen_tpl, (len(idx),), device=dev)
                            world_fam_gt[idx] = 0
                            world_disc_slot[idx] = 0
                            world_is_flat_gt[idx] = use_fl
                        world_in_frontier_gt[idx] = use_fl
                elif a.getup_height_ladder and len(fallen_pz0_np) == n_fallen_tpl:
                    p_lo = float(ladder_pz_lo[0])

                    def _wchoice(pool_arr: np.ndarray, sz: int) -> np.ndarray:
                        w_arr = np.clip(1.15 - tpl_ema_sr[pool_arr], 0.10, 1.15).astype(np.float64)
                        w_arr /= w_arr.sum()
                        return rng.choice(pool_arr, size=sz, p=w_arr)

                    if p_lo <= 0.16:
                        flat_pool = np.nonzero(fallen_pz0_np <= 0.34)[0]
                        all_pool = np.arange(n_fallen_tpl, dtype=np.int64)
                        pick_fl = rng.random(len(idx)) < 0.75
                        sel_fl = _wchoice(flat_pool if len(flat_pool) else all_pool, len(idx))
                        sel_all = _wchoice(all_pool, len(idx))
                        fl_k_np = np.where(pick_fl, sel_fl, sel_all).astype(np.int64)
                        in_fr_np = (fallen_pz0_np[fl_k_np] <= 0.34)
                    else:
                        fr_pool = np.nonzero((fallen_pz0_np >= p_lo) & (fallen_pz0_np <= p_lo + 0.10))[0]
                        rev_pool = np.nonzero(fallen_pz0_np > p_lo + 0.10)[0]
                        if len(fr_pool) == 0:
                            fr_pool = np.nonzero(fallen_pz0_np >= p_lo)[0]
                        if len(fr_pool) == 0:
                            fr_pool = np.arange(n_fallen_tpl, dtype=np.int64)
                        if len(rev_pool) == 0:
                            rev_pool = fr_pool
                        pick_fr = rng.random(len(idx)) < 0.65
                        sel_fr = _wchoice(fr_pool, len(idx))
                        sel_rv = _wchoice(rev_pool, len(idx))
                        fl_k_np = np.where(pick_fr, sel_fr, sel_rv).astype(np.int64)
                        in_fr_np = (fallen_pz0_np[fl_k_np] >= p_lo) & (fallen_pz0_np[fl_k_np] <= p_lo + 0.10)
                    fl_k = torch.from_numpy(fl_k_np).to(dev)
                    fam_sel = [fallen_tpl_fam_l[int(k_i)] for k_i in fl_k_np.tolist()]
                    world_fam_gt[idx] = torch.as_tensor(fam_sel, device=dev, dtype=torch.int64)
                    world_is_flat_gt[idx] = use_fl & (fallen_pz0_t[fl_k] <= 0.34)
                    world_in_frontier_gt[idx] = use_fl & torch.from_numpy(in_fr_np).to(dev)
                elif a.getup_gravity_curriculum and len(grav_active_ids) > 0:
                    picked_fams = rng.choice(grav_active_ids, size=len(idx), p=grav_sample_p)
                    fl_k_l = []
                    is_fl_l = []
                    for f_id_i in picked_fams.tolist():
                        t_f = fam_tpl_tensors[f_id_i]
                        fl_k_l.append(int(t_f[int(rng.integers(0, len(t_f)))].item()))
                        is_fl_l.append(f_id_i in (0, 1, 2, 3, 9))
                    fl_k = torch.as_tensor(fl_k_l, device=dev, dtype=torch.int64)
                    world_fam_gt[idx] = torch.as_tensor(picked_fams, device=dev, dtype=torch.int64)
                    world_is_flat_gt[idx] = use_fl & torch.as_tensor(is_fl_l, device=dev, dtype=torch.bool)
                    world_in_frontier_gt[idx] = use_fl
                elif fam_assist_N is not None and len(fam_active_ids) > 0:
                    picked_fams = rng.choice(fam_active_ids, size=len(idx), p=fam_sample_p)
                    fl_k_l = []
                    is_fl_l = []
                    for f_id_i in picked_fams.tolist():
                        t_f = fam_tpl_tensors[f_id_i]
                        fl_k_l.append(int(t_f[int(rng.integers(0, len(t_f)))].item()))
                        is_fl_l.append(f_id_i in (0, 1, 2, 3, 9))
                    fl_k = torch.as_tensor(fl_k_l, device=dev, dtype=torch.int64)
                    world_fam_gt[idx] = torch.as_tensor(picked_fams, device=dev, dtype=torch.int64)
                    world_is_flat_gt[idx] = use_fl & torch.as_tensor(is_fl_l, device=dev, dtype=torch.bool)
                    world_in_frontier_gt[idx] = use_fl
                elif flat_gt_t is not None and mid_gt_t is not None:
                    p_flat = 0.50 if getup_assist_ref[0] > 200.0 else 0.72
                    pick_flat = torch.rand((len(idx),), device=dev) < p_flat
                    fl_flat = flat_gt_t[torch.randint(0, len(flat_gt_t), (len(idx),), device=dev)]
                    fl_mid = mid_gt_t[torch.randint(0, len(mid_gt_t), (len(idx),), device=dev)]
                    fl_k = torch.where(pick_flat, fl_flat, fl_mid)
                    world_is_flat_gt[idx] = use_fl & pick_flat
                    world_in_frontier_gt[idx] = use_fl
                else:
                    fl_k = torch.randint(0, n_fallen_tpl, (len(idx),), device=dev)
                    world_is_flat_gt[idx] = use_fl
                    world_in_frontier_gt[idx] = use_fl
                out_gt = torch.where(use_fl, fa_lo + fl_k, out_gt)
                world_fallen_local[idx] = torch.where(use_fl, fl_k, torch.full_like(fl_k, -1))
                if len(fallen_tpl_seq_t) == n_fallen_tpl:
                    world_gt_seq_pos[idx] = torch.where(use_fl, fallen_tpl_seq_t[fl_k], torch.full_like(world_gt_seq_pos[idx], -1))
                    world_gt_seq_end[idx] = torch.where(use_fl, fallen_tpl_end_t[fl_k], torch.full_like(world_gt_seq_end[idx], -1))
            else:
                world_gt_seq_pos[idx] = -1
                world_gt_seq_end[idx] = -1
                world_is_flat_gt[idx] = False
                world_in_frontier_gt[idx] = False
                world_fallen_local[idx] = -1
            return out_gt
        if a.jog_specialist and n_run_tpl > 0:
            p_run = 0.30 if (a.skip_spec_bc or it_ref[0] >= 12) else 0.50
            use_run = torch.rand((len(idx),), device=dev) < p_run
            r_t = torch.randint(n_walk_tpl, n_walk_tpl + n_run_tpl, (len(idx),), device=dev)
            return torch.where(use_run, r_t, w_t)
        if a.roll_specialist and n_roll_tpl > 0:
            rl_lo = n_walk_tpl + n_run_tpl + n_stand_tpl
            p_rl_s = 0.0
            use_rl_s = torch.rand((len(idx),), device=dev) < p_rl_s
            out_rs = w_t
            if False and n_run_tpl > 0:
                use_rn_r = torch.rand((len(idx),), device=dev) < 0.50
                r_t_rs = torch.randint(n_walk_tpl, n_walk_tpl + n_run_tpl, (len(idx),), device=dev)
                out_rs = torch.where(use_rn_r, r_t_rs, w_t)
            u_idx = idx[~use_rl_s]
            if len(u_idx):
                roll_seq_tick[u_idx] = -1
                roll_did_tuck[u_idx] = False
                roll_recov_streak[u_idx] = 0
                roll_grace_buf[u_idx] = False
                cmd4_cur[u_idx] = torch.tensor([1.80, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32)
                cmd4_tgt[u_idx] = cmd4_cur[u_idx]
            if bool(use_rl_s.any()):
                rl_k = torch.randint(0, n_roll_tpl, (len(idx),), device=dev)
                out_rs = torch.where(use_rl_s, rl_lo + rl_k, out_rs)
                w_idx = idx[use_rl_s]
                k_sel = rl_k[use_rl_s]
                roll_seq_tick[w_idx] = roll_tpl_ticks_t[k_sel]
                roll_did_tuck[w_idx] = roll_tpl_tucked_t[k_sel]
                cmd4_cur[w_idx] = torch.tensor([1.80, 0.0, 0.0, -0.23], device=dev, dtype=torch.float32)
                cmd4_tgt[w_idx] = cmd4_cur[w_idx]
                roll_grace_buf[w_idx] = True
            return out_rs
        out_t = w_t
        if n_stand_tpl > 0:
            s_lo = n_walk_tpl + n_run_tpl
            s_t = torch.randint(s_lo, s_lo + n_stand_tpl, (len(idx),), device=dev)
            is_stand = (cmd4_cur[idx, 0].abs() < 0.10) & (cmd4_cur[idx, 1].abs() < 0.10) & (cmd4_cur[idx, 2].abs() < 0.12)
            is_walk_st = (cmd4_cur[idx, 0] >= 0.35) & (cmd4_cur[idx, 0] <= 1.38) & (cmd4_cur[idx, 3] > -0.04)
            use_stand = (is_stand & (torch.rand((len(idx),), device=dev) < 0.85)) | (is_walk_st & (torch.rand((len(idx),), device=dev) < 0.35))
            out_t = torch.where(use_stand, s_t, out_t)
        if n_run_tpl > 0:
            is_run = (cmd4_cur[idx, 0] >= 1.55) & (cmd4_cur[idx, 3] > -0.04) & (cmd4_cur[idx, 1].abs() < 0.25)
            use_run = is_run & (torch.rand((len(idx),), device=dev) < 0.35)
            r_t = torch.randint(n_walk_tpl, n_walk_tpl + n_run_tpl, (len(idx),), device=dev)
            out_t = torch.where(use_run, r_t, out_t)
        if n_roll_tpl > 0:
            rl_lo = n_walk_tpl + n_run_tpl + n_stand_tpl
            is_roll_w = roll_seq_tick[idx] >= 0
            use_roll = is_roll_w & (torch.rand((len(idx),), device=dev) < 0.45)
            if bool(use_roll.any()):
                rl_k = torch.randint(0, n_roll_tpl, (len(idx),), device=dev)
                out_t = torch.where(use_roll, rl_lo + rl_k, out_t)
                w_idx = idx[use_roll]
                k_sel = rl_k[use_roll]
                roll_seq_tick[w_idx] = roll_tpl_ticks_t[k_sel]
                roll_did_tuck[w_idx] = roll_tpl_tucked_t[k_sel]
                cmd4_cur[w_idx] = torch.tensor([1.80, 0.0, 0.0, -0.23], device=dev, dtype=torch.float32)
                cmd4_tgt[w_idx] = cmd4_cur[w_idx]
                roll_grace_buf[w_idx] = True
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
    _q_sym_st0, _ = build_symmetric_stand_qpos(model, q_maps, floor_z=floor_z_init)
    q_sym_indep_t = torch.from_numpy(_q_sym_st0[struct.indep_qpos_idx].astype(np.float32)).to(dev)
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
    support_tr = StanceSupportTracker(nworld=n, floor_z=floor_z, device=dev)
    g_idx = natural_gait_indices(struct, helper, body_id)
    _jidx = {nm: i for i, nm in enumerate(struct.indep_names)}
    i_hip_r, i_knee_r, i_ank_r = _jidx['hip_flexion_r'], _jidx['knee_angle_r'], _jidx['ankle_angle_r']
    i_hip_l, i_knee_l, i_ank_l = _jidx['hip_flexion_l'], _jidx['knee_angle_l'], _jidx['ankle_angle_l']
    i_l5_fe, i_t12_fe = _jidx['L5_S1_FE'], _jidx['T12_L1_FE']
    i_t1_fe = _jidx.get('T1_head_neck_FE', -1)
    i_t1_ar = _jidx.get('T1_head_neck_AR', -1)
    qadr_t1_fe = int(model.jnt_qposadr[model.joint('T1_head_neck_FE').id])
    foot_bids_s13 = [body_id['calcn_r'], body_id['toes_r'], body_id['calcn_l'], body_id['toes_l']]
    hand_bids_s13 = [body_id['hand_r'], body_id['hand_l']]
    sh_r_bid_s13 = body_id.get('humerus_r', body_id['thoracic1'])
    sh_l_bid_s13 = body_id.get('humerus_l', body_id['thoracic1'])
    leg_r_np_s13, leg_l_np_s13 = get_leg_actuator_indices(model)
    leg_r_t_s13 = torch.from_numpy(leg_r_np_s13).to(dev)
    leg_l_t_s13 = torch.from_numpy(leg_l_np_s13).to(dev)
    cx_mem_s13 = CentralComplexHazardMemoryGPU(n, dev)
    prev_fpos_s13 = torch.zeros((n, 4, 3), device=dev, dtype=torch.float32)
    prev_fvel_s13 = torch.zeros((n, 4, 3), device=dev, dtype=torch.float32)
    prev_yaw_s13 = torch.zeros((n,), device=dev, dtype=torch.float32)

    def _extra_sensory_live(is_roll_or_down=None, swatter_xy_alert=None, update_state: bool = True):
        """Return `(n, extra_obs_dim)` live look-down heightmap + gaze + optional Stage 13 tactile/Golgi + CX memory."""
        if int(a.extra_obs_dim) <= 0:
            return None, None, None
        head_pitch = qpos_live[:, qadr_t1_fe].float()
        if arena_curr is not None:
            t24 = arena_curr.sample_lookdown_heightmap_gpu(wp, wd, qpos_live, support_tr.support_z, head_pitch)
            g4 = arena_curr.sample_gaze_cue_gpu(
                qpos_live, support_tr.support_z, t24,
                is_roll_or_down=is_roll_or_down,
                swatter_xy_alert=swatter_xy_alert,
            )
        else:
            t24 = torch.zeros((n, TERRAIN_SCAN_DIM), device=dev, dtype=torch.float32)
            g4 = torch.zeros((n, GAZE_DIM), device=dev, dtype=torch.float32)
            g4[:, 0] = -0.05
            if is_roll_or_down is not None:
                g4[:, 0] = torch.where(is_roll_or_down, torch.full_like(g4[:, 0], -0.40), g4[:, 0])
        if int(a.extra_obs_dim) >= EXTRA_SENSORY_DIM_S13:
            qw_s = qpos_live[:, 3].float(); qx_s = qpos_live[:, 4].float()
            qy_s = qpos_live[:, 5].float(); qz_s = qpos_live[:, 6].float()
            ch_s = 1.0 - 2.0 * (qy_s * qy_s + qz_s * qz_s)
            sh_s = 2.0 * (qx_s * qy_s + qw_s * qz_s)
            hn_s = torch.hypot(ch_s, sh_s).clamp_min(1e-6)
            ch_s = ch_s / hn_s; sh_s = sh_s / hn_s
            cur_fp = xpos_live[:, foot_bids_s13, :].float()
            tac16 = sample_tactile_and_golgi_gpu(
                wp, wd, ch_s, sh_s, foot_bids_s13, hand_bids_s13, leg_r_t_s13, leg_l_t_s13,
                support_tr.support_z, prev_foot_pos=prev_fpos_s13, prev_foot_vel=prev_fvel_s13,
            )
            if update_state:
                cur_fv = (cur_fp - prev_fpos_s13) * 50.0
                prev_fpos_s13.copy_(cur_fp); prev_fvel_s13.copy_(cur_fv)
                cur_yw = torch.atan2(sh_s, ch_s)
                dyw = torch.atan2(torch.sin(cur_yw - prev_yaw_s13), torch.cos(cur_yw - prev_yaw_s13))
                prev_yaw_s13.copy_(cur_yw)
                mem4 = cx_mem_s13.step(t24, tac16, dyaw=dyw)
            else:
                mem4 = cx_mem_s13.state.clone()
            ext = torch.cat((t24, g4, tac16, mem4), dim=-1)[:, :int(a.extra_obs_dim)]
        else:
            ext = torch.cat((t24, g4), dim=-1)[:, :int(a.extra_obs_dim)]
        return ext, t24, g4

    def _obs_eff(obs164_t: torch.Tensor, is_roll_or_down=None, swatter_xy_alert=None, update_state: bool = True):
        if int(a.extra_obs_dim) <= 0:
            return obs164_t, None, None
        ext, t24, g4 = _extra_sensory_live(is_roll_or_down=is_roll_or_down, swatter_xy_alert=swatter_xy_alert, update_state=update_state)
        return torch.cat((obs164_t, ext), dim=-1), t24, g4
    sym_tracker = NaturalGaitSymTracker(n, dev)

    prev_toes_r = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    prev_toes_l = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    a_filt = torch.zeros((n, ACT_DIM), device=dev, dtype=torch.float32)
    wy_ema = torch.zeros((n,), device=dev, dtype=torch.float32)
    vf_ema = torch.full((n,), 1.0, device=dev, dtype=torch.float32)
    vl_ema = torch.zeros((n,), device=dev, dtype=torch.float32)
    r_ss_ema = torch.full((n,), 0.38, device=dev, dtype=torch.float32)
    l_ss_ema = torch.full((n,), 0.38, device=dev, dtype=torch.float32)
    r_acc_ema = torch.zeros((n,), device=dev, dtype=torch.float32)
    l_acc_ema = torch.zeros((n,), device=dev, dtype=torch.float32)
    prev_vf_live = torch.full((n,), 1.0, device=dev, dtype=torch.float32)
    flight_ema = torch.zeros((n,), device=dev, dtype=torch.float32)
    dbl_st_ema = torch.full((n,), 0.25, device=dev, dtype=torch.float32)
    r_heel28_ema = torch.full((n,), 0.38, device=dev, dtype=torch.float32)
    l_heel28_ema = torch.full((n,), 0.38, device=dev, dtype=torch.float32)
    pz_pk_run = torch.full((n,), 0.92, device=dev, dtype=torch.float32)
    sh_twist_max = torch.zeros((n,), device=dev, dtype=torch.float32)
    sh_twist_min = torch.zeros((n,), device=dev, dtype=torch.float32)
    r_air_t = torch.zeros((n,), device=dev, dtype=torch.float32)
    l_air_t = torch.zeros((n,), device=dev, dtype=torch.float32)
    r_st_t = torch.zeros((n,), device=dev, dtype=torch.float32)
    l_st_t = torch.zeros((n,), device=dev, dtype=torch.float32)
    prev_r_st = torch.ones((n,), device=dev, dtype=torch.bool)
    prev_l_st = torch.ones((n,), device=dev, dtype=torch.bool)
    r_last_air = torch.full((n,), 0.44, device=dev, dtype=torch.float32)
    l_last_air = torch.full((n,), 0.44, device=dev, dtype=torch.float32)
    r_td_stride = torch.full((n,), 0.62, device=dev, dtype=torch.float32)
    l_td_stride = torch.full((n,), 0.62, device=dev, dtype=torch.float32)
    shp_r_max = torch.full((n,), 15.0, device=dev, dtype=torch.float32)
    shp_r_min = torch.full((n,), -15.0, device=dev, dtype=torch.float32)
    shp_l_max = torch.full((n,), 15.0, device=dev, dtype=torch.float32)
    shp_l_min = torch.full((n,), -15.0, device=dev, dtype=torch.float32)
    com_l_frac_ema = torch.full((n,), 0.50, device=dev, dtype=torch.float32)
    com_lat_mean_ema = torch.zeros((n,), device=dev, dtype=torch.float32)
    pz_r_ema = torch.full((n,), 0.92, device=dev, dtype=torch.float32)
    pz_l_ema = torch.full((n,), 0.92, device=dev, dtype=torch.float32)
    last_r_td_tick = torch.zeros((n,), device=dev, dtype=torch.float32)
    last_l_td_tick = torch.zeros((n,), device=dev, dtype=torch.float32)
    dt_rl_ema = torch.full((n,), 0.52, device=dev, dtype=torch.float32)
    dt_lr_ema = torch.full((n,), 0.52, device=dev, dtype=torch.float32)
    r_last_st_dur = torch.full((n,), 0.62, device=dev, dtype=torch.float32)
    l_last_st_dur = torch.full((n,), 0.62, device=dev, dtype=torch.float32)
    hip_r_max = torch.full((n,), 0.55, device=dev, dtype=torch.float32)
    hip_l_max = torch.full((n,), 0.55, device=dev, dtype=torch.float32)
    sh_abd_r_max = torch.full((n,), 20.0, device=dev, dtype=torch.float32)
    sh_abd_r_min = torch.full((n,), 15.0, device=dev, dtype=torch.float32)
    sh_abd_l_max = torch.full((n,), 20.0, device=dev, dtype=torch.float32)
    sh_abd_l_min = torch.full((n,), 15.0, device=dev, dtype=torch.float32)
    hr_out_max = torch.full((n,), 0.25, device=dev, dtype=torch.float32)
    hr_out_min = torch.full((n,), 0.20, device=dev, dtype=torch.float32)
    hl_out_max = torch.full((n,), 0.25, device=dev, dtype=torch.float32)
    hl_out_min = torch.full((n,), 0.20, device=dev, dtype=torch.float32)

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
        a_filt[idx] = qdes_to_actions(qpos_live[idx][:, indep_q_t].float(), q_def_t, pos_span_t, neg_span_t)
        prev_toes_r[idx] = xpos_live[idx, tr_id]
        prev_toes_l[idx] = xpos_live[idx, tl_id]
        support_tr.reset(idx)
        kin_r = compute_heading_rel_kinematics(xpos_live, qpos_live, backend.observation, floor_z, g_idx)
        sym_tracker.reset(idx, kin_r)
        wy_ema[idx] = 0.0
        vf_ema[idx] = 1.0
        vl_ema[idx] = 0.0
        r_ss_ema[idx] = 0.38
        l_ss_ema[idx] = 0.38
        r_acc_ema[idx] = 0.0
        l_acc_ema[idx] = 0.0
        prev_vf_live[idx] = 1.0
        flight_ema[idx] = 0.0
        dbl_st_ema[idx] = 0.25
        r_heel28_ema[idx] = 0.38
        l_heel28_ema[idx] = 0.38
        pz_pk_run[idx] = 0.92
        hum_d_r = xpos_live[idx, g_idx['hum_r_id']] - xpos_live[idx, g_idx['hum_l_id']]
        sh_tw_r = kin_r['c_h'][idx] * hum_d_r[:, 0] + kin_r['s_h'][idx] * hum_d_r[:, 1]
        sh_twist_max[idx] = sh_tw_r
        sh_twist_min[idx] = sh_tw_r
        r_air_t[idx] = 0.0
        l_air_t[idx] = 0.0
        r_st_t[idx] = 0.0
        l_st_t[idx] = 0.0
        prev_r_st[idx] = (torch.minimum(kin_r['hr_toe'], kin_r['hc_r'])[idx] < 0.038)
        prev_l_st[idx] = (torch.minimum(kin_r['hl_toe'], kin_r['hc_l'])[idx] < 0.038)
        r_last_air[idx] = 0.44
        l_last_air[idx] = 0.44
        r_td_stride[idx] = 0.62
        l_td_stride[idx] = 0.62
        shp_r_max[idx] = kin_r['sh_pitch_r'][idx]
        shp_r_min[idx] = kin_r['sh_pitch_r'][idx]
        shp_l_max[idx] = kin_r['sh_pitch_l'][idx]
        shp_l_min[idx] = kin_r['sh_pitch_l'][idx]
        com_l_frac_ema[idx] = 0.50
        com_lat_mean_ema[idx] = 0.0
        pz_r_ema[idx] = 0.92
        pz_l_ema[idx] = 0.92
        getup_prev_pz[idx] = xpos_live[idx, g_idx['pelv_id'], 2] - floor_z
        getup_recov_streak[idx] = 0
        if a.getup_specialist:
            if tpl_assist_N is not None:
                f_w = torch.where(world_fallen_local[idx] >= 0, tpl_assist_N[world_fallen_local[idx].clamp_min(0)], torch.zeros((len(idx),), device=dev))
                lo_w = torch.where(f_w <= 100.0, torch.zeros_like(f_w), torch.full_like(f_w, 0.75))
                world_assist_scale[idx] = lo_w + (1.0 - lo_w) * torch.rand((len(idx),), device=dev)
            elif fam_assist_N is not None:
                f_w_g = fam_assist_N[world_fam_gt[idx]]
                lo_w_g = torch.where(f_w_g > 0.1, ((f_w_g - 80.0) / f_w_g.clamp_min(1.0)).clamp(0.0, 1.0), torch.zeros_like(f_w_g))
                world_assist_scale[idx] = lo_w_g + (1.0 - lo_w_g) * torch.rand((len(idx),), device=dev)
            elif disc_assist_N is not None:
                world_assist_scale[idx] = torch.rand((len(idx),), device=dev, dtype=torch.float32)
            else:
                f_cur_g = max(1.0, float(getup_assist_ref[0]))
                lo_sc = max(0.0, (f_cur_g - 80.0) / f_cur_g) if getup_assist_ref[0] > 0.1 else 0.0
                world_assist_scale[idx] = torch.empty((len(idx),), device=dev, dtype=torch.float32).uniform_(lo_sc, 1.0)
        elif a.roll_specialist:
            f_r_cur = float(roll_assist_N[0])
            lo_r_sc = max(0.0, (f_r_cur - 80.0) / max(1.0, f_r_cur)) if f_r_cur > 0.1 else 0.0
            world_assist_scale[idx] = torch.empty((len(idx),), device=dev, dtype=torch.float32).uniform_(lo_r_sc, 1.0)
        last_r_td_tick[idx] = 0.0
        last_l_td_tick[idx] = 0.0
        dt_rl_ema[idx] = 0.52
        dt_lr_ema[idx] = 0.52
        r_last_st_dur[idx] = 0.62
        l_last_st_dur[idx] = 0.62
        q_i_r = qpos_live[idx][:, indep_q_t].float()
        hip_r_max[idx] = q_i_r[:, i_hip_r]
        hip_l_max[idx] = q_i_r[:, i_hip_l]
        sh_abd_r_max[idx] = kin_r['sh_abd_r'][idx]
        sh_abd_r_min[idx] = kin_r['sh_abd_r'][idx]
        sh_abd_l_max[idx] = kin_r['sh_abd_l'][idx]
        sh_abd_l_min[idx] = kin_r['sh_abd_l'][idx]
        pel_r0 = xpos_live[idx, g_idx['pelv_id']]
        hr_r0 = xpos_live[idx, g_idx['hr_id']] - pel_r0
        hl_r0 = xpos_live[idx, g_idx['hl_id']] - pel_r0
        hr_lat0 = (-(-kin_r['s_h'][idx] * hr_r0[:, 0] + kin_r['c_h'][idx] * hr_r0[:, 1]))
        hl_lat0 = (-kin_r['s_h'][idx] * hl_r0[:, 0] + kin_r['c_h'][idx] * hl_r0[:, 1])
        hr_out_max[idx] = hr_lat0
        hr_out_min[idx] = hr_lat0
        hl_out_max[idx] = hl_lat0
        hl_out_min[idx] = hl_lat0
        roll_passed_bar[idx] = False
        roll_ever_cleared[idx] = False
        roll_bar_xy[idx] = 0.0
        prev_bar_dx[idx] = 3.00
        roll_ep_min_dx[idx] = 3.00
        cx_mem_s13.reset(idx)
        prev_fpos_s13[idx] = xpos_live[idx][:, foot_bids_s13, :].float()
        prev_fvel_s13[idx] = 0.0
        if arena_curr is not None:
            if a.getup_specialist and a.arena_curriculum and not is_eval_mode[0]:
                sp_z_gt = arena_curr.configure_uneven_getup(wp, mjw, wm, wd, idx, rng)
                support_tr.reset(idx, init_z=sp_z_gt)
            elif a.roll_specialist and not is_eval_mode[0]:
                upr_rl = idx[roll_seq_tick[idx] < 0]
                rsi_rl = idx[roll_seq_tick[idx] >= 0]
                if len(rsi_rl):
                    arena_curr.configure_worlds(wp, mjw, wm, wd, rsi_rl, torch.zeros((len(rsi_rl),), device=dev, dtype=torch.int64), rng)
                if len(upr_rl):
                    bar_info = arena_curr.configure_double_bar_roll(wp, mjw, wm, wd, upr_rl, dist_ahead=float(rng.uniform(2.60, 3.40)), bar_bottom_z=float(roll_bar_up_z[0]), lower_bar_top_z=float(roll_bar_lo_z[0]), with_corridor_walls=True)
                    if bar_info is not None:
                        roll_bar_xy[upr_rl] = bar_info
            elif is_eval_mode[0] and eval_roll_mask_ref[0] is not None:
                ev_r_loc = idx[eval_roll_mask_ref[0][idx]]
                ev_non_r = idx[~eval_roll_mask_ref[0][idx]]
                if len(ev_non_r):
                    arena_curr.configure_worlds(wp, mjw, wm, wd, ev_non_r, torch.zeros((len(ev_non_r),), device=dev, dtype=torch.int64), rng)
                if len(ev_r_loc):
                    bar_info = arena_curr.configure_double_bar_roll(wp, mjw, wm, wd, ev_r_loc, dist_ahead=3.00, bar_bottom_z=1.25, lower_bar_top_z=0.32, with_corridor_walls=True)
                    if bar_info is not None:
                        roll_bar_xy[ev_r_loc] = bar_info
            elif use_terrain_curr:
                if is_eval_mode[0]:
                    kinds = torch.zeros((len(idx),), device=dev, dtype=torch.int64)
                else:
                    p_ar = float(a.arena_prob)
                    r_ar = rng.random(len(idx))
                    if a.step_over_specialist:
                        # Stage 12 step-over specialist: 45% stairs, 30% unavoidable curbs/rollers, 15% curved hills, 10% flat
                        kinds_np = np.where(
                            r_ar < 0.45 * p_ar, 1,
                            np.where(r_ar < 0.75 * p_ar, 2, np.where(r_ar < 0.90 * p_ar, 5, 0)),
                        )
                    else:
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
                    ar_mask = kinds > 0
                    if bool(ar_mask.any()) and not resample_cmd:
                        ar_idx = idx[ar_mask]
                        ar_k = kinds[ar_mask]
                        is_rgh = (ar_k == 3) | (ar_k == 4)
                        is_stp = (ar_k == 1) | (ar_k == 2)
                        is_hill = (ar_k == 5)
                        is_desc = (ar_k == 6)
                        # 3-tier careful/casual/reckless speed urgency across non-flat terrain
                        tier_u = rng.choice([0.62, 0.95, 1.38], size=len(ar_idx), p=[0.35, 0.45, 0.20]).astype(np.float32)
                        vf_tier = torch.from_numpy(tier_u).to(dev)
                        vf_ar = torch.where(
                            is_desc,
                            torch.from_numpy(rng.uniform(0.56, 0.78, size=len(ar_idx)).astype(np.float32)).to(dev),
                            torch.where(is_rgh, torch.from_numpy(rng.uniform(0.66, 0.92, size=len(ar_idx)).astype(np.float32)).to(dev), torch.where(is_hill, vf_tier.clamp(0.75, 1.45), vf_tier.clamp(0.62, 1.15))),
                        )
                        # Stage 15: Confident step-over (+0.054) on rough+mine fields instead of micro-step crouch!
                        hc_ar = torch.where(
                            is_desc,
                            torch.full_like(vf_ar, -0.095),
                            torch.where(is_stp | is_rgh, torch.full_like(vf_ar, 0.054), torch.zeros_like(vf_ar)),
                        )
                        # Stage 14: train (step_over / rough / hill) x (turn + strafe) on 45% of arena worlds!
                        comb_m = torch.from_numpy((rng.random(len(ar_idx)) < 0.45)).to(dev) & (~is_desc)
                        vl_ar = torch.where(comb_m, torch.from_numpy(rng.uniform(-0.32, 0.32, size=len(ar_idx)).astype(np.float32)).to(dev), torch.zeros_like(vf_ar))
                        yr_ar = torch.where(comb_m, torch.from_numpy(rng.uniform(-0.78, 0.78, size=len(ar_idx)).astype(np.float32)).to(dev), torch.zeros_like(vf_ar))
                        cmd4_tgt[ar_idx] = torch.stack((vf_ar, vl_ar, yr_ar, hc_ar), dim=-1)
                        cmd4_cur[ar_idx] = cmd4_tgt[ar_idx]
                arena_curr.configure_worlds(wp, mjw, wm, wd, idx, kinds, rng)
                support_tr.reset(idx, init_z=arena_curr.spawn_surface_z[idx])
        if resample_cmd:
            new_c = _sample_curr(len(idx))
            if use_terrain_curr and not is_eval_mode[0]:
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
                        is_rgh | is_desc,
                        torch.from_numpy(rng.uniform(0.56, 0.82, size=n_ar).astype(np.float32)).to(dev),
                        torch.where(is_hill, vf_tier.clamp(0.75, 1.45), vf_tier.clamp(0.62, 1.15)),
                    )
                    hc_ar = torch.where(
                        is_rgh,
                        torch.full_like(vf_ar, -0.095),
                        torch.where(is_stp, torch.full_like(vf_ar, 0.054), torch.where(is_desc, torch.full_like(vf_ar, -0.055), torch.zeros_like(vf_ar))),
                    )
                    new_c[ar_mask] = torch.stack((vf_ar, torch.zeros_like(vf_ar), torch.zeros_like(vf_ar), hc_ar), dim=-1)
            _init_cmd_rows(idx, new_c, snap_all=True)
            cmd_switch_ticks[idx] = torch.from_numpy(rng.integers(140, 240, size=len(idx))).to(dev)

    getup_eval_enabled = bool(n_fallen_tpl > 0 and (a.getup_specialist or (a.fuse_getup_ckpt is not None and a.fuse_getup_ckpt.exists())))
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

    def _run_det_axis_eval(n_ticks: int | None = None, eval_start_tick: int = 60) -> dict:
        if n_ticks is None:
            n_ticks = 400 if (getup_eval_enabled or roll_enabled) else 200
        backend.horizons.fill_(max(int(a.horizon), int(n_ticks) + 10))
        if a.getup_specialist and a.getup_gravity_curriculum:
            wm_grav[0, 2] = -9.81
            wp.synchronize()
        recent_imp_sched.zero_()
        body_oh_sched.zero_()
        backend.force.zero_()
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
                cmd4_cur[i_w] = torch.tensor([1.80, 0.0, 0.0, 0.0], device=dev)
            else:
                cmd4_cur[i_w] = torch.tensor([vf, vl, yr, hc], device=dev)
            cmd4_tgt[i_w] = cmd4_cur[i_w]
            if getup_eval_enabled:
                if pname == 'getup_supine' and fallen_supine_local:
                    eval_fallen_idx[i_w] = fallen_supine_local[i_w % len(fallen_supine_local)]
                elif pname == 'getup_prone' and fallen_prone_local:
                    eval_fallen_idx[i_w] = fallen_prone_local[i_w % len(fallen_prone_local)]
                elif pname == 'getup_side' and fallen_side_local:
                    eval_fallen_idx[i_w] = fallen_side_local[i_w % len(fallen_side_local)]
            if fmag > 0.0:
                f_np = np.zeros((sched_len, 3), dtype=np.float64)
                b_list_p = ['thoracic1'] * len(f_np)
                f_np[45:52, 0] = fmag
                f_np[45:52, 1] = 0.35 * fmag
                b_list_p[45:52] = ['thoracic1'] * 7
                rimp, _, boh = _schedule_aux_v3(f_np, b_list_p)
                recent_imp_sched[i_w] = torch.from_numpy(rimp).to(dev)
                body_oh_sched[i_w] = torch.from_numpy(boh).to(dev)
                push_scheds[i_w] = torch.from_numpy(f_np).to(dev, dtype=torch.float32)
                push_bids[i_w] = torch.as_tensor([body_id[b] for b in b_list_p], device=dev, dtype=torch.int64)
            elif fmag < 0.0:
                f_np = np.zeros((sched_len, 3), dtype=np.float64)
                b_list_p = ['thoracic1'] * len(f_np)
                f_np[60:68, 0] = fmag
                b_list_p[60:68] = ['head_neck'] * 8
                rimp, _, boh = _schedule_aux_v3(f_np, b_list_p)
                recent_imp_sched[i_w] = torch.from_numpy(rimp).to(dev)
                body_oh_sched[i_w] = torch.from_numpy(boh).to(dev)
                push_scheds[i_w] = torch.from_numpy(f_np).to(dev, dtype=torch.float32)
                push_bids[i_w] = torch.as_tensor([body_id[b] for b in b_list_p], device=dev, dtype=torch.int64)
        backend.force.copy_(push_scheds)
        backend.force_body.copy_(push_bids)
        is_eval_mode[0] = True
        backend.needs_reset.fill_(True)
        raw_ev = backend.reset(all_idx)
        _reset_local(all_idx, resample_cmd=False)

        actor.eval()
        ever_fell = torch.zeros((n,), device=dev, dtype=torch.bool)
        ef_v, el_v, ey_v, eh_v = [], [], [], []
        per_prof_vf = {i: [] for i in range(n_prof)}
        per_prof_vl = {i: [] for i in range(n_prof)}
        per_prof_wy = {i: [] for i in range(n_prof)}
        per_prof_pz = {i: [] for i in range(n_prof)}
        tr_w, tl_w, hr_w, hl_w, hz_w, elb_w, shr_w, shl_w, rst_w, lst_w, rh_w, lh_w, hdf_w = [], [], [], [], [], [], [], [], [], [], [], [], []
        hlat_w, hrout_w, hlout_w, shabdr_w, shabdl_w, tw_w, jfl_w, rh28_w, lh28_w, shpr_w, shpl_w, comlat_w, pz_w, r20_w = [], [], [], [], [], [], [], [], [], [], [], [], [], []
        walk_mask = torch.as_tensor(prof_id == 2, device=dev, dtype=torch.bool)
        turn_mask = torch.as_tensor((prof_id == 6) | (prof_id == 7), device=dev, dtype=torch.bool)
        jog_mask = torch.as_tensor((prof_id == 3) | (prof_id == 4), device=dev, dtype=torch.bool)
        crouch_mask = torch.as_tensor(prof_id == prof_idx_map['crouch_walk'], device=dev, dtype=torch.bool)
        push_mask = torch.as_tensor(prof_id == push_prof_idx, device=dev, dtype=torch.bool)
        frontal_jab_mask = torch.as_tensor(prof_id == frontal_jab_prof_idx, device=dev, dtype=torch.bool) if frontal_jab_prof_idx >= 0 else torch.zeros((n,), device=dev, dtype=torch.bool)
        step_over_mask = torch.as_tensor(prof_id == step_over_prof_idx, device=dev, dtype=torch.bool) if step_over_prof_idx >= 0 else torch.zeros((n,), device=dev, dtype=torch.bool)
        stand_ev_mask = torch.as_tensor(prof_id == 0, device=dev, dtype=torch.bool)
        stand_quiet_w = []
        step_toe_w = []
        roll_mask = torch.as_tensor(prof_id == roll_prof_idx, device=dev, dtype=torch.bool) if roll_enabled else torch.zeros((n,), device=dev, dtype=torch.bool)
        getup_mask = torch.as_tensor((prof_id == getup_supine_prof_idx) | (prof_id == getup_prone_prof_idx) | (prof_id == getup_side_prof_idx), device=dev, dtype=torch.bool) if getup_eval_enabled else torch.zeros((n,), device=dev, dtype=torch.bool)
        getup_rec_ev = torch.zeros((n,), device=dev, dtype=torch.int64)
        getup_done_tk = torch.full((n,), -1, device=dev, dtype=torch.int64)
        roll_recov_ev = torch.zeros((n,), device=dev, dtype=torch.int64)
        roll_passed_bar_ev = torch.zeros((n,), device=dev, dtype=torch.bool)
        roll_min_up_ev = torch.ones((n,), device=dev, dtype=torch.float32)
        roll_min_pz_ev = torch.ones((n,), device=dev, dtype=torch.float32)
        roll_min_hz_ev = torch.full((n,), 2.0, device=dev, dtype=torch.float32)
        wy_ev = torch.zeros((n,), device=dev, dtype=torch.float32)

        with torch.no_grad():
            for tk in range(n_ticks):
                if roll_enabled:
                    has_bar_ev = (roll_bar_xy[:, 2].abs() + roll_bar_xy[:, 3].abs()) > 0.1
                    bar_dx_ev = roll_bar_xy[:, 2] * (roll_bar_xy[:, 0] - qpos_live[:, 0]) + roll_bar_xy[:, 3] * (roll_bar_xy[:, 1] - qpos_live[:, 1])
                    in_bar_dive = torch.where(has_bar_ev, (bar_dx_ev >= -0.40) & (bar_dx_ev <= 1.05), torch.full_like(roll_mask, 45 <= tk < 100))
                    past_bar_ev = torch.where(has_bar_ev, bar_dx_ev < -0.40, torch.full_like(roll_mask, tk >= 100))
                    trig_ev_m = roll_mask & in_bar_dive & (~past_bar_ev)
                    rec_ev_m = roll_mask & past_bar_ev
                    if bool(trig_ev_m.any()):
                        cmd4_cur[trig_ev_m] = torch.tensor([1.80, 0.0, 0.0, -0.23], device=dev)
                    if bool(rec_ev_m.any()):
                        cmd4_cur[rec_ev_m] = torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev)
                    roll_passed_bar_ev |= roll_mask & (~ever_fell) & torch.where(has_bar_ev, bar_dx_ev < -0.55, torch.full_like(roll_mask, tk >= 110))
                    pz_e_pre = backend.mechanics['pelvis_height']
                    up_e_pre = backend.mechanics['upright']
                    if tk >= 75:
                        ok_r_ev = past_bar_ev & (pz_e_pre >= 0.78) & (up_e_pre >= 0.84)
                        roll_recov_ev = torch.where(ok_r_ev, roll_recov_ev + 1, torch.zeros_like(roll_recov_ev))
                    roll_grace_buf.copy_(roll_mask & (in_bar_dive | past_bar_ev) & (tk < min(370, n_ticks - 25)) & (roll_recov_ev < 15))
                else:
                    roll_grace_buf.zero_()
                if getup_eval_enabled:
                    pz_g_pre = backend.mechanics['pelvis_height']
                    up_g_pre = backend.mechanics['upright']
                    ok_g_ev = (pz_g_pre >= 0.76) & (up_g_pre >= 0.82)
                    getup_rec_ev = torch.where(ok_g_ev, getup_rec_ev + 1, torch.zeros_like(getup_rec_ev))
                    newly_up = getup_mask & (getup_done_tk < 0) & (getup_rec_ev >= 15)
                    getup_done_tk = torch.where(newly_up, torch.full_like(getup_done_tk, tk), getup_done_tk)
                    roll_grace_buf.logical_or_(getup_mask & (tk < n_ticks - 20) & (getup_rec_ev < 15))
                obs164, _, _ = compute_axis_obs(
                    _raw2314(_adj_raw(raw_ev)), qpos_live, qvel_live, indep_q_t, indep_d_t,
                    q_def_t, half_rng_t, _fc4(), a_filt, cmd4_cur,
                )
                obs_ev_in, _, _ = _obs_eff(obs164, is_roll_or_down=(roll_grace_buf | (backend.mechanics['pelvis_height'] < 0.50)))
                ac = actor.mean_only(obs_norm(obs_ev_in)).clamp(-1.0, 1.0)
                a_filt.copy_((1.0 - a.alpha_smooth) * a_filt + a.alpha_smooth * ac)
                qd = actions_to_qdes(a_filt, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                jm = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                act700 = mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm, qd)
                obs_nx, _, term_e, trunc_e = backend.step(act700)
                support_tr.update(xpos_live[:, pel_bid, 2], _foot_z4(), floor_z=floor_z)
                ever_fell |= term_e
                ok_m = (~ever_fell) & (~term_e)
                wy_ev.lerp_(obs_nx[:, 91], 0.15)
                if roll_enabled:
                    rm_ok = ok_m & roll_mask & (tk >= 45)
                    roll_min_up_ev = torch.where(rm_ok, torch.minimum(roll_min_up_ev, backend.mechanics['upright']), roll_min_up_ev)
                    roll_min_pz_ev = torch.where(rm_ok, torch.minimum(roll_min_pz_ev, backend.mechanics['pelvis_height']), roll_min_pz_ev)
                    roll_min_hz_ev = torch.where(rm_ok, torch.minimum(roll_min_hz_ev, xpos_live[:, head_id, 2]), roll_min_hz_ev)
                if tk >= eval_start_tick and bool(ok_m.any()):
                    vc = backend.mechanics['com_velocity']
                    hn = torch.hypot(obs_nx[:, 1], obs_nx[:, 3]).clamp_min(1e-6)
                    ch, sh = obs_nx[:, 1] / hn, obs_nx[:, 3] / hn
                    vf = ch * vc[:, 0] + sh * vc[:, 1]
                    vl = -sh * vc[:, 0] + ch * vc[:, 1]
                    pz = backend.mechanics['pelvis_height']
                    no_push = ok_m & (~push_mask) & (~frontal_jab_mask) & (~roll_mask) & (~(getup_mask & (tk < 180)))
                    if bool(no_push.any()):
                        ef_v.append(float((vf[no_push] - cmd4_cur[no_push, 0]).abs().mean()))
                        el_v.append(float((vl[no_push] - cmd4_cur[no_push, 1]).abs().mean()))
                        ey_v.append(float((wy_ev[no_push] - cmd4_cur[no_push, 2]).abs().mean()))
                        eh_v.append(float((pz[no_push] - (NOMINAL_PELVIS_Z + cmd4_cur[no_push, 3])).abs().mean()))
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
                    tr_w.append(kin_ev['tr_fwd'].clone())
                    tl_w.append(kin_ev['tl_fwd'].clone())
                    hr_w.append(kin_ev['hr_fwd'].clone())
                    hl_w.append(kin_ev['hl_fwd'].clone())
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
        if hr_w and hl_w and bool(walk_surv_m.any()):
            hr_wt = torch.stack(hr_w, dim=0)[:, walk_surv_m]
            hl_wt = torch.stack(hl_w, dim=0)[:, walk_surv_m]
            det_walk_hand_fwd = round(float((0.5 * (hr_wt + hl_wt)).mean().item()), 3)
            det_walk_hand_min_fwd = round(float((0.5 * (hr_wt.min(0).values + hl_wt.min(0).values)).mean().item()), 3)
        else:
            det_walk_hand_fwd = 0.0
            det_walk_hand_min_fwd = 0.0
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
            gm_jog = summarize_det_gait_metrics(
                tr_w, tl_w, hr_w, hl_w, hz_w, elb_w, jog_surv_m,
                sh_r_hist_l=shr_w, sh_l_hist_l=shl_w,
                r_st_hist_l=rst_w, l_st_hist_l=lst_w,
                r_heel_hist_l=rh_w, l_heel_hist_l=lh_w,
            )
            det_jog_arm_corr = float(gm_jog['det_arm_corr'])
        else:
            det_jog_sh_pitch_min = 0.0
            det_jog_arm_corr = 0.0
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
        det_roll_surv = round(float((~ever_fell)[roll_mask].float().mean().item()), 3) if (roll_enabled and bool(roll_mask.any())) else None
        det_roll_min_up = round(float(roll_min_up_ev[roll_mask & (~ever_fell)].mean().item()), 3) if (roll_enabled and bool((roll_mask & (~ever_fell)).any())) else None
        det_roll_min_hz = round(float(roll_min_hz_ev[roll_mask & (~ever_fell)].mean().item()), 3) if (roll_enabled and bool((roll_mask & (~ever_fell)).any())) else None
        roll_clean_m = roll_mask & (~ever_fell) & ((roll_min_up_ev < 0.55) | ((roll_min_pz_ev < 0.68) & (roll_min_hz_ev < 1.18)))
        roll_clear_m = roll_mask & (~ever_fell) & roll_passed_bar_ev & (backend.mechanics['pelvis_height'] >= 0.76) & (backend.mechanics['upright'] >= 0.82)
        det_roll_clean = round(float(roll_clean_m[roll_mask].float().mean().item()), 3) if (roll_enabled and bool(roll_mask.any())) else None
        det_roll_clear = round(float(roll_clear_m[roll_mask].float().mean().item()), 3) if (roll_enabled and bool(roll_mask.any())) else None
        getup_ok_m = getup_mask & (~ever_fell) & (getup_done_tk >= 0)
        det_getup_rate = round(float(getup_ok_m[getup_mask].float().mean().item()), 3) if (getup_eval_enabled and bool(getup_mask.any())) else None
        det_getup_time_s = round(float((getup_done_tk[getup_ok_m].float() * 0.02).mean().item()), 3) if (getup_eval_enabled and bool(getup_ok_m.any())) else None
        gs_m = torch.as_tensor(prof_id == getup_supine_prof_idx, device=dev, dtype=torch.bool) if getup_eval_enabled else torch.zeros((n,), device=dev, dtype=torch.bool)
        gp_m = torch.as_tensor(prof_id == getup_prone_prof_idx, device=dev, dtype=torch.bool) if getup_eval_enabled else torch.zeros((n,), device=dev, dtype=torch.bool)
        gsd_m = torch.as_tensor(prof_id == getup_side_prof_idx, device=dev, dtype=torch.bool) if getup_eval_enabled else torch.zeros((n,), device=dev, dtype=torch.bool)
        det_getup_supine = round(float((getup_ok_m[gs_m]).float().mean().item()), 3) if (getup_eval_enabled and bool(gs_m.any())) else None
        det_getup_prone = round(float((getup_ok_m[gp_m]).float().mean().item()), 3) if (getup_eval_enabled and bool(gp_m.any())) else None
        det_getup_side = round(float((getup_ok_m[gsd_m]).float().mean().item()), 3) if (getup_eval_enabled and bool(gsd_m.any())) else None
        det_walk_r20 = round(float(torch.stack(r20_w, dim=0)[:, walk_surv_m].mean().item()), 3) if (r20_w and bool(walk_surv_m.any())) else 0.0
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
        det_walk_sh_elv = round(0.5 * (gm['det_sh_r'] + gm['det_sh_l']), 3)
        det_surv = round(float((~ever_fell).float().mean()), 4)
        det_jog_surv = round(float((~ever_fell)[jog_mask].float().mean().item()), 4) if bool(jog_mask.any()) else 0.0
        det_push_surv = round(float((~ever_fell)[push_mask].float().mean()), 4) if bool(push_mask.any()) else 0.0
        det_frontal_jab_surv = round(float((~ever_fell)[frontal_jab_mask].float().mean()), 4) if bool(frontal_jab_mask.any()) else 1.0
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
        det_crouch_vl = per_profile.get('crouch_walk', {}).get('meas', {}).get('vl')
        crouch_err = abs(float(crouch_pz_val) - 0.76) if crouch_pz_val is not None else 0.20
        det_jog_vf = round(float(per_profile.get('jog', {}).get('meas', {}).get('vf') or 0.0), 3)
        det_stand_vf = round(float(per_profile.get('stand', {}).get('meas', {}).get('vf') or 0.0), 3)
        stand_surv_m = (~ever_fell) & stand_ev_mask
        det_stand_quiet_frac = round(float(torch.stack(stand_quiet_w, dim=0)[:, stand_surv_m].float().mean().item()), 3) if (stand_quiet_w and bool(stand_surv_m.any())) else 0.0
        det_norm_walk_vf = float(per_profile.get('normal_walk', {}).get('meas', {}).get('vf') or 0.0)
        det_norm_walk_yr = float(per_profile.get('normal_walk', {}).get('meas', {}).get('yr') or 0.0)
        det_turn_l_yr = float(per_profile.get('turn_left', {}).get('meas', {}).get('yr') or 0.0)
        det_turn_r_yr = float(per_profile.get('turn_right', {}).get('meas', {}).get('yr') or 0.0)
        det_turn_l_s = float(per_profile.get('turn_left', {}).get('surv') or 0.0)
        det_turn_r_s = float(per_profile.get('turn_right', {}).get('surv') or 0.0)
        det_strafe_l_s = float(per_profile.get('strafe_left', {}).get('surv') or 0.0)
        det_strafe_r_s = float(per_profile.get('strafe_right', {}).get('surv') or 0.0)
        roll_score_term = (
            12.0 * (det_roll_clear or 0.0)
            + 6.0 * (det_roll_clean or 0.0)
            + 3.0 * (1.0 - max(0.0, float(det_roll_min_up or 1.0)))
            - 6.0 * max(0.0, float(det_roll_min_hz or 1.6) - 1.15)
        ) if roll_enabled else 0.0
        score = round(
            det_surv + 0.35 * det_push_surv
            + 6.0 * det_frontal_jab_surv - 10.0 * max(0.0, 0.85 - det_frontal_jab_surv)
            + 4.0 * min(det_turn_l_s, det_turn_r_s)
            + 5.0 * min(det_strafe_l_s, det_strafe_r_s) - 8.0 * max(0.0, 0.90 - min(det_strafe_l_s, det_strafe_r_s))
            - 0.8 * err_fwd - 1.2 * err_lat - 1.2 * err_yaw - 5.0 * err_h - 6.0 * crouch_err
            - 5.0 * abs(det_norm_walk_vf - 1.05) - 4.0 * abs(det_norm_walk_yr)
            - 6.0 * abs(det_turn_l_yr - 0.85) - 6.0 * abs(det_turn_r_yr + 0.85)
            - 4.0 * max(0.0, 0.85 - det_crouch_surv)
            - 4.0 * abs(float(det_crouch_vl or 0.0))
            - 4.0 * abs(gm['det_stride_T'] - 1.06) * (1.0 if gm['det_stride_T'] > 0.1 else 0.0)
            - 9.0 * max(0.0, 0.94 - gm['det_stride_T'])
            + 10.0 * min(det_walk_foot_fwd_max, 0.34) - 16.0 * max(0.0, 0.25 - det_walk_foot_fwd_max)
            - 4.0 * abs(det_walk_turn_stride_T - 1.05) * (1.0 if det_walk_turn_stride_T > 0.1 else 0.0)
            - 8.0 * max(0.0, 0.85 - det_walk_turn_stride_T)
            - 3.5 * gm['det_st_asym'] - 2.5 * gm['det_heel_asym']
            - 5.0 * abs(det_walk_hdf + 0.042) - 14.0 * max(0.0, det_walk_hdf + 0.028) - 8.0 * max(0.0, -0.075 - det_walk_r20)
            - 10.0 * bm['det_walk_st_asym_pw'] - 12.0 * bm['det_walk_ss_asym']
            - 18.0 * bm['det_walk_com_asym_pw'] - 4.0 * abs(bm['det_walk_com_frac_l'] - 0.50)
            - 25.0 * bm['det_walk_step_dt_asym'] - 100.0 * bm['det_walk_pz_lr_diff']
            + 4.0 * min(det_walk_heel28_min, 0.40) - 6.0 * max(0.0, 0.25 - det_walk_heel28_min)
            - 16.0 * max(0.0, det_walk_hand_lat - 0.28) - 18.0 * max(0.0, det_walk_hand_lat_p95 - 0.30)
            - 0.30 * max(0.0, det_walk_arm_abd_span - 13.0) + 1.5 * gm['det_arm_corr']
            + 0.35 * min(det_walk_sh_pitch_min, 36.0) - 0.80 * max(0.0, 25.0 - det_walk_sh_pitch_min)
            - 20.0 * max(0.0, det_walk_sh_twist - 0.19)
            - 3.0 * abs(det_stand_vf) + 4.0 * det_stand_quiet_frac
            - 6.0 * max(0.0, det_walk_hand_fwd - 0.05) - 6.0 * max(0.0, det_jog_hand_fwd - 0.08)
            + 2.5 * min(gm['det_hand_diff_amp'], 0.65) + 5.0 * min(det_jog_hand_amp, 0.55)
            + 0.35 * min(det_jog_sh_pitch_min, 50.0) - 0.50 * max(0.0, 36.0 - det_jog_sh_pitch_min)
            + 3.0 * min(det_walk_sh_twist, 0.16) + 16.0 * min(det_jog_flight, 0.24)
            + 2.0 * min(det_jog_elb, 1.55) - 10.0 * max(0.0, det_jog_hand_lat - 0.26)
            + 12.0 * min(det_step_over_toe_z, 0.22) - 25.0 * max(0.0, 0.17 - det_step_over_toe_z) - 4.0 * max(0.0, 0.90 - det_step_over_surv)
            - 2.5 * abs(det_jog_vf - 1.80) + roll_score_term,
            4,
        )
        # Restore random training schedules
        for wi in range(n):
            eval_fallen_idx[wi] = -1
        eval_roll_mask_ref[0] = None
        roll_grace_buf.zero_()
        roll_did_tuck.zero_()
        is_eval_mode[0] = False
        new_c = _sample_curr(n)
        _init_cmd_rows(all_idx, new_c, snap_all=True)
        cmd_switch_ticks.copy_(torch.from_numpy(rng.integers(140, 240, size=n)).to(dev))
        f_tr, b_tr = zip(*[make_sched(i) for i in range(n)])
        backend.force.copy_(torch.stack(f_tr))
        backend.force_body.copy_(torch.stack(b_tr))
        backend.needs_reset.fill_(True)
        backend.horizons.fill_(int(a.horizon))
        if (a.getup_specialist and (not a.getup_backward_chain)) or a.roll_specialist:
            backend.horizons.copy_(torch.from_numpy(rng.integers(64, int(a.horizon) + 1, size=n)).to(dev, dtype=torch.int64))
        if a.getup_specialist and a.getup_gravity_curriculum:
            wm_grav[0, 2] = -float(getup_g_ref[0])
            wp.synchronize()
        raw_reset = backend.reset(all_idx)
        _reset_local(all_idx, resample_cmd=False)
        return dict(
            det_surv=det_surv, det_jog_surv=det_jog_surv, det_push_surv=det_push_surv,
            det_frontal_jab_surv=det_frontal_jab_surv,
            err_fwd=err_fwd, err_lat=err_lat, err_yaw=err_yaw, err_h=err_h,
            det_crouch_surv=det_crouch_surv,
            det_crouch_pz=per_profile.get('crouch_walk', {}).get('meas', {}).get('pz'),
            det_crouch_vl=det_crouch_vl,
            det_jog_vf=det_jog_vf, det_stand_vf=det_stand_vf, det_stand_quiet_frac=det_stand_quiet_frac,
            det_walk_stride_T=gm['det_stride_T'], det_walk_turn_stride_T=det_walk_turn_stride_T,
            det_walk_foot_fwd_max=det_walk_foot_fwd_max,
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
            det_walk_hand_amp=gm['det_hand_diff_amp'], det_walk_hand_lat=det_walk_hand_lat,
            det_walk_hand_lat_p95=det_walk_hand_lat_p95, det_walk_arm_abd_span=det_walk_arm_abd_span,
            det_walk_hand_fwd=det_walk_hand_fwd, det_walk_hand_min_fwd=det_walk_hand_min_fwd,
            det_jog_hand_amp=det_jog_hand_amp, det_jog_hand_fwd=det_jog_hand_fwd,
            det_jog_sh_pitch_min=det_jog_sh_pitch_min, det_jog_arm_corr=det_jog_arm_corr,
            det_jog_elb=det_jog_elb, det_jog_hand_lat=det_jog_hand_lat,
            det_walk_sh_elv=det_walk_sh_elv, det_walk_sh_pitch_min=det_walk_sh_pitch_min,
            det_walk_sh_twist=det_walk_sh_twist,
            det_jog_flight=det_jog_flight,
            det_walk_r20=det_walk_r20,
            det_roll_surv=det_roll_surv, det_roll_min_up=det_roll_min_up,
            det_roll_min_hz=det_roll_min_hz, det_roll_clean=det_roll_clean, det_roll_clear=det_roll_clear,
            det_strafe_l_surv=round(det_strafe_l_s, 3), det_strafe_r_surv=round(det_strafe_r_s, 3),
            det_step_over_surv=det_step_over_surv, det_step_over_toe_z=det_step_over_toe_z,
            det_getup_rate=det_getup_rate, det_getup_time_s=det_getup_time_s,
            det_getup_supine=det_getup_supine, det_getup_prone=det_getup_prone, det_getup_side=det_getup_side,
            det_axis_score=score, per_profile=per_profile, raw_cur=raw_reset,
        )

    if a.fuse_jog_ckpt is not None and a.fuse_jog_ckpt.exists():
        ref_actor = copy.deepcopy(actor).eval()
        for prm in ref_actor.parameters():
            prm.requires_grad_(False)
        ck_jog = torch.load(a.fuse_jog_ckpt, map_location='cpu', weights_only=False)
        jog_actor = LatticeActor(obs_dim_eff, ACT_DIM).to(dev).eval()
        _load_net_compat(jog_actor, ck_jog['actor_state_dict'])
        if a.mirror_equivariant:
            jog_actor.set_mirror_maps(op_t, osgn_t, ap_t, asgn_t)
        for prm in jog_actor.parameters():
            prm.requires_grad_(False)
        jog_norm = RunningObsNorm(obs_dim_eff).to(dev).eval()
        if 'obs_norm_state_dict' in ck_jog:
            _load_obs_norm_compat(jog_norm, ck_jog['obs_norm_state_dict'])
        else:
            jog_norm.load_state_dict(obs_norm.state_dict())

        slow_actor = None
        slow_norm = None
        if a.fuse_slow_ckpt is not None and a.fuse_slow_ckpt.exists():
            ck_slow = torch.load(a.fuse_slow_ckpt, map_location='cpu', weights_only=False)
            slow_actor = LatticeActor(obs_dim_eff, ACT_DIM).to(dev).eval()
            _load_net_compat(slow_actor, ck_slow['actor_state_dict'])
            if a.mirror_equivariant:
                slow_actor.set_mirror_maps(op_t, osgn_t, ap_t, asgn_t)
            for prm in slow_actor.parameters():
                prm.requires_grad_(False)
            slow_norm = RunningObsNorm(obs_dim_eff).to(dev).eval()
            if 'obs_norm_state_dict' in ck_slow:
                _load_obs_norm_compat(slow_norm, ck_slow['obs_norm_state_dict'])
            else:
                slow_norm.load_state_dict(obs_norm.state_dict())

        step_over_actor = None
        step_over_norm = None
        if a.fuse_step_over_ckpt is not None and a.fuse_step_over_ckpt.exists():
            ck_so = torch.load(a.fuse_step_over_ckpt, map_location='cpu', weights_only=False)
            step_over_actor = LatticeActor(obs_dim_eff, ACT_DIM).to(dev).eval()
            _load_net_compat(step_over_actor, ck_so['actor_state_dict'])
            if a.mirror_equivariant:
                step_over_actor.set_mirror_maps(op_t, osgn_t, ap_t, asgn_t)
            for prm in step_over_actor.parameters():
                prm.requires_grad_(False)
            step_over_norm = RunningObsNorm(obs_dim_eff).to(dev).eval()
            if 'obs_norm_state_dict' in ck_so:
                _load_obs_norm_compat(step_over_norm, ck_so['obs_norm_state_dict'])
            else:
                step_over_norm.load_state_dict(obs_norm.state_dict())

        fuse_jog_x, fuse_jog_y, fuse_oth_x, fuse_oth_y, fuse_step_x, fuse_step_y = [], [], [], [], [], []
        other_profs = [0, 1, 1, 2, 2, 5, 6, 7, 8, 9, 10, 11, 12, 12, 13, 13]
        is_eval_mode[0] = False

        # Rollout 1: 200 ticks — 50% jog, 50% other profiles (stand/slow_walk via slow_actor, step_over via step_over_actor when provided)
        recent_imp_sched.zero_()
        body_oh_sched.zero_()
        backend.force.zero_()
        roll_grace_buf.zero_()
        r1_jog_m = torch.zeros((n,), device=dev, dtype=torch.bool)
        r1_jog_m[: n // 2] = True
        r1_slow_m = torch.zeros((n,), device=dev, dtype=torch.bool)
        r1_step_m = torch.zeros((n,), device=dev, dtype=torch.bool)
        r1_cmd = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        push_sched_f = torch.zeros((n, sched_len, 3), device=dev, dtype=torch.float32)
        push_bids_f = torch.full((n, sched_len), body_id['thoracic1'], device=dev, dtype=torch.int64)
        for i_w in range(n):
            if i_w < n // 2:
                r1_cmd[i_w] = torch.tensor([float(rng.uniform(1.65, 2.30)), 0.0, 0.0, 0.0], device=dev)
            else:
                p_idx = other_profs[(i_w - n // 2) % len(other_profs)]
                if slow_actor is not None and p_idx in (0, 1):
                    r1_slow_m[i_w] = True
                if step_over_actor is not None and p_idx == step_over_prof_idx:
                    r1_step_m[i_w] = True
                _, vf, vl, yr, hc, fmag = DET_EVAL_PROFILES[p_idx]
                r1_cmd[i_w] = torch.tensor([vf, vl, yr, hc], device=dev)
                if fmag > 0.0:
                    f_np = np.zeros((sched_len, 3), dtype=np.float64)
                    b_lp = ['thoracic1'] * len(f_np)
                    f_np[45:52, 0] = fmag
                    f_np[45:52, 1] = 0.35 * fmag
                    rimp, _, boh = _schedule_aux_v3(f_np, b_lp)
                    recent_imp_sched[i_w] = torch.from_numpy(rimp).to(dev)
                    body_oh_sched[i_w] = torch.from_numpy(boh).to(dev)
                    push_sched_f[i_w] = torch.from_numpy(f_np).to(dev, dtype=torch.float32)
                    push_bids_f[i_w] = torch.as_tensor([body_id[b] for b in b_lp], device=dev, dtype=torch.int64)
                elif fmag < 0.0:
                    f_np = np.zeros((sched_len, 3), dtype=np.float64)
                    b_lp = ['thoracic1'] * len(f_np)
                    f_np[60:68, 0] = fmag
                    b_lp[60:68] = ['head_neck'] * 8
                    rimp, _, boh = _schedule_aux_v3(f_np, b_lp)
                    recent_imp_sched[i_w] = torch.from_numpy(rimp).to(dev)
                    body_oh_sched[i_w] = torch.from_numpy(boh).to(dev)
                    push_sched_f[i_w] = torch.from_numpy(f_np).to(dev, dtype=torch.float32)
                    push_bids_f[i_w] = torch.as_tensor([body_id[b] for b in b_lp], device=dev, dtype=torch.int64)
        backend.force.copy_(push_sched_f)
        backend.force_body.copy_(push_bids_f)
        cmd4_cur.copy_(r1_cmd)
        cmd4_tgt.copy_(r1_cmd)
        backend.needs_reset.fill_(True)
        raw_f = backend.reset(all_idx)
        _reset_local(all_idx, resample_cmd=False)
        with torch.no_grad():
            for _ in range(200):
                obs164, _, _ = compute_axis_obs(
                    _raw2314(raw_f), qpos_live, qvel_live, indep_q_t, indep_d_t,
                    q_def_t, half_rng_t, _fc4(), a_filt, cmd4_cur,
                )
                obs164, _, _ = _obs_eff(obs164)
                nobs_f1 = obs_norm(obs164)
                ac_ref = ref_actor.mean_only(nobs_f1)
                ac_jog = jog_actor.mean_only(jog_norm(obs164))
                if slow_actor is not None:
                    ac_slow = slow_actor.mean_only(slow_norm(obs164))
                    ac_oth = torch.where(r1_slow_m.unsqueeze(-1), ac_slow, ac_ref)
                else:
                    ac_oth = ac_ref
                if step_over_actor is not None:
                    ac_step = step_over_actor.mean_only(step_over_norm(obs164))
                    ac_oth = torch.where(r1_step_m.unsqueeze(-1), ac_step, ac_oth)
                ac_f1 = torch.where(r1_jog_m.unsqueeze(-1), ac_jog, ac_oth).clamp(-1.0, 1.0)
                a_filt.copy_((1.0 - a.alpha_smooth) * a_filt + a.alpha_smooth * ac_f1)
                qd_f1 = actions_to_qdes(a_filt, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                jm_f1 = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                act700_f1 = mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm_f1, qd_f1)
                obs_nx_f1, _, term_f1, trunc_f1 = backend.step(act700_f1)
                ok_f1 = (~term_f1) & (~trunc_f1)
                if bool((ok_f1 & r1_jog_m).any()):
                    m1 = ok_f1 & r1_jog_m
                    fuse_jog_x.append(nobs_f1[m1].clone())
                    fuse_jog_y.append(ac_jog[m1].clamp(-1.0, 1.0).clone())
                if bool((ok_f1 & r1_step_m).any()):
                    ms1 = ok_f1 & r1_step_m
                    fuse_step_x.append(nobs_f1[ms1].clone())
                    fuse_step_y.append(ac_oth[ms1].clamp(-1.0, 1.0).clone())
                if bool((ok_f1 & (~r1_jog_m) & (~r1_step_m)).any()):
                    m2 = ok_f1 & (~r1_jog_m) & (~r1_step_m)
                    fuse_oth_x.append(nobs_f1[m2].clone())
                    fuse_oth_y.append(ac_oth[m2].clamp(-1.0, 1.0).clone())
                done_f1 = torch.nonzero(term_f1 | trunc_f1, as_tuple=False).flatten()
                if len(done_f1):
                    cmd4_cur[done_f1] = r1_cmd[done_f1]
                    cmd4_tgt[done_f1] = r1_cmd[done_f1]
                    raw_f = backend.reset(done_f1)
                    if len(done_f1) != n:
                        raw_f = backend.observation
                    _reset_local(done_f1, resample_cmd=False)
                else:
                    raw_f = obs_nx_f1

        # Rollout 2: 140 ticks — closed-loop transitions (walk->jog, jog->walk, walk->step_over->walk, crouch->rise, walk->strafe->crouch)
        recent_imp_sched.zero_()
        body_oh_sched.zero_()
        backend.force.zero_()
        w2j_mask = torch.zeros((n,), device=dev, dtype=torch.bool)
        j2w_mask = torch.zeros((n,), device=dev, dtype=torch.bool)
        s2s_mask = torch.zeros((n,), device=dev, dtype=torch.bool)
        s2n_mask = torch.zeros((n,), device=dev, dtype=torch.bool)
        st2w_mask = torch.zeros((n,), device=dev, dtype=torch.bool)
        c2r_mask = torch.zeros((n,), device=dev, dtype=torch.bool)
        ch_mask = torch.zeros((n,), device=dev, dtype=torch.bool)
        n_stp = max(1, n // 10)
        n_c2r = max(1, n // 10)
        n_ch = max(1, n // 8)
        st2w_mask[:n_stp] = True
        c2r_mask[n_stp : n_stp + n_c2r] = True
        ch_mask[n_stp + n_c2r : n_stp + n_c2r + n_ch] = True
        rem_lo = n_stp + n_c2r + n_ch
        rem_n = max(1, n - rem_lo)
        if slow_actor is not None:
            n_third = rem_n // 3
            n_rem = rem_n - 2 * n_third
            n_s2s = n_rem // 2
            w2j_mask[rem_lo : rem_lo + n_third] = True
            j2w_mask[rem_lo + n_third : rem_lo + 2 * n_third] = True
            s2s_mask[rem_lo + 2 * n_third : rem_lo + 2 * n_third + n_s2s] = True
            s2n_mask[rem_lo + 2 * n_third + n_s2s :] = True
        else:
            w2j_mask[rem_lo : rem_lo + rem_n // 2] = True
            j2w_mask[rem_lo + rem_n // 2 :] = True
        r2_init_cmd = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        r2_init_cmd[w2j_mask] = torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev)
        r2_init_cmd[j2w_mask] = torch.tensor([1.90, 0.0, 0.0, 0.0], device=dev)
        r2_init_cmd[st2w_mask] = torch.tensor([0.78, 0.0, 0.0, 0.0], device=dev)
        r2_init_cmd[c2r_mask] = torch.tensor([0.65, 0.0, 0.0, -0.16], device=dev)
        ch_signs = torch.where((torch.arange(n, device=dev) % 2) == 0, torch.ones((n,), device=dev), -torch.ones((n,), device=dev))
        r2_init_cmd[ch_mask] = torch.tensor([1.00, 0.0, 0.0, 0.0], device=dev)
        if bool(s2s_mask.any()):
            r2_init_cmd[s2s_mask] = torch.tensor([0.00, 0.0, 0.0, 0.0], device=dev)
        if bool(s2n_mask.any()):
            r2_init_cmd[s2n_mask] = torch.tensor([0.60, 0.0, 0.0, 0.0], device=dev)
        cmd4_cur.copy_(r2_init_cmd)
        cmd4_tgt.copy_(r2_init_cmd)
        backend.needs_reset.fill_(True)
        raw_f2 = backend.reset(all_idx)
        _reset_local(all_idx, resample_cmd=False)
        with torch.no_grad():
            for tk_f2 in range(140):
                if tk_f2 == 35:
                    cmd4_tgt[st2w_mask] = torch.tensor([0.72, 0.0, 0.0, 0.054], device=dev)
                    cmd4_cur[st2w_mask] = cmd4_tgt[st2w_mask]
                    cmd4_tgt[c2r_mask] = torch.tensor([0.82, 0.0, 0.0, 0.0], device=dev)
                    cmd4_cur[c2r_mask] = cmd4_tgt[c2r_mask]
                    if bool(ch_mask.any()):
                        cmd4_tgt[ch_mask] = torch.stack((torch.full((int(ch_mask.sum()),), 0.10, device=dev), 0.72 * ch_signs[ch_mask], torch.zeros((int(ch_mask.sum()),), device=dev), torch.zeros((int(ch_mask.sum()),), device=dev)), dim=-1)
                        cmd4_cur[ch_mask] = cmd4_tgt[ch_mask]
                elif tk_f2 == 85:
                    if bool(ch_mask.any()):
                        cmd4_tgt[ch_mask] = torch.tensor([0.55, 0.0, 0.0, -0.16], device=dev)
                        cmd4_cur[ch_mask] = cmd4_tgt[ch_mask]
                elif tk_f2 == 45:
                    vf_sw = 1.80 + 0.35 * torch.rand((int(w2j_mask.sum()),), device=dev)
                    cmd4_tgt[w2j_mask] = torch.stack((vf_sw, torch.zeros_like(vf_sw), torch.zeros_like(vf_sw), torch.zeros_like(vf_sw)), dim=-1)
                    cmd4_cur[w2j_mask] = cmd4_tgt[w2j_mask]
                    if bool(s2s_mask.any()):
                        cmd4_tgt[s2s_mask] = torch.tensor([0.60, 0.0, 0.0, 0.0], device=dev)
                        cmd4_cur[s2s_mask] = cmd4_tgt[s2s_mask]
                    if bool(s2n_mask.any()):
                        cmd4_tgt[s2n_mask] = torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev)
                        cmd4_cur[s2n_mask] = cmd4_tgt[s2n_mask]
                elif tk_f2 == 55:
                    cmd4_tgt[j2w_mask] = torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev)
                    cmd4_cur[j2w_mask] = cmd4_tgt[j2w_mask]
                elif tk_f2 == 90:
                    cmd4_tgt[st2w_mask] = torch.tensor([0.95, 0.0, 0.0, 0.0], device=dev)
                    cmd4_cur[st2w_mask] = cmd4_tgt[st2w_mask]
                use_jog_ctl = (w2j_mask & (tk_f2 >= 45)) | (j2w_mask & (tk_f2 < 55))
                use_slow_ctl = s2s_mask | (s2n_mask & (tk_f2 < 45))
                use_step_ctl = (step_over_actor is not None) & st2w_mask & (tk_f2 >= 35) & (tk_f2 < 90)
                obs164, _, _ = compute_axis_obs(
                    _raw2314(raw_f2), qpos_live, qvel_live, indep_q_t, indep_d_t,
                    q_def_t, half_rng_t, _fc4(), a_filt, cmd4_cur,
                )
                obs164, _, _ = _obs_eff(obs164)
                nobs_f2 = obs_norm(obs164)
                ac_ref = ref_actor.mean_only(nobs_f2)
                ac_jog = jog_actor.mean_only(jog_norm(obs164))
                if slow_actor is not None:
                    ac_slow = slow_actor.mean_only(slow_norm(obs164))
                    ac_oth2 = torch.where(use_slow_ctl.unsqueeze(-1), ac_slow, ac_ref)
                else:
                    ac_oth2 = ac_ref
                if step_over_actor is not None:
                    ac_step2 = step_over_actor.mean_only(step_over_norm(obs164))
                    ac_oth2 = torch.where(use_step_ctl.unsqueeze(-1), ac_step2, ac_oth2)
                ac_f2 = torch.where(use_jog_ctl.unsqueeze(-1), ac_jog, ac_oth2).clamp(-1.0, 1.0)
                a_filt.copy_((1.0 - a.alpha_smooth) * a_filt + a.alpha_smooth * ac_f2)
                qd_f2 = actions_to_qdes(a_filt, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                jm_f2 = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                act700_f2 = mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm_f2, qd_f2)
                obs_nx_f2, _, term_f2, trunc_f2 = backend.step(act700_f2)
                ok_f2 = (~term_f2) & (~trunc_f2)
                if bool((ok_f2 & use_jog_ctl).any()):
                    mj = ok_f2 & use_jog_ctl
                    fuse_jog_x.append(nobs_f2[mj].clone())
                    fuse_jog_y.append(ac_jog[mj].clamp(-1.0, 1.0).clone())
                if bool((ok_f2 & use_step_ctl).any()):
                    ms2 = ok_f2 & use_step_ctl
                    fuse_step_x.append(nobs_f2[ms2].clone())
                    fuse_step_y.append(ac_oth2[ms2].clamp(-1.0, 1.0).clone())
                if bool((ok_f2 & (~use_jog_ctl) & (~use_step_ctl)).any()):
                    mo = ok_f2 & (~use_jog_ctl) & (~use_step_ctl)
                    fuse_oth_x.append(nobs_f2[mo].clone())
                    fuse_oth_y.append(ac_oth2[mo].clamp(-1.0, 1.0).clone())
                done_f2 = torch.nonzero(term_f2 | trunc_f2, as_tuple=False).flatten()
                if len(done_f2):
                    cmd4_cur[done_f2] = r2_init_cmd[done_f2]
                    cmd4_tgt[done_f2] = r2_init_cmd[done_f2]
                    raw_f2 = backend.reset(done_f2)
                    if len(done_f2) != n:
                        raw_f2 = backend.observation
                    _reset_local(done_f2, resample_cmd=False)
                else:
                    raw_f2 = obs_nx_f2

        xj_all = torch.cat(fuse_jog_x, dim=0)
        yj_all = torch.cat(fuse_jog_y, dim=0)
        xo_all = torch.cat(fuse_oth_x, dim=0)
        yo_all = torch.cat(fuse_oth_y, dim=0)
        has_step_f = len(fuse_step_x) > 0
        if has_step_f:
            xs_all = torch.cat(fuse_step_x, dim=0)
            ys_all = torch.cat(fuse_step_y, dim=0)
        fuse_opt = torch.optim.AdamW(actor.parameters(), lr=5e-4, weight_decay=1e-4)
        actor.train()
        n_fsteps = 800 if has_step_f else (700 if slow_actor is not None else 600)
        fuse_tag = '4-Expert' if (has_step_f and slow_actor is not None) else ('3-Expert' if (slow_actor is not None or has_step_f) else '2-Expert')
        for f_stp in range(1, n_fsteps + 1):
            if has_step_f:
                ij = torch.randint(0, len(xj_all), (400,), device=dev)
                io = torch.randint(0, len(xo_all), (400,), device=dev)
                ist = torch.randint(0, len(xs_all), (224,), device=dev)
                xb = torch.cat((xj_all[ij], xo_all[io], xs_all[ist]), dim=0)
                yb = torch.cat((yj_all[ij], yo_all[io], ys_all[ist]), dim=0)
            else:
                ij = torch.randint(0, len(xj_all), (512,), device=dev)
                io = torch.randint(0, len(xo_all), (512,), device=dev)
                xb = torch.cat((xj_all[ij], xo_all[io]), dim=0)
                yb = torch.cat((yj_all[ij], yo_all[io]), dim=0)
            pred = actor.mean_only(xb)
            f_loss = 0.5 * F.mse_loss(pred, yb) + 0.5 * F.smooth_l1_loss(pred, yb, beta=0.1)
            fuse_opt.zero_grad(set_to_none=True)
            f_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            fuse_opt.step()
            if f_stp in (1, n_fsteps // 2, n_fsteps):
                step_info = f' step_n={len(xs_all)}' if has_step_f else ''
                print(f'[{fuse_tag} Fuse step {f_stp:3d}/{n_fsteps}] jog_n={len(xj_all)} oth_n={len(xo_all)}{step_info} loss={float(f_loss.detach()):.5f}', flush=True)
        actor.log_std_h.data.fill_(math.log(0.16))
        actor.log_std_a.data.fill_(math.log(0.11))

    fused_roll_x = None
    fused_roll_y = None
    fused_nr_x = None
    fused_nr_y = None
    fused_gt_x = None
    fused_gt_y = None
    fuse_gt_post_x: list = []
    fuse_gt_post_y: list = []
    both_fuse = bool(
        a.fuse_roll_ckpt is not None and a.fuse_roll_ckpt.exists()
        and a.fuse_getup_ckpt is not None and a.fuse_getup_ckpt.exists() and n_fallen_tpl > 0
    )
    base_walk_actor = None
    if (a.fuse_roll_ckpt is not None and a.fuse_roll_ckpt.exists()) or (a.fuse_getup_ckpt is not None and a.fuse_getup_ckpt.exists() and n_fallen_tpl > 0):
        base_walk_actor = copy.deepcopy(actor).eval()
        for prm in base_walk_actor.parameters():
            prm.requires_grad_(False)
    if a.fuse_roll_ckpt is not None and a.fuse_roll_ckpt.exists():
        ref_actor = base_walk_actor
        ck_rl = torch.load(a.fuse_roll_ckpt, map_location='cpu', weights_only=False)
        roll_actor = LatticeActor(obs_dim_eff, ACT_DIM).to(dev).eval()
        _load_net_compat(roll_actor, ck_rl['actor_state_dict'])
        if a.mirror_equivariant:
            rl_asym = ck_rl.get('asym_low_gate') if ck_rl.get('mirror_equivariant', False) else None
            roll_actor.set_mirror_maps(op_t, osgn_t, ap_t, asgn_t, asym_low_gate=rl_asym)
        for prm in roll_actor.parameters():
            prm.requires_grad_(False)
        roll_norm = RunningObsNorm(obs_dim_eff).to(dev).eval()
        if 'obs_norm_state_dict' in ck_rl:
            _load_obs_norm_compat(roll_norm, ck_rl['obs_norm_state_dict'])
        else:
            roll_norm.load_state_dict(obs_norm.state_dict())

        gt_actor_r, gt_norm_r = None, None
        if a.fuse_getup_ckpt is not None and a.fuse_getup_ckpt.exists():
            ck_gtr = torch.load(a.fuse_getup_ckpt, map_location='cpu', weights_only=False)
            gt_actor_r = LatticeActor(obs_dim_eff, ACT_DIM).to(dev).eval()
            _load_net_compat(gt_actor_r, ck_gtr['actor_state_dict'])
            if a.mirror_equivariant and ck_gtr.get('mirror_equivariant', False):
                gt_actor_r.set_mirror_maps(op_t, osgn_t, ap_t, asgn_t, asym_low_gate=ck_gtr.get('asym_low_gate'))
            for prm in gt_actor_r.parameters():
                prm.requires_grad_(False)
            gt_norm_r = RunningObsNorm(obs_dim_eff).to(dev).eval()
            if 'obs_norm_state_dict' in ck_gtr:
                _load_obs_norm_compat(gt_norm_r, ck_gtr['obs_norm_state_dict'])
            else:
                gt_norm_r.load_state_dict(obs_norm.state_dict())

        fuse_rl_x, fuse_rl_y, fuse_nr_x, fuse_nr_y = [], [], [], []
        ep_rl_x = [[] for _ in range(n)]
        ep_rl_y = [[] for _ in range(n)]
        ep_ro_x = [[] for _ in range(n)]
        ep_ro_y = [[] for _ in range(n)]
        ep_gtp_x = [[] for _ in range(n)]
        ep_gtp_y = [[] for _ in range(n)]
        ep_passed_f = torch.zeros((n,), device=dev, dtype=torch.bool)
        all_rl_x, all_rl_y = [], []
        n_pass_eps, n_clr_eps = 0, 0
        def _flush_roll_w(w_idx: int, stood_ok: bool) -> None:
            nonlocal n_pass_eps, n_clr_eps
            if bool(ep_passed_f[w_idx].item()) and ep_rl_x[w_idx]:
                n_pass_eps += 1
                fuse_rl_x.append(torch.stack(ep_rl_x[w_idx], dim=0))
                fuse_rl_y.append(torch.stack(ep_rl_y[w_idx], dim=0))
            if bool(ep_passed_f[w_idx].item()) and stood_ok and ep_ro_x[w_idx]:
                fuse_rl_x.append(torch.stack(ep_ro_x[w_idx], dim=0))
                fuse_rl_y.append(torch.stack(ep_ro_y[w_idx], dim=0))
            if bool(ep_passed_f[w_idx].item()) and stood_ok and ep_gtp_x[w_idx]:
                n_clr_eps += 1
                fuse_gt_post_x.append(torch.stack(ep_gtp_x[w_idx], dim=0))
                fuse_gt_post_y.append(torch.stack(ep_gtp_y[w_idx], dim=0))
            ep_rl_x[w_idx].clear()
            ep_rl_y[w_idx].clear()
            ep_ro_x[w_idx].clear()
            ep_ro_y[w_idx].clear()
            ep_gtp_x[w_idx].clear()
            ep_gtp_y[w_idx].clear()
            ep_passed_f[w_idx] = False
        is_eval_mode[0] = False
        recent_imp_sched.zero_()
        body_oh_sched.zero_()
        backend.force.zero_()
        roll_grace_buf.zero_()
        roll_w_f = torch.zeros((n,), device=dev, dtype=torch.bool)
        roll_w_f[: n // 2] = True
        eval_roll_mask_ref[0] = roll_w_f
        is_eval_mode[0] = True
        nr_profs_f = list(range(len(DET_EVAL_PROFILES)))
        nr_cmd_f = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        for iw_f in range(n):
            if roll_w_f[iw_f]:
                nr_cmd_f[iw_f] = torch.tensor([1.80, 0.0, 0.0, 0.0], device=dev)
            else:
                _, vf_f, vl_f, yr_f, hc_f, _ = DET_EVAL_PROFILES[nr_profs_f[iw_f % len(nr_profs_f)]]
                nr_cmd_f[iw_f] = torch.tensor([vf_f, vl_f, yr_f, hc_f], device=dev)
        cmd4_cur.copy_(nr_cmd_f)
        cmd4_tgt.copy_(nr_cmd_f)
        roll_seq_tick.fill_(-1)
        backend.needs_reset.fill_(True)
        raw_fr = backend.reset(all_idx)
        _reset_local(all_idx, resample_cmd=False)
        rec_cnt_f = torch.zeros((n,), device=dev, dtype=torch.int64)
        with torch.no_grad():
            for tk_fr in range(360):
                has_bar_f = (roll_bar_xy[:, 2].abs() + roll_bar_xy[:, 3].abs()) > 0.1
                bar_dx_f = roll_bar_xy[:, 2] * (roll_bar_xy[:, 0] - qpos_live[:, 0]) + roll_bar_xy[:, 3] * (roll_bar_xy[:, 1] - qpos_live[:, 1])
                in_b_f = torch.where(has_bar_f, (bar_dx_f >= -0.40) & (bar_dx_f <= 1.05), torch.full_like(roll_w_f, 45 <= tk_fr < 100))
                past_b_f = torch.where(has_bar_f, bar_dx_f < -0.40, torch.full_like(roll_w_f, tk_fr >= 100))
                if bool((roll_w_f & in_b_f & (~past_b_f)).any()):
                    cmd4_cur[roll_w_f & in_b_f & (~past_b_f)] = torch.tensor([1.80, 0.0, 0.0, -0.23], device=dev)
                if bool((roll_w_f & past_b_f).any()):
                    cmd4_cur[roll_w_f & past_b_f] = torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev)
                cmd4_tgt.copy_(cmd4_cur)
                if tk_fr >= 75:
                    ok_rf = past_b_f & (backend.mechanics['pelvis_height'] >= 0.78) & (backend.mechanics['upright'] >= 0.84)
                    rec_cnt_f = torch.where(ok_rf, rec_cnt_f + 1, torch.zeros_like(rec_cnt_f))
                roll_grace_buf.copy_(roll_w_f & (in_b_f | past_b_f) & (tk_fr < 330) & (rec_cnt_f < 15))
                vxy_fr = backend.mechanics['com_velocity'][:, :2].norm(dim=-1)
                in_dive_f = roll_w_f & in_b_f & (~past_b_f)
                post_roll_f = roll_w_f & past_b_f & (rec_cnt_f < 15)
                post_stuck_gt_f = post_roll_f & (backend.mechanics['pelvis_height'] < 0.40) & (vxy_fr < 0.40)
                ep_passed_f |= roll_w_f & (bar_dx_f < -0.55)
                obs164_fr, _, _ = compute_axis_obs(
                    _raw2314(raw_fr), qpos_live, qvel_live, indep_q_t, indep_d_t,
                    q_def_t, half_rng_t, _fc4(), a_filt, cmd4_cur,
                )
                obs164_fr, _, _ = _obs_eff(obs164_fr, is_roll_or_down=(roll_grace_buf | (backend.mechanics['pelvis_height'] < 0.50)))
                nobs_fr = obs_norm(obs164_fr)
                ac_ref_fr = ref_actor.mean_only(nobs_fr)
                ac_roll_fr = roll_actor.mean_only(roll_norm(obs164_fr))
                if gt_actor_r is not None:
                    ac_gt_fr = gt_actor_r.mean_only(gt_norm_r(obs164_fr))
                    use_rl_act = in_dive_f | (post_roll_f & (~post_stuck_gt_f))
                    ac_fr = torch.where(
                        post_stuck_gt_f.unsqueeze(-1), ac_gt_fr,
                        torch.where(use_rl_act.unsqueeze(-1), ac_roll_fr, ac_ref_fr),
                    ).clamp(-1.0, 1.0)
                else:
                    use_rl_act = roll_w_f & (in_b_f | past_b_f)
                    ac_fr = torch.where(use_rl_act.unsqueeze(-1), ac_roll_fr, ac_ref_fr).clamp(-1.0, 1.0)
                a_filt.copy_((1.0 - a.alpha_smooth) * a_filt + a.alpha_smooth * ac_fr)
                qd_fr = actions_to_qdes(a_filt, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                jm_fr = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                act700_fr = mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm_fr, qd_fr)
                obs_nx_fr, _, term_fr, trunc_fr = backend.step(act700_fr)
                ok_fr = (~term_fr) & (~trunc_fr)
                pre_bar_m = ok_fr & roll_w_f & (bar_dx_f > 1.05) & (~past_b_f) & (tk_fr >= 5)
                if bool(pre_bar_m.any()):
                    fuse_nr_x.append(nobs_fr[pre_bar_m].clone())
                    fuse_nr_y.append(ac_ref_fr[pre_bar_m].clamp(-1.0, 1.0).clone())
                rec_dv_m = ok_fr & (in_dive_f if gt_actor_r is not None else use_rl_act)
                if bool(rec_dv_m.any()):
                    all_rl_x.append(nobs_fr[rec_dv_m].clone())
                    all_rl_y.append(ac_roll_fr[rec_dv_m].clamp(-1.0, 1.0).clone())
                    for w_r in torch.nonzero(rec_dv_m, as_tuple=False).flatten().tolist():
                        ep_rl_x[w_r].append(nobs_fr[w_r].clone())
                        ep_rl_y[w_r].append(ac_roll_fr[w_r].clamp(-1.0, 1.0).clone())
                if gt_actor_r is not None:
                    rec_ro_m = ok_fr & post_roll_f & (~post_stuck_gt_f)
                    if bool(rec_ro_m.any()):
                        for w_ro in torch.nonzero(rec_ro_m, as_tuple=False).flatten().tolist():
                            ep_ro_x[w_ro].append(nobs_fr[w_ro].clone())
                            ep_ro_y[w_ro].append(ac_roll_fr[w_ro].clamp(-1.0, 1.0).clone())
                    rec_gt_m = ok_fr & post_stuck_gt_f
                    if bool(rec_gt_m.any()):
                        for w_g in torch.nonzero(rec_gt_m, as_tuple=False).flatten().tolist():
                            ep_gtp_x[w_g].append(nobs_fr[w_g].clone())
                            ep_gtp_y[w_g].append(ac_gt_fr[w_g].clamp(-1.0, 1.0).clone())
                if bool((ok_fr & (~roll_w_f) & (tk_fr >= 10)).any()):
                    mn = ok_fr & (~roll_w_f)
                    fuse_nr_x.append(nobs_fr[mn].clone())
                    fuse_nr_y.append(ac_ref_fr[mn].clamp(-1.0, 1.0).clone())
                done_fr = torch.nonzero(term_fr | trunc_fr, as_tuple=False).flatten()
                if len(done_fr):
                    for w_d in done_fr.tolist():
                        if bool(roll_w_f[w_d].item()):
                            stood_d = bool((not bool(term_fr[w_d].item())) and (int(rec_cnt_f[w_d].item()) >= 10 or float(backend.mechanics['pelvis_height'][w_d].item()) >= 0.76))
                            _flush_roll_w(w_d, stood_d)
                    cmd4_cur[done_fr] = nr_cmd_f[done_fr]
                    cmd4_tgt[done_fr] = nr_cmd_f[done_fr]
                    rec_cnt_f[done_fr] = 0
                    raw_fr = backend.reset(done_fr)
                    if len(done_fr) != n:
                        raw_fr = backend.observation
                    _reset_local(done_fr, resample_cmd=False)
                else:
                    raw_fr = obs_nx_fr
        for w_end in torch.nonzero(roll_w_f, as_tuple=False).flatten().tolist():
            stood_e = bool(int(rec_cnt_f[w_end].item()) >= 10 or float(backend.mechanics['pelvis_height'][w_end].item()) >= 0.76)
            _flush_roll_w(w_end, stood_e)
        if not fuse_rl_x:
            fuse_rl_x, fuse_rl_y = all_rl_x, all_rl_y
        eval_roll_mask_ref[0] = None
        is_eval_mode[0] = False
        roll_grace_buf.zero_()
        x_rl_all = torch.cat(fuse_rl_x, dim=0)
        y_rl_all = torch.cat(fuse_rl_y, dim=0)
        fused_roll_x, fused_roll_y = x_rl_all, y_rl_all
        print(f'[Roll Fuse Collect] passed_eps={n_pass_eps} cleared_eps={n_clr_eps} dive_n={len(x_rl_all)} post_gt_n={sum(len(t) for t in fuse_gt_post_x)}', flush=True)
        x_nr_all = torch.cat(fuse_nr_x, dim=0)
        y_nr_all = torch.cat(fuse_nr_y, dim=0)
        fused_nr_x, fused_nr_y = x_nr_all, y_nr_all
        if not both_fuse:
            fuse_rl_opt = torch.optim.AdamW(actor.parameters(), lr=5e-4, weight_decay=1e-4)
            actor.train()
            for f_stp in range(1, 451):
                ir_f = torch.randint(0, len(x_rl_all), (512,), device=dev)
                in_f = torch.randint(0, len(x_nr_all), (512,), device=dev)
                xb_f = torch.cat((x_rl_all[ir_f], x_nr_all[in_f]), dim=0)
                yb_f = torch.cat((y_rl_all[ir_f], y_nr_all[in_f]), dim=0)
                pr_f = actor.mean_only(xb_f)
                l_fr = 0.5 * F.mse_loss(pr_f, yb_f) + 0.5 * F.smooth_l1_loss(pr_f, yb_f, beta=0.1)
                fuse_rl_opt.zero_grad(set_to_none=True)
                l_fr.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                fuse_rl_opt.step()
                if f_stp in (1, 225, 450):
                    print(f'[Roll Fuse step {f_stp:3d}/450] roll_n={len(x_rl_all)} oth_n={len(x_nr_all)} loss={float(l_fr.detach()):.5f}', flush=True)
            actor.log_std_h.data.fill_(math.log(0.14))
            actor.log_std_a.data.fill_(math.log(0.10))

    roll_anchor_x = None
    roll_anchor_y = None
    if a.fuse_getup_ckpt is not None and a.fuse_getup_ckpt.exists() and n_fallen_tpl > 0:
        ref_actor_g = base_walk_actor
        ck_gt = torch.load(a.fuse_getup_ckpt, map_location='cpu', weights_only=False)
        gt_actor = LatticeActor(obs_dim_eff, ACT_DIM).to(dev).eval()
        _load_net_compat(gt_actor, ck_gt['actor_state_dict'])
        if a.mirror_equivariant and ck_gt.get('mirror_equivariant', False):
            gt_actor.set_mirror_maps(op_t, osgn_t, ap_t, asgn_t, asym_low_gate=ck_gt.get('asym_low_gate'))
        for prm in gt_actor.parameters():
            prm.requires_grad_(False)
        gt_norm = RunningObsNorm(obs_dim_eff).to(dev).eval()
        if 'obs_norm_state_dict' in ck_gt:
            _load_obs_norm_compat(gt_norm, ck_gt['obs_norm_state_dict'])
        else:
            gt_norm.load_state_dict(obs_norm.state_dict())

        fuse_gt_x, fuse_gt_y, fuse_up_x, fuse_up_y = [], [], [], []
        recent_imp_sched.zero_()
        body_oh_sched.zero_()
        backend.force.zero_()
        roll_grace_buf.zero_()
        gt_w_f = torch.zeros((n,), device=dev, dtype=torch.bool)
        gt_w_f[: n // 2] = True
        gt_cmd_f = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        up_profs_f = [2, 3] if a.roll_specialist else [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        is_eval_mode[0] = True
        for iw_g in range(n):
            if gt_w_f[iw_g]:
                eval_fallen_idx[iw_g] = iw_g % n_fallen_tpl
                vf_g0 = 0.0 if (iw_g % 3 == 0) else (0.85 if (iw_g % 3 == 1) else 1.05)
                gt_cmd_f[iw_g] = torch.tensor([vf_g0, 0.0, 0.0, 0.0], device=dev)
            else:
                eval_fallen_idx[iw_g] = -1
                _, vf_f, vl_f, yr_f, hc_f, _ = DET_EVAL_PROFILES[up_profs_f[iw_g % len(up_profs_f)]]
                gt_cmd_f[iw_g] = torch.tensor([vf_f, vl_f, yr_f, hc_f], device=dev)
        cmd4_cur.copy_(gt_cmd_f)
        cmd4_tgt.copy_(gt_cmd_f)
        backend.needs_reset.fill_(True)
        raw_fg = backend.reset(all_idx)
        _reset_local(all_idx, resample_cmd=False)
        gt_rec_f = torch.zeros((n,), device=dev, dtype=torch.int64)
        with torch.no_grad():
            for tk_fg in range(250):
                pz_fg = backend.mechanics['pelvis_height']
                up_fg = backend.mechanics['upright']
                ok_rfg = (pz_fg >= 0.76) & (up_fg >= 0.82)
                gt_rec_f = torch.where(ok_rfg, gt_rec_f + 1, torch.zeros_like(gt_rec_f))
                roll_grace_buf.copy_(gt_w_f & (tk_fg < 220) & (gt_rec_f < 25))
                # Use getup expert whenever pelvis is down (<0.64 m) or tilted (<0.70), blending smoothly once upright
                use_gt_f = gt_w_f & ((pz_fg < 0.64) | (up_fg < 0.70) | (gt_rec_f < 20))
                obs164_fg, _, _ = compute_axis_obs(
                    _raw2314(raw_fg), qpos_live, qvel_live, indep_q_t, indep_d_t,
                    q_def_t, half_rng_t, _fc4(), a_filt, cmd4_cur,
                )
                obs164_fg, _, _ = _obs_eff(obs164_fg, is_roll_or_down=use_gt_f)
                nobs_fg = obs_norm(obs164_fg)
                ac_ref_fg = ref_actor_g.mean_only(nobs_fg)
                ac_gt_fg = gt_actor.mean_only(gt_norm(obs164_fg))
                ac_fg = torch.where(use_gt_f.unsqueeze(-1), ac_gt_fg, ac_ref_fg).clamp(-1.0, 1.0)
                a_filt.copy_((1.0 - a.alpha_smooth) * a_filt + a.alpha_smooth * ac_fg)
                qd_fg = actions_to_qdes(a_filt, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                jm_fg = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                act700_fg = mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm_fg, qd_fg)
                obs_nx_fg, _, term_fg, trunc_fg = backend.step(act700_fg)
                ok_fg = (~term_fg) & (~trunc_fg)
                if bool((ok_fg & use_gt_f).any()):
                    mg = ok_fg & use_gt_f
                    fuse_gt_x.append(nobs_fg[mg].clone())
                    fuse_gt_y.append(ac_gt_fg[mg].clamp(-1.0, 1.0).clone())
                if bool((ok_fg & (~use_gt_f) & (tk_fg >= 5)).any()):
                    mu = ok_fg & (~use_gt_f) & (tk_fg >= 5)
                    fuse_up_x.append(nobs_fg[mu].clone())
                    fuse_up_y.append(ac_ref_fg[mu].clamp(-1.0, 1.0).clone())
                done_fg = torch.nonzero(term_fg | trunc_fg, as_tuple=False).flatten()
                if len(done_fg):
                    cmd4_cur[done_fg] = gt_cmd_f[done_fg]
                    cmd4_tgt[done_fg] = gt_cmd_f[done_fg]
                    gt_rec_f[done_fg] = 0
                    raw_fg = backend.reset(done_fg)
                    if len(done_fg) != n:
                        raw_fg = backend.observation
                    _reset_local(done_fg, resample_cmd=False)
                else:
                    raw_fg = obs_nx_fg
        is_eval_mode[0] = False
        roll_grace_buf.zero_()
        for iw_g in range(n):
            eval_fallen_idx[iw_g] = -1
        if fuse_gt_x and fuse_up_x:
            if fuse_gt_post_x:
                fuse_gt_x.extend(fuse_gt_post_x)
                fuse_gt_y.extend(fuse_gt_post_y)
            x_gt_all = torch.cat(fuse_gt_x, dim=0)
            y_gt_all = torch.cat(fuse_gt_y, dim=0)
            fused_gt_x, fused_gt_y = x_gt_all, y_gt_all
            if fused_nr_x is not None:
                fuse_up_x.append(fused_nr_x)
                fuse_up_y.append(fused_nr_y)
            x_up_all = torch.cat(fuse_up_x, dim=0)
            y_up_all = torch.cat(fuse_up_y, dim=0)
            roll_anchor_x = torch.cat((x_gt_all, x_up_all), dim=0)
            roll_anchor_y = torch.cat((y_gt_all, y_up_all), dim=0)
            x_rl_fg, y_rl_fg = fused_roll_x, fused_roll_y
            if False and a.roll_specialist and roll_mc_d is not None:
                with torch.no_grad():
                    w2r_fg = mocap_d['run_fwd_obs'].clone()
                    w2r_fg[:, 148] = 1.80
                    w2r_fg[:, 149:151] = 0.0
                    w2r_fg[:, 163] = -0.23
                    nobs_w2r_fg = obs_norm(w2r_fg)
                    ent_fg = roll_mc_d['entry_act']
                    e_idx_fg = torch.arange(len(nobs_w2r_fg), device=dev) % len(ent_fg)
                    x_mc_fg = torch.cat((obs_norm(roll_mc_d['obs']), nobs_w2r_fg), dim=0)
                    y_mc_fg = torch.cat((roll_mc_d['act'], ent_fg[e_idx_fg]), dim=0).clamp(-1.0, 1.0)
                    if x_rl_fg is None:
                        x_rl_fg, y_rl_fg = x_mc_fg, y_mc_fg
                    else:
                        x_rl_fg = torch.cat((x_rl_fg, x_mc_fg), dim=0)
                        y_rl_fg = torch.cat((y_rl_fg, y_mc_fg), dim=0)
            fuse_gt_opt = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-4)
            fuse_gt_sched = torch.optim.lr_scheduler.CosineAnnealingLR(fuse_gt_opt, T_max=1000, eta_min=5e-5)
            actor.train()
            for f_stp in range(1, 1001):
                if x_rl_fg is not None:
                    ig_f = torch.randint(0, len(x_gt_all), (224,), device=dev)
                    iu_f = torch.randint(0, len(x_up_all), (640,), device=dev)
                    ir_fg = torch.randint(0, len(x_rl_fg), (160,), device=dev)
                    xb_g = torch.cat((x_gt_all[ig_f], x_up_all[iu_f], x_rl_fg[ir_fg]), dim=0)
                    yb_g = torch.cat((y_gt_all[ig_f], y_up_all[iu_f], y_rl_fg[ir_fg]), dim=0)
                else:
                    ig_f = torch.randint(0, len(x_gt_all), (384,), device=dev)
                    iu_f = torch.randint(0, len(x_up_all), (640,), device=dev)
                    xb_g = torch.cat((x_gt_all[ig_f], x_up_all[iu_f]), dim=0)
                    yb_g = torch.cat((y_gt_all[ig_f], y_up_all[iu_f]), dim=0)
                pr_g = actor.mean_only(xb_g)
                l_fg = 0.5 * F.mse_loss(pr_g, yb_g) + 0.5 * F.smooth_l1_loss(pr_g, yb_g, beta=0.1)
                fuse_gt_opt.zero_grad(set_to_none=True)
                l_fg.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                fuse_gt_opt.step()
                fuse_gt_sched.step()
                if f_stp in (1, 500, 1000):
                    rl_n_log = len(x_rl_fg) if x_rl_fg is not None else 0
                    print(f'[Joint Fuse step {f_stp:4d}/1000] getup_n={len(x_gt_all)} up_n={len(x_up_all)} roll_n={rl_n_log} loss={float(l_fg.detach()):.5f}', flush=True)
            actor.log_std_h.data.fill_(math.log(0.22 if a.roll_specialist else 0.14))
            actor.log_std_a.data.fill_(math.log(0.18 if a.roll_specialist else 0.10))

    bc_x_all = None
    bc_y_all = None
    if a.bc_demos_pt is not None and a.bc_demos_pt.exists():
        bc_pkg = torch.load(a.bc_demos_pt, map_location='cpu', weights_only=False)
        bc_obs_raw = bc_pkg['obs'].float().to(dev)
        bc_act_raw = bc_pkg['act'].float().to(dev)
        if not a.mirror_equivariant:
            bc_obs_m = bc_obs_raw[:, op_t] * osgn_t
            bc_act_m = bc_act_raw[:, ap_t] * asgn_t
            bc_obs_raw = torch.cat((bc_obs_raw, bc_obs_m), dim=0)
            bc_act_raw = torch.cat((bc_act_raw, bc_act_m), dim=0)
        with torch.no_grad():
            bc_x_all = obs_norm(bc_obs_raw)
        bc_y_all = bc_act_raw.clamp(-1.0, 1.0)

        ref_bc = copy.deepcopy(actor).eval()
        for prm in ref_bc.parameters():
            prm.requires_grad_(False)
        anc_x_l, anc_y_l = [], []
        recent_imp_sched.zero_()
        body_oh_sched.zero_()
        backend.force.zero_()
        roll_grace_buf.zero_()
        getup_active.zero_()
        is_eval_mode[0] = True
        eval_fallen_idx[:] = [-1] * n
        anc_profs = [2, 3] if a.roll_specialist else [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13]
        anc_cmd = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        for iw_a in range(n):
            _, vf_a, vl_a, yr_a, hc_a, _ = DET_EVAL_PROFILES[anc_profs[iw_a % len(anc_profs)]]
            anc_cmd[iw_a] = torch.tensor([vf_a, vl_a, yr_a, hc_a], device=dev)
        cmd4_cur.copy_(anc_cmd)
        cmd4_tgt.copy_(anc_cmd)
        backend.needs_reset.fill_(True)
        raw_bc = backend.reset(all_idx)
        _reset_local(all_idx, resample_cmd=False)
        with torch.no_grad():
            for tk_a in range(120):
                obs164_a, _, _ = compute_axis_obs(
                    _raw2314(raw_bc), qpos_live, qvel_live, indep_q_t, indep_d_t,
                    q_def_t, half_rng_t, _fc4(), a_filt, cmd4_cur,
                )
                obs164_a, _, _ = _obs_eff(obs164_a)
                nobs_a = obs_norm(obs164_a)
                ac_a = ref_bc.mean_only(nobs_a).clamp(-1.0, 1.0)
                a_filt.copy_((1.0 - a.alpha_smooth) * a_filt + a.alpha_smooth * ac_a)
                qd_a = actions_to_qdes(a_filt, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                jm_a = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                act700_a = mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm_a, qd_a)
                obs_nx_a, _, term_a, trunc_a = backend.step(act700_a)
                ok_a = (~term_a) & (~trunc_a) & (tk_a >= 5)
                if bool(ok_a.any()):
                    anc_x_l.append(nobs_a[ok_a].clone())
                    anc_y_l.append(ac_a[ok_a].clone())
                done_a = torch.nonzero(term_a | trunc_a, as_tuple=False).flatten()
                if len(done_a):
                    cmd4_cur[done_a] = anc_cmd[done_a]
                    cmd4_tgt[done_a] = anc_cmd[done_a]
                    raw_bc = backend.reset(done_a)
                    if len(done_a) != n:
                        raw_bc = backend.observation
                    _reset_local(done_a, resample_cmd=False)
                else:
                    raw_bc = obs_nx_a
        is_eval_mode[0] = False
        roll_grace_buf.zero_()
        anc_x = torch.cat(anc_x_l, dim=0) if anc_x_l else bc_x_all[:256]
        anc_y = torch.cat(anc_y_l, dim=0) if anc_y_l else bc_y_all[:256]
        if a.roll_specialist and roll_anchor_x is not None and roll_anchor_y is not None:
            anc_x = torch.cat((roll_anchor_x, anc_x), dim=0)
            anc_y = torch.cat((roll_anchor_y, anc_y), dim=0)

        bc_steps = max(1, int(a.bc_steps))
        bc_opt = torch.optim.AdamW(actor.parameters(), lr=5e-4, weight_decay=1e-4)
        actor.train()
        for b_stp in range(1, bc_steps + 1):
            ib_d = torch.randint(0, len(bc_x_all), (640,), device=dev)
            ia_d = torch.randint(0, len(anc_x), (384,), device=dev)
            xb_b = torch.cat((bc_x_all[ib_d], anc_x[ia_d]), dim=0)
            yb_b = torch.cat((bc_y_all[ib_d], anc_y[ia_d]), dim=0)
            pr_b = actor.mean_only(xb_b)
            l_bc = 0.5 * F.mse_loss(pr_b, yb_b) + 0.5 * F.smooth_l1_loss(pr_b, yb_b, beta=0.1)
            bc_opt.zero_grad(set_to_none=True)
            l_bc.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            bc_opt.step()
            if b_stp in (1, bc_steps // 2, bc_steps):
                tag_bc = 'Roll BC' if a.roll_specialist else 'Getup BC'
                print(
                    f'[{tag_bc} step {b_stp:4d}/{bc_steps}] demo_n={len(bc_x_all)} anc_n={len(anc_x)} loss={float(l_bc.detach()):.5f}',
                    flush=True,
                )
        actor.log_std_h.data.fill_(math.log(0.18 if a.roll_specialist else 0.14))
        actor.log_std_a.data.fill_(math.log(0.14 if a.roll_specialist else 0.10))

    init_det = _run_det_axis_eval()
    raw_cur = init_det.pop('raw_cur')
    init_pp = init_det.pop('per_profile', None)
    last_det_surv = [float(init_det['det_surv'])]
    last_det_getup[0] = float(init_det.get('det_getup_rate') or 0.0)
    gt_high_streak = [0]
    win_gt_flat = [0, 0]
    win_gt_flat_pz = [0.0, 0]
    win_gt_mid = [0, 0]
    print(f'[Axis Init Eval] {json.dumps(init_det)}', flush=True)

    a_opt = torch.optim.Adam(actor.parameters(), lr=a.lr)
    c_opt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    roll_steps = a.steps
    nobs_buf = torch.empty((roll_steps, n, obs_dim_eff), device=dev, dtype=torch.float32)
    act_buf = torch.empty((roll_steps, n, ACT_DIM), device=dev, dtype=torch.float32)
    lp_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
    val_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
    nval_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
    rew_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.float32)
    term_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.bool)
    trunc_buf = torch.empty((roll_steps, n), device=dev, dtype=torch.bool)
    dec_buf = torch.ones((roll_steps, n), device=dev, dtype=torch.bool)

    log = (a.out / 'metrics.jsonl').open('a')
    best_score = -999.0
    lr_mult, reverted = 1.0, 0
    it = total_steps = saved_last = 0
    win_surv = [0, 0]

    def save_ckpt(tag: str, it_num: int):
        nonlocal saved_last
        saved_last = it_num
        torch.save(
            dict(
                algo='axis_loco_v1', iteration=it_num, steps=total_steps,
                obs_dim=obs_dim_eff, act_dim=ACT_DIM, alpha_smooth=float(a.alpha_smooth),
                mirror_equivariant=bool(a.mirror_equivariant),
                asym_low_gate=asym_low_gate_cfg,
                arm_kp_scale=float(a.arm_kp_scale),
                arm_kd_scale=float(a.arm_kd_scale),
                elv_kp_scale=float(a.elv_kp_scale),
                supports_roll=bool(roll_enabled),
                actor_state_dict={k: v.detach().cpu() for k, v in actor.state_dict().items()},
                critic_state_dict={k: v.detach().cpu() for k, v in critic.state_dict().items()},
                obs_norm_state_dict={k: v.detach().cpu() for k, v in obs_norm.state_dict().items()},
                amp_disc_state_dict={k: v.detach().cpu() for k, v in amp_disc.state_dict().items()},
                config={k: str(v) for k, v in vars(a).items()},
            ),
            a.out / f'axis-{tag}.pt',
            _use_new_zipfile_serialization=False,
        )

    if (not a.jog_specialist) and (not a.roll_specialist) and (not a.getup_specialist) and (not a.step_over_specialist) and float(init_det['det_surv']) >= 0.70:
        best_score = float(init_det['det_axis_score']) + (8.0 * float(init_det.get('det_getup_rate') or 0.0) if getup_eval_enabled else 0.0)
        save_ckpt('best', 0)
        if init_pp is not None:
            (a.out / 'eval_axis.json').write_text(json.dumps(dict(**init_det, per_profile=init_pp), indent=2))

    def _stagger_getup_horizons() -> None:
        if (a.getup_specialist and (not a.getup_backward_chain)) or a.roll_specialist:
            lo_hz = 64 if a.roll_specialist else 32
            backend.horizons.copy_(torch.from_numpy(rng.integers(lo_hz, a.horizon + 1, size=n)).to(dev, dtype=torch.int64))
    _stagger_getup_horizons()

    try:
        win_gt = [0, 0]
        while time.monotonic() - started < a.seconds and it < a.iterations and not (a.out / 'STOP').exists():
            t0 = time.monotonic()
            if a.getup_specialist:
                if a.getup_backward_chain:
                    getup_assist_ref[0] = 0.0
            actor.eval(); critic.eval(); amp_disc.eval(); run_amp_disc.eval()
            if roll_amp_disc is not None:
                roll_amp_disc.eval()
            if getup_amp_disc is not None:
                getup_amp_disc.eval()
            ef_l, el_l, ey_l, eh_l = [], [], [], []
            gt_has_assist = bool(a.getup_specialist and ((fam_assist_N is not None and float(fam_assist_N.max().item()) > 0.0) or (disc_assist_N is not None and float(disc_assist_N.max().item()) > 0.0) or getup_assist_ref[0] > 0.0 or (tpl_assist_N is not None and float(tpl_assist_N.max().item()) > 0.0)))
            rl_has_assist = bool(a.roll_specialist and roll_assist_N[0] > 0.1)

            for t in range(roll_steps):
                # Smooth + sharp mid-episode command switching + crouch->rise + bounded double-bar roll
                sw = (backend.ticks >= cmd_switch_ticks) & (roll_seq_tick < 0)
                if arena_curr is not None:
                    sw = sw & (arena_curr.world_kind == 0)
                if bool(sw.any()):
                    sw_idx = torch.nonzero(sw, as_tuple=False).flatten()
                    c_sw = _sample_curr(len(sw_idx))
                    if (not a.jog_specialist) and (not a.roll_specialist) and (not a.getup_specialist) and (not a.step_over_specialist):
                        fast_now = cmd4_cur[sw_idx, 0] >= 1.35
                        j2c_m = fast_now & (torch.rand((len(sw_idx),), device=dev) < 0.25)
                        if bool(j2c_m.any()):
                            c_sw[j2c_m] = torch.tensor([0.55, 0.0, 0.0, -0.18], device=dev)
                        crouch_now = cmd4_cur[sw_idx, 3] <= -0.10
                        c2r_m = crouch_now & (torch.rand((len(sw_idx),), device=dev) < 0.35)
                        if bool(c2r_m.any()):
                            n_c2r_s = int(c2r_m.sum())
                            vf_r_s = torch.from_numpy(rng.uniform(0.72, 1.00, size=n_c2r_s).astype(np.float32)).to(dev)
                            c_sw[c2r_m] = torch.stack((vf_r_s, torch.zeros_like(vf_r_s), torch.zeros_like(vf_r_s), torch.zeros_like(vf_r_s)), dim=-1)
                    _init_cmd_rows(sw_idx, c_sw, snap_all=False)
                    cmd_switch_ticks[sw_idx] = backend.ticks[sw_idx] + torch.from_numpy(rng.integers(100, 190, size=len(sw_idx))).to(dev)
                if use_terrain_curr and arena_curr is not None:
                    ar_on = arena_curr.world_kind > 0
                    if bool(ar_on.any()):
                        desc_cue = arena_curr.active_descent_mask(qpos_live) & ar_on
                        step_cue = arena_curr.active_step_mask(qpos_live) & ar_on & (~desc_cue)
                        rgh_cue = arena_curr.active_rough_mask(qpos_live) & ar_on & (~desc_cue)
                        h_ar = torch.where(
                            desc_cue,
                            torch.full_like(cmd4_tgt[:, 3], -0.095),
                            torch.where(step_cue | rgh_cue, torch.full_like(cmd4_tgt[:, 3], 0.054), torch.zeros_like(cmd4_tgt[:, 3])),
                        )
                        vf_ar = torch.where(
                            desc_cue,
                            cmd4_tgt[:, 0].clamp(0.55, 0.75),
                            torch.where(rgh_cue, cmd4_tgt[:, 0].clamp(0.66, 0.92), torch.where(step_cue, cmd4_tgt[:, 0].clamp(0.58, 0.82), cmd4_tgt[:, 0].clamp(0.68, 1.38))),
                        )
                        cmd4_tgt[ar_on, 3] = h_ar[ar_on]
                        cmd4_cur[ar_on, 3] = h_ar[ar_on]
                        cmd4_tgt[ar_on, 0] = vf_ar[ar_on]
                has_bar_tr = (roll_bar_xy[:, 2].abs() + roll_bar_xy[:, 3].abs()) > 0.1
                bar_dx_tr = roll_bar_xy[:, 2] * (roll_bar_xy[:, 0] - qpos_live[:, 0]) + roll_bar_xy[:, 3] * (roll_bar_xy[:, 1] - qpos_live[:, 1])
                if not a.getup_specialist:
                    roll_grace_buf.zero_()
                if a.roll_specialist and bool(has_bar_tr.any()):
                    in_b_tr = has_bar_tr & (bar_dx_tr >= -0.40) & (bar_dx_tr <= 1.35)
                    pre_b_tr = has_bar_tr & (bar_dx_tr > 1.35)
                    post_b_tr = has_bar_tr & (bar_dx_tr < -0.40)
                    if bool(pre_b_tr.any()):
                        cmd4_tgt[pre_b_tr] = torch.tensor([1.80, 0.0, 0.0, 0.0], device=dev)
                        cmd4_cur[pre_b_tr] = cmd4_tgt[pre_b_tr]
                    if bool(in_b_tr.any()):
                        cmd4_tgt[in_b_tr] = torch.tensor([1.80, 0.0, 0.0, -0.23], device=dev)
                        cmd4_cur[in_b_tr] = cmd4_tgt[in_b_tr]
                    if bool(post_b_tr.any()):
                        cmd4_tgt[post_b_tr] = torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev)
                        cmd4_cur[post_b_tr] = cmd4_tgt[post_b_tr]
                    roll_grace_buf.logical_or_(has_bar_tr & (bar_dx_tr <= 1.08) & (backend.ticks < 370) & (~roll_ever_cleared))
                if roll_enabled and bool(((roll_seq_tick >= 0) & (~has_bar_tr)).any()):
                    in_r = (roll_seq_tick >= 0) & (~has_bar_tr)
                    trig_w = in_r & (roll_seq_tick >= 45) & (roll_seq_tick < 100)
                    rec_w = in_r & (roll_seq_tick >= 100) & (roll_seq_tick < 220)
                    done_w = in_r & (roll_seq_tick >= 220)
                    if bool(trig_w.any()):
                        cmd4_tgt[trig_w] = torch.tensor([1.80, 0.0, 0.0, -0.23], device=dev)
                        cmd4_cur[trig_w] = cmd4_tgt[trig_w]
                    if bool(rec_w.any()):
                        cmd4_tgt[rec_w] = torch.tensor([1.05, 0.0, 0.0, 0.0], device=dev)
                        cmd4_cur[rec_w] = cmd4_tgt[rec_w]
                    roll_grace_buf.logical_or_(trig_w | (rec_w & (roll_recov_streak < 15)))
                    roll_seq_tick[in_r] += 1
                    if bool(done_w.any()):
                        roll_seq_tick[done_w] = -1
                        roll_recov_streak[done_w] = 0
                        roll_did_tuck[done_w] = False
                        roll_grace_buf[done_w] = False
                if a.getup_specialist:
                    roll_grace_buf.copy_(getup_active & (~ever_stood_gt) if (a.getup_backward_chain or a.getup_gravity_curriculum or a.getup_height_ladder or (a.getup_discovery and disc_zero_ready[0])) else getup_active)
                cmd4_cur.lerp_(cmd4_tgt, 0.15)
                if gt_has_assist:
                    t_cur_a = backend.ticks.clamp_max(backend.force.shape[1] - 1)
                    pz_a = backend.mechanics['pelvis_height']
                    vdamp_a = 1.0 - (qvel_live[:, 2].float() / (1.50 if disc_assist_N is not None else 0.65)).clamp(0.0, 1.0)
                    if disc_assist_N is not None:
                        f_slot_a = disc_assist_N[world_disc_slot]
                        r_top_a = 0.72 + 0.18 * (f_slot_a / 570.0).clamp(0.0, 1.0)
                        ramp_a = ((r_top_a - pz_a) / 0.24).clamp(0.0, 1.0)
                        f_base_a = (f_slot_a - 80.0 * (1.0 - world_assist_scale)).clamp_min(0.0)
                        fz_a = f_base_a * ramp_a * vdamp_a * getup_active.float()
                    else:
                        ramp_a = ((0.80 - pz_a) / 0.20).clamp(0.0, 1.0)
                        tfade_a = ((250.0 - backend.ticks.float()) / 40.0).clamp(0.0, 1.0)
                        if fam_assist_N is not None:
                            f_base_a = fam_assist_N[world_fam_gt]
                        elif tpl_assist_N is not None:
                            f_base_a = torch.where(world_fallen_local >= 0, tpl_assist_N[world_fallen_local.clamp_min(0)], torch.zeros((n,), device=dev))
                        else:
                            f_base_a = torch.full((n,), float(getup_assist_ref[0]), device=dev)
                        fz_a = (f_base_a * world_assist_scale) * ramp_a * vdamp_a * tfade_a * getup_active.float()
                    backend.force[backend.rows, t_cur_a, 0] = torch.where(getup_active, torch.zeros_like(fz_a), backend.force[backend.rows, t_cur_a, 0])
                    backend.force[backend.rows, t_cur_a, 1] = torch.where(getup_active, torch.zeros_like(fz_a), backend.force[backend.rows, t_cur_a, 1])
                    backend.force[backend.rows, t_cur_a, 2] = torch.where(getup_active, fz_a, backend.force[backend.rows, t_cur_a, 2])
                    backend.force_body[backend.rows, t_cur_a] = torch.where(
                        getup_active,
                        torch.full((n,), body_id['thoracic1'], device=dev, dtype=torch.int64),
                        backend.force_body[backend.rows, t_cur_a],
                    )
                if rl_has_assist:
                    t_cur_r = backend.ticks.clamp_max(backend.force.shape[1] - 1)
                    pz_ra = backend.mechanics['pelvis_height']
                    hz_ra = xpos_live[:, head_id, 2] - floor_z
                    vc_ra = backend.mechanics['com_velocity']
                    vf_ra = roll_bar_xy[:, 2] * vc_ra[:, 0] + roll_bar_xy[:, 3] * vc_ra[:, 1]
                    in_la = has_bar_tr & (~roll_passed_bar) & (bar_dx_tr >= -0.35) & (bar_dx_tr <= 0.95)
                    duck_gate = ((1.25 - hz_ra) / 0.25).clamp(0.0, 1.0)
                    f_eff_r = float(roll_assist_N[0]) * world_assist_scale * in_la.float() * duck_gate
                    f_fwd_r = 0.85 * f_eff_r * (1.0 - (vf_ra / 2.85).clamp(0.0, 1.0))
                    f_z_r = 1.25 * f_eff_r * ((0.80 - pz_ra) / 0.35).clamp(0.0, 1.0) * (1.0 - (qvel_live[:, 2].float() / 1.5).clamp(0.0, 1.0))
                    backend.force[backend.rows, t_cur_r, 0] = roll_bar_xy[:, 2] * f_fwd_r
                    backend.force[backend.rows, t_cur_r, 1] = roll_bar_xy[:, 3] * f_fwd_r
                    backend.force[backend.rows, t_cur_r, 2] = f_z_r
                    backend.force_body[backend.rows, t_cur_r] = body_id['pelvis']
                elif a.roll_specialist:
                    t_cur_r = backend.ticks.clamp_max(backend.force.shape[1] - 1)
                    backend.force[backend.rows, t_cur_r, :] = 0.0

                raw_adj = _adj_raw(raw_cur)
                raw2314 = _raw2314(raw_adj)
                if gt_has_assist:
                    raw2314[getup_active, 2304:2314] = 0.0
                if rl_has_assist:
                    raw2314[:, 2304:2314] = 0.0
                jm = extract_warp_moment(wd, wp, nu=struct.nu, nv=struct.nv)
                fc4 = _fc4()
                with torch.no_grad():
                    obs164, _, _ = compute_axis_obs(
                        raw2314, qpos_live, qvel_live, indep_q_t, indep_d_t,
                        q_def_t, half_rng_t, fc4, a_filt, cmd4_cur,
                    )
                    is_rd_cur = roll_grace_buf | (backend.mechanics['pelvis_height'] < 0.50) | (cmd4_cur[:, 3] < -0.20)
                    # Do NOT mutate prev_fpos_s13 / cx_mem_s13 on actor read — state updates ONCE after backend.step!
                    obs_in, t24_cur, g4_cur = _obs_eff(obs164, is_roll_or_down=is_rd_cur, update_state=False)
                    nobs = obs_norm(obs_in)
                    dist = actor.dist(nobs)
                    a_cmd = dist.sample().clamp(-1.0, 1.0)
                    lp = dist.log_prob(a_cmd)
                    v = critic(nobs)
                    if a.mirror_equivariant and (not use_asym_low_gate):
                        v = 0.5 * (v + critic(nobs[:, op_t] * osgn_t))
                    af_nxt = (1.0 - a.alpha_smooth) * a_filt + a.alpha_smooth * a_cmd
                    q_des = actions_to_qdes(af_nxt, q_def_t, pos_span_t, neg_span_t, jnt_lo_t, jnt_hi_t)
                    act_700 = mapper.pd_targets_to_actions(qpos_live, qvel_live, actlen_live, actvel_live, jm, q_des)
                a_prev_s = a_filt.clone()
                a_filt.copy_(af_nxt)

                obs_next, _, term, trunc = backend.step(act_700)
                sup_nxt = support_tr.update(xpos_live[:, pel_bid, 2], _foot_z4(), floor_z=floor_z)
                ctrl_700 = backend.controls
                up_r = backend.mechanics['upright']
                pz = backend.mechanics['pelvis_height']
                if a.roll_specialist:
                    bar_dx_chk = roll_bar_xy[:, 2] * (roll_bar_xy[:, 0] - qpos_live[:, 0]) + roll_bar_xy[:, 3] * (roll_bar_xy[:, 1] - qpos_live[:, 1])
                    bar_stall = has_bar_tr & (~roll_passed_bar) & (bar_dx_chk > -0.35) & (backend.ticks >= 190)
                    if bool(bar_stall.any()):
                        term = term | bar_stall
                        trunc = trunc & (~term)
                        backend.needs_reset.logical_or_(bar_stall)
                if a.getup_specialist and a.getup_backward_chain and gt_clip_pz_all is not None and gt_clip_up_all is not None:
                    has_seq_pre = getup_active & (~ever_stood_gt) & (world_gt_seq_pos >= 0) & (backend.ticks >= 12)
                    if bool(has_seq_pre.any()):
                        idx_ref_p = world_gt_seq_pos.clamp_min(0)
                        dpz_ref = (pz - gt_clip_pz_all[idx_ref_p]).abs()
                        dup_ref = (up_r - gt_clip_up_all[idx_ref_p]).abs()
                        collapse_gt = has_seq_pre & ((dpz_ref > 0.30) | (dup_ref > 0.70))
                        if bool(collapse_gt.any()):
                            term = term | collapse_gt
                            trunc = trunc & (~term)
                            backend.needs_reset.logical_or_(collapse_gt)
                pz_rel = pz - (sup_nxt - floor_z)
                v_com = backend.mechanics['com_velocity']
                nxt_adj = _adj_raw(obs_next)
                nxt2314 = _raw2314(nxt_adj)
                if gt_has_assist:
                    nxt2314[getup_active, 2304:2314] = 0.0
                if rl_has_assist:
                    nxt2314[:, 2304:2314] = 0.0
                with torch.no_grad():
                    nxt164, _, _ = compute_axis_obs(
                        nxt2314, qpos_live, qvel_live, indep_q_t, indep_d_t,
                        q_def_t, half_rng_t, _fc4(), a_filt, cmd4_cur,
                    )
                    nxt_in, t24_nxt, g4_nxt = _obs_eff(nxt164, is_roll_or_down=(roll_grace_buf | (pz < 0.50) | (cmd4_cur[:, 3] < -0.20)))
                    nnxt = obs_norm(nxt_in)
                    nv = critic(nnxt)
                    if a.mirror_equivariant and (not use_asym_low_gate):
                        nv = 0.5 * (nv + critic(nnxt[:, op_t] * osgn_t))

                phi_c, phi_n = obs164[:, :AMP_FEAT_DIM], nxt164[:, :AMP_FEAT_DIM]
                alive_m = (~term) & (~trunc)
                r_amp = amp_disc.style_reward(phi_c, phi_n)
                r_amp_run = run_amp_disc.style_reward(phi_c, phi_n)
                r_amp_roll = roll_amp_disc.style_reward(phi_c, phi_n) if roll_amp_disc is not None else torch.zeros_like(r_amp)
                r_amp_getup = getup_amp_disc.style_reward(phi_c, phi_n) if getup_amp_disc is not None else torch.zeros_like(r_amp)

                kin_p = compute_heading_rel_kinematics(xpos_live, qpos_live, obs_next, sup_nxt, g_idx)
                c_h, s_h = kin_p['c_h'], kin_p['s_h']
                v_fwd = c_h * v_com[:, 0] + s_h * v_com[:, 1]
                v_lat = -s_h * v_com[:, 0] + c_h * v_com[:, 1]
                wy = obs_next[:, 91]
                vf_ema.lerp_(v_fwd, 0.15)
                vl_ema.lerp_(v_lat, 0.15)
                wy_ema.lerp_(wy, 0.15)

                bar_on = has_bar_tr if a.roll_specialist else torch.zeros_like(has_bar_tr)
                rsi_on = roll_enabled & (~bar_on) & (roll_seq_tick >= 0)
                newly_ever_cleared = torch.zeros_like(bar_on)
                if roll_enabled:
                    past_r_cond = (bar_on & (bar_dx_tr < -0.35)) | (rsi_on & (roll_seq_tick >= 80))
                    ok_rec_step = past_r_cond & (pz >= 0.78) & (up_r >= 0.84)
                    roll_recov_streak.copy_(torch.where(ok_rec_step, roll_recov_streak + 1, torch.zeros_like(roll_recov_streak)))
                    newly_ever_cleared = (~roll_ever_cleared) & bar_on & roll_passed_bar & (roll_recov_streak >= 15)
                    roll_ever_cleared.logical_or_(newly_ever_cleared)
                roll_phase_m = (bar_on & (bar_dx_tr <= 1.05) & (~roll_ever_cleared)) | (rsi_on & (roll_seq_tick >= 45) & (roll_seq_tick < 155))
                roll_trig_m = (bar_on & (bar_dx_tr >= -0.40) & (bar_dx_tr <= 1.05) & (~roll_ever_cleared)) | (rsi_on & (roll_seq_tick >= 45) & (roll_seq_tick < 100))
                roll_recov_m = (bar_on & (bar_dx_tr < -0.40) & (~roll_ever_cleared)) | (rsi_on & (roll_seq_tick >= 95) & (roll_seq_tick < 205))

                pz_tgt = (NOMINAL_PELVIS_Z + cmd4_cur[:, 3]).clamp(0.70, 0.98)
                crouch_m = (cmd4_cur[:, 3] < -0.05) & (cmd4_cur[:, 3] >= -0.20) & (~roll_phase_m)
                step_over_m = (~crouch_m) & (~roll_phase_m) & (cmd4_cur[:, 3] >= 0.030)
                pure_strafe_m = (cmd4_cur[:, 1].abs() > 0.30) & (~roll_phase_m)
                walk_upright = (~crouch_m) & (~pure_strafe_m) & (~roll_phase_m) & (~step_over_m) & (cmd4_cur[:, 0] >= 0.35) & (cmd4_cur[:, 0] <= 1.38)
                run_band = (~crouch_m) & (~pure_strafe_m) & (~roll_phase_m) & (cmd4_cur[:, 0] >= 1.45)
                walk_amp_m = alive_m & walk_upright
                run_amp_m = alive_m & run_band
                if bool(walk_amp_m.any()):
                    fake_ring.add_batch(phi_c[walk_amp_m], phi_n[walk_amp_m])
                if bool(run_amp_m.any()):
                    run_fake_ring.add_batch(phi_c[run_amp_m], phi_n[run_amp_m])
                if roll_fake_ring is not None and bool((alive_m & roll_phase_m).any()):
                    m_rf = alive_m & roll_phase_m
                    roll_fake_ring.add_batch(phi_c[m_rf], phi_n[m_rf])
                if getup_fake_ring is not None and bool((alive_m & getup_active).any()):
                    m_gtf = alive_m & getup_active
                    getup_fake_ring.add_batch(phi_c[m_gtf], phi_n[m_gtf])
                err_h_abs = (pz_rel - pz_tgt).abs()
                err_h_eff = torch.where(
                    step_over_m,
                    (0.84 - pz_rel).clamp_min(0.0) + (pz_rel - 1.02).clamp_min(0.0),
                    torch.where(run_band, (0.87 - pz_rel).clamp_min(0.0) + (pz_rel - 1.04).clamp_min(0.0), err_h_abs),
                )
                r_alive = 1.0 + 0.7 * up_r.clamp(0.0, 1.0).square() + 0.4 * torch.exp(-(err_h_eff / 0.14).square())
                up_target_lo = torch.where(crouch_m | run_band, torch.full_like(up_r, 0.78), torch.full_like(up_r, 0.88))
                up_tol = torch.where(crouch_m | run_band, torch.full_like(up_r, 0.13), torch.full_like(up_r, 0.035))
                r_up = 0.50 * ((up_r - up_target_lo) / 0.12).clamp(0.0, 1.0) + 0.70 * torch.exp(-((1.0 - up_r).clamp_min(0.0) / up_tol).square())
                r_fwd_walk = 10.00 * torch.exp(-((vf_ema - cmd4_cur[:, 0]) / 0.18).square()) + 4.00 * (1.0 - (vf_ema - cmd4_cur[:, 0]).abs() / 0.90).clamp(0.0, 1.0)
                r_fwd_run = 5.50 * torch.exp(-((vf_ema - cmd4_cur[:, 0]) / 0.28).square()) + 3.00 * (1.0 - (vf_ema - cmd4_cur[:, 0]).abs() / 1.20).clamp(0.0, 1.0)
                r_fwd = torch.where(run_band, r_fwd_run, r_fwd_walk)
                crouch_straight = crouch_m & (cmd4_cur[:, 1].abs() < 0.05)
                r_lat = (
                    3.20 * torch.exp(-((vl_ema - cmd4_cur[:, 1]) / 0.22).square())
                    + 2.50 * (1.0 - (vl_ema - cmd4_cur[:, 1]).abs() / 0.90).clamp(0.0, 1.0)
                    - 0.80 * pure_strafe_m.float() * wy.abs()
                    - 4.00 * crouch_straight.float() * vl_ema.abs()
                )
                turn_active = walk_upright & (cmd4_cur[:, 2].abs() >= 0.15) & (cmd4_cur[:, 1].abs() < 0.10)
                straight_m = (cmd4_cur[:, 2].abs() < 0.05) & (cmd4_cur[:, 1].abs() < 0.10)
                r_yaw = (
                    16.00 * torch.exp(-((wy_ema - cmd4_cur[:, 2]) / 0.25).square())
                    + 8.00 * (1.0 - (wy_ema - cmd4_cur[:, 2]).abs() / 1.30).clamp(0.0, 1.0)
                    - 10.00 * (wy_ema - cmd4_cur[:, 2]).abs().clamp_max(1.50)
                    - 8.00 * (wy - cmd4_cur[:, 2]).abs().clamp_max(1.50)
                    - 14.00 * (wy.abs() - (cmd4_cur[:, 2].abs() + 0.30)).clamp_min(0.0)
                    - 12.00 * straight_m.float() * wy_ema.abs()
                    + turn_active.float() * (
                        3.50 * torch.exp(-(v_lat / 0.14).square())
                        - 8.00 * v_lat.abs().clamp_max(1.20)
                        - 6.00 * torch.atan2(v_lat.abs(), v_fwd.clamp_min(0.15)).clamp_max(1.20)
                    )
                )
                h_lin_w = torch.where(crouch_m, torch.full_like(err_h_eff, -48.0), torch.full_like(err_h_eff, -12.0))
                r_height = (
                    5.00 * torch.exp(-(err_h_eff / 0.045).square())
                    + 4.00 * torch.exp(-(err_h_eff / 0.13).square())
                    + h_lin_w * err_h_eff.clamp_max(0.26)
                )
                r_height = torch.where(run_band, -25.0 * (0.84 - pz_rel).clamp_min(0.0), r_height)
                r_height = torch.where(step_over_m, -25.0 * (0.84 - pz_rel).clamp_min(0.0), r_height)
                d_c = (-cmd4_cur[:, 3] / 0.20).clamp(0.0, 1.10)
                q_ind_live = qpos_live[:, indep_q_t].float()
                k_r, k_l = q_ind_live[:, i_knee_r], q_ind_live[:, i_knee_l]
                h_r, h_l = q_ind_live[:, i_hip_r], q_ind_live[:, i_hip_l]
                a_r, a_l = q_ind_live[:, i_ank_r], q_ind_live[:, i_ank_l]
                k_min = torch.minimum(k_r, k_l)
                h_min = torch.minimum(h_r, h_l)
                k_tgt = 0.40 + 0.95 * d_c
                h_tgt = 0.45 + 0.85 * d_c
                a_tgt = 0.00 + 0.35 * d_c
                r_crouch_kin = crouch_m.float() * (
                    2.0 * torch.exp(-((k_r - k_tgt) / 0.35).square())
                    + 2.0 * torch.exp(-((k_l - k_tgt) / 0.35).square())
                    + 1.5 * torch.exp(-((h_r - h_tgt) / 0.35).square())
                    + 1.5 * torch.exp(-((h_l - h_tgt) / 0.35).square())
                    + 1.0 * torch.exp(-((a_r - a_tgt) / 0.25).square())
                    + 1.0 * torch.exp(-((a_l - a_tgt) / 0.25).square())
                    + 5.5 * ((k_min - 0.35).clamp(0.0, 0.95) + (h_min - 0.35).clamp(0.0, 0.90))
                )
                stand_m = ((cmd4_cur[:, 0].abs() < 0.08) & (cmd4_cur[:, 1].abs() < 0.08) & (cmd4_cur[:, 2].abs() < 0.10)).float()
                r_stand_base = stand_m * (
                    3.5 * torch.exp(-(v_fwd / 0.08).square())
                    + 2.5 * torch.exp(-(v_lat / 0.08).square())
                    + 2.0 * torch.exp(-(wy / 0.10).square())
                    + 0.8 * torch.exp(-((kin_p['tr_fwd'] - kin_p['tl_fwd']).abs() / 0.15).square())
                    - 6.0 * (v_fwd.abs() + v_lat.abs()).clamp_max(0.80)
                )
                r_hdl = 0.35 * torch.exp(-(kin_p['hd_l'] / 0.045).square())
                hd_f = kin_p['hd_f']
                imp_recent = (
                    (raw2314[:, 2304:2307].norm(dim=-1) > 10.0)
                    | (raw2314[:, 2307:2310].norm(dim=-1) > 0.08)
                )
                foot_mid_pre = 0.25 * (xpos_live[:, tr_id] + xpos_live[:, cr_id] + xpos_live[:, tl_id] + xpos_live[:, cl_id])
                dcom_pre = com_live - foot_mid_pre
                dcom_fwd_p = c_h * dcom_pre[:, 0] + s_h * dcom_pre[:, 1]
                dcom_lat_p = -s_h * dcom_pre[:, 0] + c_h * dcom_pre[:, 1]
                off_bal = (up_r < 0.87) | ((dcom_fwd_p + 0.18 * (v_fwd - cmd4_cur[:, 0])).abs() > 0.22) | (dcom_lat_p.abs() > 0.16)
                recov_m = (~crouch_m) & (~roll_phase_m) & (imp_recent | off_bal)
                steady_m = (~recov_m).float()
                v_cmd_xy = torch.stack((
                    c_h * cmd4_cur[:, 0] - s_h * cmd4_cur[:, 1],
                    s_h * cmd4_cur[:, 0] + c_h * cmd4_cur[:, 1],
                ), dim=-1)
                tau_capt = torch.sqrt((pz_rel.clamp(0.45, 1.05)) / 9.81).unsqueeze(-1)
                x_capt_xy = com_live[:, :2] + tau_capt * (v_com[:, :2] - v_cmd_xy)
                d_capt_r = (kin_p['cur_tr'][:, :2] - x_capt_xy).norm(dim=-1)
                d_capt_l = (kin_p['cur_tl'][:, :2] - x_capt_xy).norm(dim=-1)
                r_is_closer = d_capt_r <= d_capt_l
                d_capt_min = torch.where(r_is_closer, d_capt_r, d_capt_l)
                capt_planted = torch.where(r_is_closer, (torch.minimum(kin_p['hr_toe'], kin_p['hc_r']) < 0.038).float(), (torch.minimum(kin_p['hl_toe'], kin_p['hc_l']) < 0.038).float())
                r_capture_step = recov_m.float() * (
                    4.5 * (0.35 + 0.65 * capt_planted) * torch.exp(-(d_capt_min / 0.22).square())
                    - 4.0 * (d_capt_min - 0.35).clamp_min(0.0)
                    + 1.5 * up_r.clamp(0.0, 1.0)
                )
                r_hdf = ((~crouch_m) & (~run_band)).float() * (
                    1.80 * (1.0 - (hd_f + 0.044).abs() / 0.18).clamp(0.0, 1.0)
                    + 2.20 * torch.exp(-((hd_f + 0.044) / 0.032).square())
                    - 28.0 * walk_upright.float() * steady_m * (hd_f + 0.026).clamp_min(0.0)
                ) + run_band.float() * 1.20 * torch.exp(-((hd_f - 0.02) / 0.09).square())
                early_start_m = ((~crouch_m) & (backend.ticks < 55)).float()
                r_early_start = early_start_m * (
                    -10.0 * (0.89 - pz_rel).clamp_min(0.0)
                    - 3.0 * (-0.35 - v_com[:, 2]).clamp_min(0.0)
                    - 6.0 * ((-0.08 - hd_f).clamp_min(0.0) + (hd_f - 0.06).clamp_min(0.0))
                )

                r_st_now = torch.minimum(kin_p['hr_toe'], kin_p['hc_r']) < 0.038
                l_st_now = torch.minimum(kin_p['hl_toe'], kin_p['hc_l']) < 0.038
                r_td_now = r_st_now & (~prev_r_st)
                l_td_now = l_st_now & (~prev_l_st)
                r_lo_now = (~r_st_now) & prev_r_st
                l_lo_now = (~l_st_now) & prev_l_st
                r_air_pre = r_air_t.clone()
                l_air_pre = l_air_t.clone()
                r_last_air.copy_(torch.where(r_td_now & (r_air_pre >= 0.14), r_air_pre.clamp(0.14, 0.85), r_last_air))
                l_last_air.copy_(torch.where(l_td_now & (l_air_pre >= 0.14), l_air_pre.clamp(0.14, 0.85), l_last_air))
                r_last_st_dur.copy_(torch.where(r_lo_now & (r_st_t >= 0.12), r_st_t.clamp(0.12, 1.20), r_last_st_dur))
                l_last_st_dur.copy_(torch.where(l_lo_now & (l_st_t >= 0.12), l_st_t.clamp(0.12, 1.20), l_last_st_dur))
                tf_cur = backend.ticks.float()
                dt_lr_now = (tf_cur - last_l_td_tick) * 0.02
                dt_rl_now = (tf_cur - last_r_td_tick) * 0.02
                dt_lr_ema.copy_(torch.where(r_td_now & (last_l_td_tick > 0.5) & (dt_lr_now >= 0.15) & (dt_lr_now <= 1.00), 0.70 * dt_lr_ema + 0.30 * dt_lr_now, dt_lr_ema))
                dt_rl_ema.copy_(torch.where(l_td_now & (last_r_td_tick > 0.5) & (dt_rl_now >= 0.15) & (dt_rl_now <= 1.00), 0.70 * dt_rl_ema + 0.30 * dt_rl_now, dt_rl_ema))
                last_r_td_tick.copy_(torch.where(r_td_now, tf_cur, last_r_td_tick))
                last_l_td_tick.copy_(torch.where(l_td_now, tf_cur, last_l_td_tick))
                td_sp_now = (kin_p['tr_fwd'] - kin_p['tl_fwd']).clamp(-1.2, 1.2)
                r_td_stride.copy_(torch.where(r_td_now & (td_sp_now > 0.15), td_sp_now, r_td_stride))
                l_td_stride.copy_(torch.where(l_td_now & ((-td_sp_now) > 0.15), -td_sp_now, l_td_stride))
                r_air_t.copy_(torch.where(r_st_now, torch.zeros_like(r_air_t), r_air_t + 0.02))
                l_air_t.copy_(torch.where(l_st_now, torch.zeros_like(l_air_t), l_air_t + 0.02))
                r_st_t.copy_(torch.where(r_st_now, r_st_t + 0.02, torch.zeros_like(r_st_t)))
                l_st_t.copy_(torch.where(l_st_now, l_st_t + 0.02, torch.zeros_like(l_st_t)))
                prev_r_st.copy_(r_st_now)
                prev_l_st.copy_(l_st_now)
                r_only_now = (r_st_now & (~l_st_now)).float()
                l_only_now = (l_st_now & (~r_st_now)).float()
                foot_mid_live = 0.25 * (xpos_live[:, tr_id] + xpos_live[:, cr_id] + xpos_live[:, tl_id] + xpos_live[:, cl_id])
                dcom_live = com_live - foot_mid_live
                com_lat_live = -s_h * dcom_live[:, 0] + c_h * dcom_live[:, 1]
                com_l_frac_ema.lerp_((com_lat_live > 0.0).float(), 0.02)
                com_lat_mean_ema.lerp_(com_lat_live, 0.02)
                pz_r_ema.copy_(torch.where(r_only_now > 0.5, pz_r_ema + 0.08 * (pz - pz_r_ema), pz_r_ema))
                pz_l_ema.copy_(torch.where(l_only_now > 0.5, pz_l_ema + 0.08 * (pz - pz_l_ema), pz_l_ema))
                hip_r_max.copy_(torch.maximum(h_r, hip_r_max * 0.992 + h_r * 0.008))
                hip_l_max.copy_(torch.maximum(h_l, hip_l_max * 0.992 + h_l * 0.008))
                dv_fwd = ((v_fwd - prev_vf_live) * 50.0).clamp(-15.0, 15.0)
                r_ss_ema.lerp_(r_only_now, 0.03)
                l_ss_ema.lerp_(l_only_now, 0.03)
                r_acc_ema.copy_(torch.where(r_only_now > 0.5, r_acc_ema + 0.08 * (dv_fwd - r_acc_ema), r_acc_ema))
                l_acc_ema.copy_(torch.where(l_only_now > 0.5, l_acc_ema + 0.08 * (dv_fwd - l_acc_ema), l_acc_ema))
                prev_vf_live.copy_(v_fwd)

                both_off = ((torch.minimum(kin_p['hr_toe'], kin_p['hc_r']) > 0.042) & (torch.minimum(kin_p['hl_toe'], kin_p['hc_l']) > 0.042)).float()
                both_on = (r_st_now & l_st_now).float()
                flight_ema.lerp_(both_off, 0.03)
                dbl_st_ema.lerp_(both_on, 0.03)
                pz_pk_run.copy_(torch.maximum(pz, pz_pk_run * 0.985 + pz * 0.015))
                r_heel28_ema.lerp_((kin_p['hc_r'] < 0.028).float(), 0.02)
                l_heel28_ema.lerp_((kin_p['hc_l'] < 0.028).float(), 0.02)
                min_h28 = torch.minimum(r_heel28_ema, l_heel28_ema)

                pel_p = xpos_live[:, g_idx['pelv_id']]
                hr_rel_p = xpos_live[:, g_idx['hr_id']] - pel_p
                hl_rel_p = xpos_live[:, g_idx['hl_id']] - pel_p
                uln_r_rel = xpos_live[:, g_idx['uln_r_id']] - pel_p
                uln_l_rel = xpos_live[:, g_idx['uln_l_id']] - pel_p
                hr_lat = -s_h * hr_rel_p[:, 0] + c_h * hr_rel_p[:, 1]
                hl_lat = -s_h * hl_rel_p[:, 0] + c_h * hl_rel_p[:, 1]
                uln_r_lat = -s_h * uln_r_rel[:, 0] + c_h * uln_r_rel[:, 1]
                uln_l_lat = -s_h * uln_l_rel[:, 0] + c_h * uln_l_rel[:, 1]
                hum_diff = xpos_live[:, g_idx['hum_r_id']] - xpos_live[:, g_idx['hum_l_id']]
                sh_twist = c_h * hum_diff[:, 0] + s_h * hum_diff[:, 1]
                sh_twist_max.copy_(torch.maximum(sh_twist, sh_twist_max * 0.992 + sh_twist * 0.008))
                sh_twist_min.copy_(torch.minimum(sh_twist, sh_twist_min * 0.992 + sh_twist * 0.008))
                sh_twist_span = (sh_twist_max - sh_twist_min).clamp(0.0, 0.30)

                nat = sym_tracker.update_and_reward(kin_p, backend.ticks, DEFAULT_NATURAL_GAIT_TARGETS)
                upright_loco = (~crouch_m) & (cmd4_cur[:, 0] > 0.45) & (cmd4_cur[:, 1].abs() < 0.20)
                upright_arm_m = (~crouch_m) & (~pure_strafe_m) & (cmd4_cur[:, 0] >= 0.30)
                ticks_ok = (backend.ticks >= 50).float()

                reach_asym = (sym_tracker.tr_max_fwd - sym_tracker.tl_max_fwd).abs()
                push_asym = (sym_tracker.tr_min_fwd - sym_tracker.tl_min_fwd).abs()
                ss_asym = (r_ss_ema - l_ss_ema).abs()
                acc_asym = (r_acc_ema - l_acc_ema).abs()
                r_land_w = (kin_p['tr_fwd'] >= -0.02) & (torch.minimum(kin_p['hr_toe'], kin_p['hc_r']) < 0.038)
                l_land_w = (kin_p['tl_fwd'] >= -0.02) & (torch.minimum(kin_p['hl_toe'], kin_p['hc_l']) < 0.038)
                r_tip_p = (kin_p['hc_r'] - kin_p['hr_toe'] - 0.005).clamp(0.0, 0.14)
                l_tip_p = (kin_p['hc_l'] - kin_p['hl_toe'] - 0.005).clamp(0.0, 0.14)
                r_heel_strict = (
                    2.40 * (min_h28 / 0.38).clamp(0.0, 1.0)
                    - 3.00 * (0.30 - min_h28).clamp_min(0.0)
                    - 12.0 * (r_land_w.float() * r_tip_p + l_land_w.float() * l_tip_p)
                )
                r_thrust_sym = upright_loco.float() * (
                    1.80 * torch.exp(-(reach_asym / 0.045).square())
                    + 1.80 * torch.exp(-(push_asym / 0.045).square())
                    + 2.40 * torch.exp(-(ss_asym / 0.040).square())
                    + 1.80 * torch.exp(-(acc_asym / 0.45).square())
                    - 6.0 * (ss_asym - 0.04).clamp_min(0.0)
                ) + walk_upright.float() * (1.80 * nat['r_heel_sym'] + 1.60 * nat['r_flat_foot'] + 0.60 * nat['r_stance_sym'] + r_heel_strict)

                hand_mean_fwd = 0.5 * (kin_p['hr_fwd'] + kin_p['hl_fwd'])
                arm_span_r = (sym_tracker.hr_max_fwd - sym_tracker.hr_min_fwd).clamp(0.0, 0.90)
                arm_span_l = (sym_tracker.hl_max_fwd - sym_tracker.hl_min_fwd).clamp(0.0, 0.90)
                arm_min_span = torch.minimum(arm_span_r, arm_span_l)
                arm_span_asym = (arm_span_r - arm_span_l).abs()
                arm_back_r = (-sym_tracker.hr_min_fwd / 0.22).clamp(0.0, 1.0)
                arm_back_l = (-sym_tracker.hl_min_fwd / 0.22).clamp(0.0, 1.0)
                arm_fwd_r = (sym_tracker.hr_max_fwd / 0.24).clamp(0.0, 1.0)
                arm_fwd_l = (sym_tracker.hl_max_fwd / 0.24).clamp(0.0, 1.0)
                shp_r, shp_l = kin_p['sh_pitch_r'], kin_p['sh_pitch_l']
                shp_r_max.copy_(torch.maximum(shp_r, shp_r_max * 0.992 + shp_r * 0.008))
                shp_r_min.copy_(torch.minimum(shp_r, shp_r_min * 0.992 + shp_r * 0.008))
                shp_l_max.copy_(torch.maximum(shp_l, shp_l_max * 0.992 + shp_l * 0.008))
                shp_l_min.copy_(torch.minimum(shp_l, shp_l_min * 0.992 + shp_l * 0.008))
                shp_min_span = torch.minimum((shp_r_max - shp_r_min).clamp(0.0, 55.0), (shp_l_max - shp_l_min).clamp(0.0, 55.0))
                foot_phase = ((kin_p['tr_fwd'] - kin_p['tl_fwd']) / 0.45).clamp(-1.0, 1.0)
                r_shp_track_walk = (
                    3.00 * torch.exp(-((shp_r + 28.0 * foot_phase) / 14.0).square())
                    + 3.00 * torch.exp(-((shp_l - 28.0 * foot_phase) / 14.0).square())
                    + 1.20 * torch.exp(-((shp_r + shp_l) / 10.0).square())
                )
                r_shp_track_run = (
                    10.00 * torch.exp(-((shp_r + 50.0 * foot_phase) / 16.0).square())
                    + 10.00 * torch.exp(-((shp_l - 50.0 * foot_phase) / 16.0).square())
                    + 3.00 * torch.exp(-((shp_r + shp_l) / 12.0).square())
                )

                r_hand_hang_walk = 0.50 * (
                    torch.exp(-((kin_p['hr_z'] + 0.10) / 0.10).square())
                    + torch.exp(-((kin_p['hl_z'] + 0.10) / 0.10).square())
                )
                r_hand_neutral_walk = (
                    1.50 * torch.exp(-((hand_mean_fwd + 0.02) / 0.07).square())
                    - 8.0 * (hand_mean_fwd - 0.06).clamp_min(0.0)
                )
                r_elb_walk_relax = 0.65 * (
                    torch.exp(-((kin_p['elb_r'] - 0.24) / 0.20).square())
                    + torch.exp(-((kin_p['elb_l'] - 0.24) / 0.20).square())
                ) - 2.0 * ((kin_p['elb_r'] - 0.55).clamp_min(0.0) + (kin_p['elb_l'] - 0.55).clamp_min(0.0))
                sh_abd_r, sh_abd_l = kin_p['sh_abd_r'], kin_p['sh_abd_l']
                sh_abd_r_max.copy_(torch.maximum(sh_abd_r, sh_abd_r_max * 0.992 + sh_abd_r * 0.008))
                sh_abd_r_min.copy_(torch.minimum(sh_abd_r, sh_abd_r_min * 0.992 + sh_abd_r * 0.008))
                sh_abd_l_max.copy_(torch.maximum(sh_abd_l, sh_abd_l_max * 0.992 + sh_abd_l * 0.008))
                sh_abd_l_min.copy_(torch.minimum(sh_abd_l, sh_abd_l_min * 0.992 + sh_abd_l * 0.008))
                hr_out = -hr_lat
                hl_out = hl_lat
                hr_out_max.copy_(torch.maximum(hr_out, hr_out_max * 0.992 + hr_out * 0.008))
                hr_out_min.copy_(torch.minimum(hr_out, hr_out_min * 0.992 + hr_out * 0.008))
                hl_out_max.copy_(torch.maximum(hl_out, hl_out_max * 0.992 + hl_out * 0.008))
                hl_out_min.copy_(torch.minimum(hl_out, hl_out_min * 0.992 + hl_out * 0.008))
                sh_abd_span_max = torch.maximum((sh_abd_r_max - sh_abd_r_min).clamp(0.0, 60.0), (sh_abd_l_max - sh_abd_l_min).clamp(0.0, 60.0))
                hand_out_span_max = torch.maximum((hr_out_max - hr_out_min).clamp(0.0, 0.80), (hl_out_max - hl_out_min).clamp(0.0, 0.80))

                r_arm_free_walk = ticks_ok * (
                    3.00 * (arm_min_span / 0.65).clamp(0.0, 1.25)
                    + 4.20 * (shp_min_span / 34.0).clamp(0.0, 1.35)
                    + 0.60 * torch.exp(-(arm_span_asym / 0.09).square())
                    + 1.30 * (arm_back_r + arm_back_l)
                    + 0.65 * (arm_fwd_r + arm_fwd_l)
                )
                r_arm_tuck_walk = walk_upright.float() * (
                    r_hand_hang_walk + r_hand_neutral_walk + r_shp_track_walk
                    + 4.00 * (torch.exp(-((hr_lat.abs() - 0.24) / 0.05).square()) + torch.exp(-((hl_lat.abs() - 0.24) / 0.05).square()))
                    - 38.0 * ((hr_lat.abs() - 0.25).clamp_min(0.0) + (hl_lat.abs() - 0.25).clamp_min(0.0))
                    - 18.0 * ((uln_r_lat.abs() - 0.24).clamp_min(0.0) + (uln_l_lat.abs() - 0.24).clamp_min(0.0))
                    - 0.30 * ((sh_abd_r - 20.0).clamp_min(0.0) + (sh_abd_l - 20.0).clamp_min(0.0))
                    - 0.45 * ticks_ok * (sh_abd_span_max - 11.0).clamp_min(0.0)
                    - 25.0 * ticks_ok * (hand_out_span_max - 0.08).clamp_min(0.0)
                )

                r_hand_neutral_jog = (
                    2.00 * torch.exp(-((hand_mean_fwd - 0.04) / 0.10).square())
                    - 14.0 * (hand_mean_fwd - 0.14).clamp_min(0.0)
                )
                r_arm_tuck_run = run_band.float() * (
                    r_hand_neutral_jog + r_shp_track_run
                    - 26.0 * ((hr_lat.abs() - 0.25).clamp_min(0.0) + (hl_lat.abs() - 0.25).clamp_min(0.0))
                    - 16.0 * ((uln_r_lat.abs() - 0.25).clamp_min(0.0) + (uln_l_lat.abs() - 0.25).clamp_min(0.0))
                    - 0.30 * ((sh_abd_r - 26.0).clamp_min(0.0) + (sh_abd_l - 26.0).clamp_min(0.0))
                    - 0.40 * ticks_ok * (sh_abd_span_max - 24.0).clamp_min(0.0)
                    - 20.0 * ticks_ok * (hand_out_span_max - 0.15).clamp_min(0.0)
                )
                r_arm_tuck = r_arm_tuck_walk + r_arm_tuck_run
                r_elb_run = 6.00 * (
                    torch.exp(-((kin_p['elb_r'] - 1.55) / 0.35).square())
                    + torch.exp(-((kin_p['elb_l'] - 1.55) / 0.35).square())
                ) - 12.0 * ((1.20 - kin_p['elb_r']).clamp_min(0.0) + (1.20 - kin_p['elb_l']).clamp_min(0.0))
                r_arm_free_jog = ticks_ok * (
                    10.00 * (arm_min_span / 0.55).clamp(0.0, 1.30)
                    + 14.00 * (shp_min_span / 52.0).clamp(0.0, 1.35)
                    + 1.00 * torch.exp(-(arm_span_asym / 0.09).square())
                    + 5.00 * ((-sym_tracker.hr_min_fwd / 0.10).clamp(0.0, 1.0) + (-sym_tracker.hl_min_fwd / 0.10).clamp(0.0, 1.0))
                )
                r_arm_dyn = (
                    walk_upright.float() * (r_elb_walk_relax + 1.80 * nat['r_arm_swing'] + r_arm_free_walk)
                    + run_band.float() * (r_elb_run + 2.40 * nat['r_arm_swing'] + r_arm_free_jog)
                )
                r_waist_twist = upright_arm_m.float() * (
                    1.60 * ((sh_twist * (kin_p['tl_fwd'] - kin_p['tr_fwd'])) / 0.04).clamp(-0.5, 1.0)
                    + 1.80 * torch.exp(-((sh_twist_span - 0.15) / 0.045).square()) * ticks_ok
                    - 14.0 * (sh_twist_span - 0.19).clamp_min(0.0) * ticks_ok
                )
                foot_fwd_min = torch.minimum(sym_tracker.tr_max_fwd, sym_tracker.tl_max_fwd)
                min_foot_z = torch.minimum(torch.minimum(kin_p['hr_toe'], kin_p['hc_r']), torch.minimum(kin_p['hl_toe'], kin_p['hc_l']))
                r_run_flight = run_band.float() * (
                    10.00 * ((pz_pk_run - 0.90) / 0.08).clamp(0.0, 1.3)
                    + 4.50 * ((pz - 0.90) / 0.07).clamp(0.0, 1.3)
                    - 3.50 * (0.90 - pz).clamp_min(0.0) / 0.06
                    + 4.50 * (v_com[:, 2].abs() / 0.55).clamp(0.0, 1.2)
                    + 8.50 * (r_only_now + l_only_now) * (v_com[:, 2] / 0.45).clamp(0.0, 1.4)
                    + 90.0 * min_foot_z.clamp(0.0, 0.10)
                    + 45.0 * both_off
                    - 25.00 * both_on
                    + ticks_ok * (
                        28.00 * (flight_ema / 0.22).clamp(0.0, 1.3)
                        - 25.0 * (0.15 - flight_ema).clamp_min(0.0)
                        + 3.50 * (foot_fwd_min / 0.34).clamp(0.0, 1.1)
                        + 2.00 * torch.exp(-((r_ss_ema - l_ss_ema) / 0.045).square())
                        + 2.50 * ((torch.maximum(k_r, k_l) - 0.80) / 0.45).clamp(0.0, 1.0)
                        + 2.00 * ((torch.minimum(sym_tracker.hr_lift_pk, sym_tracker.hl_lift_pk) - 0.08) / 0.08).clamp(0.0, 1.0)
                    )
                )

                stride_t_cur = 0.04 * sym_tracker.half_stride_ema
                air_min = torch.minimum(r_last_air, l_last_air)
                td_stride_min = torch.minimum(r_td_stride, l_td_stride)
                tgt_td_stride = (0.42 + 0.20 * cmd4_cur[:, 0]).clamp(0.45, 0.72)
                vel_ok = torch.exp(-((vf_ema - cmd4_cur[:, 0]) / 0.30).square())
                vel_yaw_ok = vel_ok * torch.exp(-((wy_ema - cmd4_cur[:, 2]) / 0.35).square())
                turn_boost = torch.where(walk_upright & (cmd4_cur[:, 2].abs() >= 0.20), torch.full_like(stride_t_cur, 1.60), torch.ones_like(stride_t_cur))
                r_cad_wide = ticks_ok * steady_m * turn_boost * (
                    10.00 * vel_yaw_ok * torch.exp(-((stride_t_cur - 1.06) / 0.18).square())
                    - 22.00 * (0.96 - stride_t_cur).clamp_min(0.0)
                )
                r_air_walk = ticks_ok * steady_m * turn_boost * (
                    3.00 * vel_yaw_ok * torch.exp(-((air_min - 0.42) / 0.11).square())
                    - 5.00 * (0.33 - air_min).clamp_min(0.0)
                    + 3.00 * vel_yaw_ok * torch.exp(-((td_stride_min - tgt_td_stride) / 0.12).square())
                    - 4.00 * (0.45 - td_stride_min).clamp_min(0.0)
                    - 2.00 * (dbl_st_ema - 0.34).clamp_min(0.0)
                )
                r_td_imp = ticks_ok * steady_m * turn_boost * vel_yaw_ok * (
                    r_td_now.float() * (8.0 * (r_air_pre - 0.28).clamp(-0.18, 0.22) + 32.0 * (kin_p['tr_fwd'] - 0.21).clamp(-0.15, 0.25))
                    + l_td_now.float() * (8.0 * (l_air_pre - 0.28).clamp(-0.18, 0.22) + 32.0 * (kin_p['tl_fwd'] - 0.21).clamp(-0.15, 0.25))
                )
                r_swing_reach = (~step_over_m).float() * vel_yaw_ok * (
                    (~r_st_now).float() * 4.50 * ((kin_p['tr_fwd'] - 0.05) / 0.28).clamp(0.0, 1.2)
                    + (~l_st_now).float() * 4.50 * ((kin_p['tl_fwd'] - 0.05) / 0.28).clamp(0.0, 1.2)
                )
                r_stride_reach = ticks_ok * steady_m * vel_yaw_ok * (~step_over_m).float() * (
                    14.00 * (foot_fwd_min / 0.34).clamp(0.0, 1.15)
                    - 32.0 * (0.26 - foot_fwd_min).clamp_min(0.0)
                ) + steady_m * r_swing_reach
                r_spread = 3.00 * ((kin_p['tr_fwd'] - kin_p['tl_fwd']).abs() / 0.55).clamp(0.0, 1.1)
                span_r_cur = (sym_tracker.tr_max_fwd - sym_tracker.tr_min_fwd).clamp(0.0, 1.2)
                span_l_cur = (sym_tracker.tl_max_fwd - sym_tracker.tl_min_fwd).clamp(0.0, 1.2)
                r_span_long = ticks_ok * steady_m * 5.00 * (torch.minimum(span_r_cur, span_l_cur) / 0.95).clamp(0.0, 1.0) + r_stride_reach

                walk_band = (
                    (cmd4_cur[:, 0] >= 0.45) & (cmd4_cur[:, 0] < 1.35)
                    & (cmd4_cur[:, 1].abs() < 0.15)
                    & (cmd4_cur[:, 2].abs() < 0.15)
                    & (cmd4_cur[:, 3].abs() < 0.04)
                ).float()
                r_bilat_sym = ticks_ok * steady_m * upright_loco.float() * vel_yaw_ok * (
                    2.50 * torch.exp(-((com_l_frac_ema - 0.50) / 0.07).square())
                    - 10.0 * ((com_l_frac_ema - 0.50).abs() - 0.06).clamp_min(0.0)
                    + 2.00 * torch.exp(-(com_lat_mean_ema / 0.015).square())
                    + 2.50 * torch.exp(-((dt_rl_ema - dt_lr_ema) / 0.045).square())
                    - 12.0 * ((dt_rl_ema - dt_lr_ema).abs() - 0.04).clamp_min(0.0)
                    + 2.00 * torch.exp(-((r_last_st_dur - l_last_st_dur) / 0.06).square())
                    - 8.0 * ((r_last_st_dur - l_last_st_dur).abs() - 0.05).clamp_min(0.0)
                    + 2.00 * torch.exp(-((pz_r_ema - pz_l_ema) / 0.008).square())
                    + 2.00 * torch.exp(-((r_td_stride - l_td_stride) / 0.05).square())
                    + 1.50 * torch.exp(-((hip_r_max - hip_l_max) / 0.08).square())
                )
                r_nat_walk = walk_band * (
                    2.50 * nat['r_sym'] + 5.00 * nat['r_stance_sym']
                    + 1.00 * nat['r_heel_sym'] + 0.80 * nat['r_flat_foot'] + 2.00 * nat['r_cadence']
                ) + walk_upright.float() * (
                    1.60 * nat['r_swing_clear']
                    + r_cad_wide + r_air_walk + r_td_imp + r_span_long + r_spread + turn_boost * (1.20 * nat['r_cadence'] + 0.80 * nat['r_sym'] + 0.80 * nat['r_stance_sym'])
                ) + r_bilat_sym + r_arm_tuck + r_arm_dyn + r_waist_twist + r_run_flight

                cur_tr, cur_tl = kin_p['cur_tr'], kin_p['cur_tl']
                hr_toe, hl_toe = kin_p['hr_toe'], kin_p['hl_toe']
                r_low = ((hr_toe < 0.044) | (kin_p['hc_r'] < 0.044)) & (kin_p['tr_fwd'] > -0.12) & (kin_p['tr_fwd'] < 0.16)
                l_low = ((hl_toe < 0.044) | (kin_p['hc_l'] < 0.044)) & (kin_p['tl_fwd'] > -0.12) & (kin_p['tl_fwd'] < 0.16)
                vr_spd = torch.linalg.vector_norm((cur_tr[:, :2] - prev_toes_r[:, :2]) * 50.0, dim=1)
                vl_spd = torch.linalg.vector_norm((cur_tl[:, :2] - prev_toes_l[:, :2]) * 50.0, dim=1)
                drag_coef = torch.where(walk_band > 0.5, torch.full_like(vr_spd, -1.80), torch.where(walk_upright, torch.full_like(vr_spd, -1.60), torch.full_like(vr_spd, -0.75)))
                drag_pen = drag_coef * (
                    r_low.float() * (vr_spd - 0.25).clamp(0.0, 2.5)
                    + l_low.float() * (vl_spd - 0.25).clamp(0.0, 2.5)
                )
                smooth_eff = (
                    -0.025 * (a_filt - a_prev_s).square().mean(dim=1)
                    - 0.035 * ctrl_700.square().mean(dim=1)
                    - 0.05 * upright_arm_m.float() * ctrl_700[:, arm_m_idx].square().mean(dim=1)
                    - 0.04 * upright_arm_m.float() * (a_filt[:, arm_dof_idx] - a_prev_s[:, arm_dof_idx]).square().mean(dim=1)
                )

                amp_w = torch.where(
                    crouch_m | run_band | pure_strafe_m | roll_phase_m | step_over_m | (cmd4_cur[:, 0] < 0.35),
                    torch.zeros_like(r_amp),
                    torch.where(walk_band > 0.5, torch.full_like(r_amp, 4.2), torch.full_like(r_amp, 3.2)),
                )
                amp_w = torch.where(recov_m, amp_w * 0.35, amp_w)
                r_roll_rew = torch.zeros_like(r_amp)
                if roll_enabled:
                    hz_live = xpos_live[:, head_id, 2]
                    roll_did_tuck |= roll_phase_m & ((up_r < 0.35) | ((pz < 0.48) & (hz_live < 0.90)))
                    bar_dx_post = roll_bar_xy[:, 2] * (roll_bar_xy[:, 0] - qpos_live[:, 0]) + roll_bar_xy[:, 3] * (roll_bar_xy[:, 1] - qpos_live[:, 1])
                    d_bar_prog = (prev_bar_dx - bar_dx_post).clamp(-0.08, 0.08)
                    prev_bar_dx.copy_(torch.where(bar_on, bar_dx_post, prev_bar_dx))
                    roll_ep_min_dx.copy_(torch.where(bar_on, torch.minimum(roll_ep_min_dx, bar_dx_post), roll_ep_min_dx))
                    lo_z_cur = float(roll_bar_lo_z[0])
                    foot_min_z = torch.minimum(torch.minimum(kin_p['hr_toe'], kin_p['hc_r']), torch.minimum(kin_p['hl_toe'], kin_p['hc_l']))
                    foot_max_z = torch.maximum(torch.maximum(kin_p['hr_toe'], kin_p['hc_r']), torch.maximum(kin_p['hl_toe'], kin_p['hc_l']))
                    in_dive_win = (bar_on & (bar_dx_tr >= 0.25) & (bar_dx_tr <= 1.05)) | (rsi_on & (roll_seq_tick >= 52) & (roll_seq_tick < 64))
                    in_gate_win = (bar_on & (bar_dx_tr >= -0.35) & (bar_dx_tr <= 0.40)) | (rsi_on & (roll_seq_tick >= 58) & (roll_seq_tick < 88))
                    in_clear_win = bar_on & (bar_dx_tr >= -0.35) & (bar_dx_tr <= 0.55)
                    newly_passed_bar = bar_on & (~roll_passed_bar) & (bar_dx_post < -0.55) & alive_m
                    roll_passed_bar |= newly_passed_bar
                    wp_body = raw2314[:, 89:92]
                    w_pitch_fwd = (-s_h * wp_body[:, 0] + c_h * wp_body[:, 1])
                    w_roll_lat = (c_h * wp_body[:, 0] + s_h * wp_body[:, 1])
                    fwd_gate = torch.where(bar_on, (d_bar_prog / 0.025).clamp(0.0, 1.0), torch.ones_like(v_fwd))
                    head_z_rel_r = hz_live - floor_z
                    r_head_prot = -55.0 * (0.24 - head_z_rel_r).clamp_min(0.0)
                    r_chin_tuck = (5.0 * torch.exp(-((q_ind_live[:, i_t1_fe] + 0.42) / 0.15).square())) if i_t1_fe >= 0 else 0.0
                    # Stage 14: allow diagonal ukemi shoulder roll (softly bound extreme |w_roll_lat| > 3.5 instead of fighting 0.60!)
                    r_anti_side = -6.0 * (w_roll_lat.abs() - 3.50).clamp_min(0.0)
                    r_roll_gate = (
                        100.0 * bar_on.float() * (~roll_passed_bar).float() * d_bar_prog
                        + 8.0 * bar_on.float() * (v_fwd / 2.00).clamp(0.0, 1.20)
                        - 3.0 * bar_on.float() * (~roll_passed_bar).float()
                        - 10.0 * bar_on.float() * (~roll_passed_bar).float() * (0.80 - v_fwd).clamp_min(0.0)
                        - 6.0 * bar_on.float() * (v_lat.abs() - 0.30).clamp_min(0.0)
                        + r_head_prot + r_chin_tuck + r_anti_side
                        + fwd_gate * (
                            12.0 * torch.exp(-((pz - 0.76) / 0.16).square())
                            + 14.0 * torch.exp(-((head_z_rel_r - 0.72) / 0.24).square())
                            + 12.0 * ((0.70 - up_r) / 1.15).clamp(0.0, 1.15)
                            + 16.0 * (w_pitch_fwd / 4.0).clamp(0.0, 1.35)
                            + 18.0 * in_clear_win.float() * (foot_min_z / 0.36).clamp(0.0, 1.25)
                            + 10.0 * in_clear_win.float() * (foot_max_z / 0.50).clamp(0.0, 1.2)
                            + 2.5 * r_amp_roll
                        )
                        - in_gate_win.float() * 45.0 * (head_z_rel_r - 1.05).clamp_min(0.0)
                        - in_gate_win.float() * 35.0 * (0.48 - pz).clamp_min(0.0)
                        - in_dive_win.float() * 20.0 * (0.46 - pz).clamp_min(0.0)
                    )
                    pz_r_norm = ((pz - 0.14) / 0.78).clamp(0.0, 1.05)
                    hz_r_norm = ((hz_live - floor_z - 0.15) / 1.35).clamp(0.0, 1.05)
                    # Stage 15: Explicit roll-exit stand-up transition (rock forward onto tucked feet -> rise directly to walk!)
                    foot_mid_rl = 0.25 * (
                        xpos_live[:, tr_id, :2] + xpos_live[:, cr_id, :2]
                        + xpos_live[:, tl_id, :2] + xpos_live[:, cl_id, :2]
                    )
                    d_pel_foot_rl = torch.linalg.vector_norm(xpos_live[:, g_idx['pelv_id'], :2] - foot_mid_rl, dim=-1)
                    feet_plant_rl = 0.5 * (r_st_now.float() + l_st_now.float())
                    roll_exit_stand = (
                        roll_passed_bar.float()
                        * (
                            12.0 * torch.exp(-(d_pel_foot_rl / 0.30).square()) * (0.35 + 0.65 * feet_plant_rl)
                            + 10.0 * feet_plant_rl * ((pz - 0.30) / 0.55).clamp(0.0, 1.0)
                            + 12.0 * (v_com[:, 2].clamp(0.0, 1.2) / 0.80) * (pz < 0.82).float() * ((up_r + 0.15) / 1.15).clamp(0.0, 1.0)
                        )
                    )
                    # Continuous forward-momentum roll-through directly back to standing without floor stall!
                    roll_momentum_up = roll_passed_bar.float() * (v_fwd.clamp(0.0, 1.6) / 1.2) * (10.0 * pz_r_norm + 10.0 * ((up_r + 0.2) / 1.2).clamp(0.0, 1.0))
                    r_roll_rec = (
                        14.0 * pz_r_norm * (0.35 + 0.65 * hz_r_norm)
                        + 18.0 * ((pz - 0.45) / 0.45).clamp(0.0, 1.0) * up_r.clamp(0.0, 1.0)
                        + 16.0 * torch.exp(-((pz - 0.90) / 0.10).square()) * ((up_r - 0.80) / 0.20).clamp(0.0, 1.0)
                        + 14.0 * roll_passed_bar.float() * ((pz >= 0.76) & (up_r >= 0.82)).float()
                        + 6.0 * roll_passed_bar.float() * ((pz >= 0.76) & (up_r >= 0.82)).float() * torch.exp(-((v_fwd - 0.95) / 0.45).square())
                        + roll_momentum_up
                        + roll_exit_stand
                    )
                    r_roll_rew = (
                        roll_trig_m.float() * r_roll_gate
                        + roll_recov_m.float() * r_roll_rec
                        + 360.0 * newly_passed_bar.float()
                        + 35.0 * roll_did_tuck.float() * newly_passed_bar.float()
                        + 400.0 * newly_ever_cleared.float()
                        + 10.0 * roll_ever_cleared.float() * ((pz >= 0.76) & (up_r >= 0.82)).float()
                    )

                r20_live = obs_next[:, 5]
                r_pelv_pitch = walk_upright.float() * (
                    5.50 * torch.exp(-((r20_live + 0.040) / 0.050).square())
                    - 24.0 * (-0.075 - r20_live).clamp_min(0.0)
                    - 18.0 * (r20_live - 0.02).clamp_min(0.0)
                )
                r_lumbar_up = walk_upright.float() * (
                    1.00 * torch.exp(-(q_ind_live[:, i_l5_fe] / 0.14).square())
                    - 4.0 * (q_ind_live[:, i_l5_fe].abs() - 0.16).clamp_min(0.0)
                    - 3.0 * (q_ind_live[:, i_t12_fe].abs() - 0.16).clamp_min(0.0)
                )
                foot_sep_signed = -s_h * (kin_p['cur_tl'][:, 0] - kin_p['cur_tr'][:, 0]) + c_h * (kin_p['cur_tl'][:, 1] - kin_p['cur_tr'][:, 1])
                swing_toe_z = torch.where(
                    (~r_st_now) & l_st_now,
                    kin_p['hr_toe'],
                    torch.where((~l_st_now) & r_st_now, kin_p['hl_toe'], torch.full_like(kin_p['hr_toe'], 0.08)),
                )
                d_feet_xy = torch.minimum(
                    torch.linalg.vector_norm(kin_p['cur_tr'][:, :2] - kin_p['cur_tl'][:, :2], dim=-1),
                    torch.linalg.vector_norm(xpos_live[:, cr_id, :2] - xpos_live[:, cl_id, :2], dim=-1),
                )
                non_strafe_upr = (~roll_phase_m) & (~pure_strafe_m)
                # Gate anti-crossover strictly by steady_m so recov_m freely permits crossover balance steps after hits!
                r_foot_clear = non_strafe_upr.float() * (
                    steady_m * (
                        -24.0 * (0.10 - foot_sep_signed).clamp_min(0.0)
                        - 35.0 * (0.04 - foot_sep_signed).clamp_min(0.0)
                    )
                    - 14.0 * walk_upright.float() * turn_boost * ((kin_p['tr_fwd'] - kin_p['tl_fwd']).abs() < 0.14).float() * (0.055 - swing_toe_z).clamp_min(0.0)
                ) + pure_strafe_m.float() * (
                    -6.0 * ((0.16 - d_feet_xy) / 0.16).clamp_min(0.0)
                    + 2.5 * ((d_feet_xy >= 0.15) | ((kin_p['tr_fwd'] - kin_p['tl_fwd']).abs() >= 0.18)).float()
                    + 3.0 * up_r.clamp(0.0, 1.0)
                )
                r_term_knee = walk_upright.float() * (~turn_active).float() * steady_m * (~step_over_m).float() * vel_yaw_ok * (
                    ((~r_st_now) & (kin_p['tr_fwd'] > 0.06)).float() * (
                        3.00 * torch.exp(-((k_r - 0.22) / 0.15).square()) - 5.0 * (k_r - 0.38).clamp_min(0.0)
                    )
                    + ((~l_st_now) & (kin_p['tl_fwd'] > 0.06)).float() * (
                        3.00 * torch.exp(-((k_l - 0.22) / 0.15).square()) - 5.0 * (k_l - 0.38).clamp_min(0.0)
                    )
                )
                upright_rew_m = (~roll_phase_m).float()
                k_swing = torch.where((~r_st_now) & l_st_now, k_r, torch.where((~l_st_now) & r_st_now, k_l, torch.maximum(k_r, k_l)))
                h_swing = torch.where((~r_st_now) & l_st_now, h_r, torch.where((~l_st_now) & r_st_now, h_l, torch.maximum(h_r, h_l)))
                swing_air = 1.0 - (r_st_now.float() * l_st_now.float())
                max_toe_z = torch.maximum(kin_p['hr_toe'], kin_p['hl_toe'])
                lift_pk_min = torch.minimum(sym_tracker.hr_lift_pk, sym_tracker.hl_lift_pk)
                lift_pk_asym = (sym_tracker.hr_lift_pk - sym_tracker.hl_lift_pk).abs()
                k_max_s = torch.maximum(k_r, k_l)
                h_max_s = torch.maximum(h_r, h_l)
                # Stage 14: Quiet standing triad (stand-to-attention, stand-at-ease, casual loitering — ZERO foot-shuffle!)
                v_tr_spd = torch.linalg.vector_norm(cur_tr - prev_toes_r, dim=-1) * 50.0
                v_tl_spd = torch.linalg.vector_norm(cur_tl - prev_toes_l, dim=-1) * 50.0
                foot_lift_s = (
                    (kin_p['hr_toe'] - 0.028).clamp_min(0.0)
                    + (kin_p['hl_toe'] - 0.028).clamp_min(0.0)
                    + (kin_p['hc_r'] - 0.048).clamp_min(0.0)
                    + (kin_p['hc_l'] - 0.048).clamp_min(0.0)
                )
                stand_q_mse = (q_ind_live - q_sym_indep_t).square().mean(dim=1)
                r_stand = r_stand_base + stand_m * steady_m * (
                    18.0 * torch.exp(-stand_q_mse / 0.10)
                    + 22.0 * both_on
                    + 14.0 * torch.exp(-((v_tr_spd + v_tl_spd) / 0.06).square())
                    + 6.0 * torch.exp(-(qvel_live[:, indep_d_t].float().norm(dim=-1) / 0.90).square())
                    - 65.0 * foot_lift_s.clamp_max(0.35)
                    - 22.0 * (v_tr_spd + v_tl_spd - 0.025).clamp(0.0, 1.8)
                )
                # Stage 11: Active hazard gaze tracking on real neck muscles (T1_head_neck_FE / T1_head_neck_AR)
                r_gaze = torch.zeros_like(r_amp)
                if g4_nxt is not None and i_t1_fe >= 0 and i_t1_ar >= 0:
                    gaze_ok = (~roll_phase_m) & (~recov_m) & (up_r >= 0.78)
                    q_fe_cur = q_ind_live[:, i_t1_fe]
                    q_ar_cur = q_ind_live[:, i_t1_ar]
                    r_gaze = gaze_ok.float() * (
                        1.80 * torch.exp(-((q_fe_cur - g4_nxt[:, 0]) / 0.12).square())
                        + 1.00 * torch.exp(-((q_ar_cur - g4_nxt[:, 1]) / 0.12).square())
                        - 2.0 * (q_fe_cur - g4_nxt[:, 0]).abs().clamp_max(0.5)
                    )
                # Stage 11/12: Look-down terrain clearance & riser-bump foot-retraction recovery reward
                r_terrain_clear = torch.zeros_like(r_amp)
                if t24_nxt is not None:
                    h_ahead_max = t24_nxt[:, :12].max(dim=-1).values.clamp(0.0, 0.28)
                    has_bump = (h_ahead_max > 0.030) & (~roll_phase_m) & (cmd4_cur[:, 0] > 0.20)
                    tgt_clr = (h_ahead_max + 0.12).clamp(0.16, 0.34)
                    # Riser-bump recovery: if forward speed stalls against a riser, stay upright & lift swing foot cleanly over
                    riser_stall = has_bump & (v_fwd < 0.36)
                    r_riser_rec = riser_stall.float() * (
                        8.0 * (up_r - 0.86).clamp(0.0, 0.14) / 0.14
                        + 10.0 * swing_air * (max_toe_z / tgt_clr).clamp(0.0, 1.15)
                        - 8.0 * (r20_live + 0.06).clamp_min(0.0)
                    )
                    r_terrain_clear = has_bump.float() * swing_air * (
                        8.0 * (max_toe_z / tgt_clr).clamp(0.0, 1.15)
                        - 14.0 * (tgt_clr - max_toe_z).clamp_min(0.0)
                    ) + r_riser_rec
                r_step_over = step_over_m.float() * (
                    18.00 * (max_toe_z / 0.30).clamp(0.0, 1.12)
                    + 16.00 * torch.exp(-((max_toe_z - 0.30) / 0.070).square()) * swing_air
                    - 8.00 * (max_toe_z - 0.42).clamp_min(0.0)
                    + 20.00 * ticks_ok * (lift_pk_min / 0.28).clamp(0.0, 1.12)
                    - 16.00 * ticks_ok * (lift_pk_asym - 0.045).clamp_min(0.0)
                    + 6.00 * ((k_max_s - 0.50) / 1.15).clamp(0.0, 1.0)
                    + 5.00 * ((h_max_s - 0.40) / 0.95).clamp(0.0, 1.0)
                    - 6.00 * (v_fwd - (cmd4_cur[:, 0] + 0.35)).clamp_min(0.0)
                    - 3.00 * (0.30 - v_fwd).clamp_min(0.0)
                )
                brake_m = (~crouch_m) & (~roll_phase_m) & (cmd4_cur[:, 0] <= 0.15) & (cmd4_cur[:, 0] >= -0.45)
                rising_m = (~crouch_m) & (~roll_phase_m) & (cmd4_cur[:, 3].abs() < 0.05) & (pz < 0.85) & (pz > 0.62)
                r_crouch_brake = crouch_m.float() * (v_fwd > 0.90).float() * (
                    3.00 * torch.exp(-((r20_live + 0.005) / 0.045).square())
                    - 16.0 * (-0.045 - r20_live).clamp_min(0.0)
                    - 4.0 * (v_fwd - 0.90).clamp(0.0, 1.2)
                ) + rising_m.float() * (
                    -14.0 * (-0.08 - r20_live).clamp_min(0.0)
                    - 8.0 * (v_fwd - (cmd4_cur[:, 0] + 0.45)).clamp_min(0.0)
                    + 2.50 * torch.exp(-((r20_live + 0.02) / 0.05).square())
                )
                r_brake = r_crouch_brake + brake_m.float() * (
                    2.50 * torch.exp(-((v_fwd - cmd4_cur[:, 0]) / 0.14).square())
                    + 2.00 * ((up_r - 0.86) / 0.14).clamp(0.0, 1.0)
                    + 1.50 * torch.exp(-((r20_live + 0.02) / 0.055).square())
                )
                if a.getup_specialist:
                    dpz_gt = (pz - getup_prev_pz).clamp(-0.02, 0.08)
                    getup_prev_pz.copy_(pz)
                    head_z_g = xpos_live[:, head_id, 2] - floor_z
                    foot_mid_xy = 0.25 * (
                        xpos_live[:, tr_id, :2] + xpos_live[:, cr_id, :2]
                        + xpos_live[:, tl_id, :2] + xpos_live[:, cl_id, :2]
                    )
                    d_pel_foot = torch.linalg.vector_norm(xpos_live[:, g_idx['pelv_id'], :2] - foot_mid_xy, dim=-1)
                    ok_gt_step = (pz >= 0.76) & (up_r >= 0.82) & (head_z_g >= 1.24)
                    getup_recov_streak.copy_(torch.where(ok_gt_step, getup_recov_streak + 1, torch.zeros_like(getup_recov_streak)))
                    ever_stood_gt |= (getup_recov_streak >= 25)
                    has_seq_gt = getup_active & (world_gt_seq_pos >= 0)
                    if bool(has_seq_gt.any()):
                        adv_seq = has_seq_gt & (~ok_gt_step)
                        world_gt_seq_pos.copy_(torch.where(adv_seq, torch.minimum(world_gt_seq_pos + 1, world_gt_seq_end), world_gt_seq_pos))
                    if gt_clip_q_all is not None and gt_clip_pz_all is not None and gt_clip_up_all is not None and gt_clip_hz_all is not None and bool(has_seq_gt.any()):
                        idx_r = world_gt_seq_pos.clamp_min(0)
                        q_err_gt = (q_ind_live - gt_clip_q_all[idx_r]).square().mean(dim=1)
                        r_mc_track = (
                            14.0 * torch.exp(-q_err_gt / 0.20)
                            + 8.0 * torch.exp(-((pz - gt_clip_pz_all[idx_r]) / 0.14).square())
                            + 8.0 * torch.exp(-((up_r - gt_clip_up_all[idx_r]) / 0.25).square())
                            + 6.0 * torch.exp(-((head_z_g - gt_clip_hz_all[idx_r]) / 0.20).square())
                            + 4.0 * r_amp_getup
                        )
                    else:
                        r_mc_track = torch.zeros_like(pz)
                    pz_norm = ((pz - 0.12) / 0.78).clamp(0.0, 1.05)
                    hz_norm = ((head_z_g - 0.15) / 1.35).clamp(0.0, 1.05)
                    up_pos = up_r.clamp(0.0, 1.0)
                    hand_min_z = torch.minimum(xpos_live[:, g_idx['hr_id'], 2], xpos_live[:, g_idx['hl_id'], 2]) - floor_z
                    r_foot_tuck = torch.exp(-((d_pel_foot - 0.28) / 0.25).square())
                    r_hand_plant = torch.exp(-(hand_min_z.clamp_min(0.0) / 0.18).square())
                    r_knee_flex = ((0.5 * (k_r + k_l) - 0.55) / 1.05).clamp(0.0, 1.0)
                    r_s1 = (
                        10.0 * pz_norm + 6.0 * hz_norm + 4.0 * up_pos.square()
                        + 20.0 * dpz_gt * (pz < 0.82).float()
                        + 2.5 * ((0.35 - pz) / 0.15).clamp(0.0, 1.0) * (1.0 - r20_live.clamp(0.0, 1.0))
                        + ((0.55 - pz) / 0.25).clamp(0.0, 1.0) * (1.5 * r_foot_tuck + 1.0 * r_hand_plant + 0.8 * r_knee_flex)
                    )
                    w_s2 = ((pz - 0.35) / 0.42).clamp(0.0, 1.0)
                    r_s2 = w_s2 * (8.0 + 5.0 * torch.exp(-(d_pel_foot / 0.28).square()) + 4.0 * up_pos.square())
                    vxy_norm = v_com[:, :2].norm(dim=-1)
                    stab_gt = getup_recov_streak < 15
                    r_s3 = ok_gt_step.float() * (
                        18.0
                        + 10.0 * (getup_recov_streak >= 25).float()
                        + 8.0 * torch.exp(-((pz - 0.90) / 0.10).square())
                        + torch.where(
                            stab_gt,
                            6.0 * torch.exp(-((v_fwd - 0.55) / 0.45).square()),
                            6.0 * torch.exp(-((vf_ema - cmd4_cur[:, 0]) / 0.35).square())
                            + 2.0 * r_amp
                            + 0.5 * (r_alive + r_up + r_fwd + r_lat + r_yaw + r_height),
                        )
                    )
                    qvel_reg = (qvel_live[:, indep_d_t].float().square().mean(dim=1)).clamp_max(25.0)
                    if not a.getup_backward_chain:
                        if a.getup_discovery:
                            disc_ep_max_pz.copy_(torch.maximum(disc_ep_max_pz, pz))
                            pz_l = ((pz - 0.14) / 0.77).clamp(0.0, 1.05)
                            hz_l = ((head_z_g - 0.15) / 1.35).clamp(0.0, 1.05)
                            ha_l = ((head_z_g - pz + 0.10) / 0.55).clamp(0.0, 1.10)
                            up_l = ((up_r + 0.15) / 1.15).clamp(0.0, 1.0)
                            r_rise_d = 18.0 * pz_l * hz_l * (0.35 + 0.65 * ha_l) * (0.25 + 0.75 * up_l)
                            r_pz_d = 12.0 * pz_l * (0.10 + 0.90 * ha_l)
                            r_fu_d = 4.0 * ((pz - 0.25) / 0.20).clamp(0.0, 1.0) * (0.10 + 0.90 * ha_l) * torch.exp(-(d_pel_foot / 0.34).square())
                            r_roll_d = 1.0 * (pz < 0.30).float() * (0.5 * (1.0 - r20_live)).clamp(0.0, 1.0)
                            r_prog_d = 14.0 * dpz_gt * (pz < 0.80).float() * (0.25 + 0.75 * ha_l)
                            feet_on_d = 0.5 * (r_st_now.float() + l_st_now.float())
                            w2_d = ((pz - 0.48) / 0.26).clamp(0.0, 1.0) * (0.10 + 0.90 * ha_l)
                            r_s2_d = w2_d * (6.0 * torch.exp(-(d_pel_foot / 0.26).square()) + 8.0 * up_r.clamp(0.0, 1.0).square() + 4.0 * feet_on_d)
                            w_st_d = ((pz - 0.72) / 0.15).clamp(0.0, 1.0) * ((up_r - 0.75) / 0.18).clamp(0.0, 1.0)
                            r_st_vel = torch.where(
                                cmd4_cur[:, 0] <= 0.45,
                                8.0 * torch.exp(-((vxy_norm - 0.45).clamp_min(0.0) / 0.55).square()),
                                8.0 * torch.exp(-((v_fwd - cmd4_cur[:, 0]) / 0.45).square()) * torch.exp(-(v_lat / 0.45).square()),
                            )
                            r_st_d = w_st_d * (
                                38.0
                                + 10.0 * torch.exp(-((pz - 0.91) / 0.08).square())
                                + r_st_vel
                                + 6.0 * feet_on_d
                                + 6.0 * torch.exp(-(d_pel_foot / 0.22).square())
                                + 10.0 * (getup_recov_streak >= 20).float()
                            ) - 12.0 * (ever_stood_gt & (pz < 0.58)).float()
                            reg_s = 0.02 if a.getup_discovery_all_poses else 0.005
                            reg_c = 0.015 if a.getup_discovery_all_poses else 0.005
                            r_reg_d = (
                                -reg_s * (a_filt - a_prev_s).square().mean(dim=1)
                                - reg_c * ctrl_700.square().mean(dim=1)
                                - 0.25 * (vxy_norm - 2.0).clamp_min(0.0)
                            )
                            rew = r_rise_d + r_pz_d + r_fu_d + r_roll_d + r_prog_d + r_s2_d + r_st_d + r_reg_d
                        else:
                            if a.getup_height_ladder:
                                pz_l = ((pz - 0.14) / 0.77).clamp(0.0, 1.05)
                                hz_l = ((head_z_g - 0.15) / 1.35).clamp(0.0, 1.05)
                                ha_l = ((head_z_g - pz + 0.10) / 0.55).clamp(0.0, 1.10)
                                up_l = ((up_r + 0.15) / 1.15).clamp(0.0, 1.0)
                                r_rise_h = 18.0 * pz_l * hz_l * (0.35 + 0.65 * ha_l) * (0.25 + 0.75 * up_l)
                                r_pz_h = 12.0 * pz_l * (0.10 + 0.90 * ha_l)
                                w_fu = ((pz - 0.25) / 0.20).clamp(0.0, 1.0) * (0.10 + 0.90 * ha_l)
                                r_fu_h = 4.0 * w_fu * torch.exp(-(d_pel_foot / 0.34).square())
                                r_roll_h = 1.0 * (pz < 0.30).float() * (0.5 * (1.0 - r20_live)).clamp(0.0, 1.0)
                                r_prog_h = 16.0 * dpz_gt * (pz < 0.80).float() * (0.25 + 0.75 * ha_l)
                                r_s1_h = r_rise_h + r_pz_h + r_fu_h + r_roll_h + r_prog_h
                                w2_h = ((pz - 0.48) / 0.26).clamp(0.0, 1.0) * (0.10 + 0.90 * ha_l)
                            else:
                                w_rise = ((pz - 0.26) / 0.24).clamp(0.0, 1.0)
                                r_pz_h = 12.0 * ((pz - 0.14) / 0.76).clamp(0.0, 1.05)
                                r_hz_h = 5.0 * w_rise * ((head_z_g - 0.15) / 1.35).clamp(0.0, 1.05)
                                r_up_h = 4.0 * w_rise * ((up_r + 0.15) / 1.15).clamp(0.0, 1.0).square()
                                r_fu_h = (
                                    4.5 * torch.exp(-(d_pel_foot / 0.32).square())
                                    + 2.0 * ((0.34 - pz) / 0.18).clamp(0.0, 1.0) * (1.0 - r20_live.clamp(0.0, 1.0))
                                    + 1.5 * ((0.40 - pz) / 0.22).clamp(0.0, 1.0) * r_hand_plant
                                )
                                r_s1_h = r_pz_h + r_hz_h + r_up_h + r_fu_h + (12.0 * dpz_gt * (pz < 0.78).float() if a.getup_gravity_curriculum else 0.0)
                                w2_h = ((pz - 0.40) / 0.35).clamp(0.0, 1.0)
                            feet_on_h = 0.5 * (r_st_now.float() + l_st_now.float())
                            r_s2_h = w2_h * (
                                8.0 * torch.exp(-(d_pel_foot / 0.24).square())
                                + 8.0 * up_r.clamp(0.0, 1.0).square()
                                + 4.0 * feet_on_h
                            )
                            w3_h = ((pz - 0.70) / 0.15).clamp(0.0, 1.0) * ((up_r - 0.75) / 0.18).clamp(0.0, 1.0)
                            r_s3_h = w3_h * (
                                22.0
                                + 10.0 * torch.exp(-((pz - 0.91) / 0.08).square())
                                + 8.0 * torch.exp(-((vxy_norm - 0.45).clamp_min(0.0) / 0.55).square())
                                + 6.0 * torch.exp(-(d_pel_foot / 0.22).square())
                                + 4.0 * torch.exp(-(wy / 0.50).square())
                                + (6.0 * feet_on_h if (a.getup_gravity_curriculum or a.getup_height_ladder) else 0.0)
                            )
                            r_reg_h = (
                                -0.04 * (a_filt - a_prev_s).square().mean(dim=1)
                                - 0.02 * ctrl_700.square().mean(dim=1)
                                - 0.001 * qvel_reg
                                - 0.5 * (vxy_norm - 1.5).clamp_min(0.0)
                                - (0.5 * (v_com[:, 2].abs() - 1.2).clamp_min(0.0) if (a.getup_gravity_curriculum or a.getup_height_ladder) else 0.0)
                            )
                            rew = r_s1_h + r_s2_h + r_s3_h + 2.0 * (~ok_gt_step).float() * r_amp_getup + r_reg_h
                            if a.getup_gravity_curriculum or a.getup_height_ladder:
                                rew = torch.where(term, torch.full_like(rew, -25.0), rew)
                    else:
                        r_reg_gt = (
                            -0.05 * (a_filt - a_prev_s).square().mean(dim=1)
                            - 0.035 * ctrl_700.square().mean(dim=1)
                            - 0.001 * qvel_reg
                            - 0.5 * (vxy_norm - 1.8).clamp_min(0.0) * (~ok_gt_step).float()
                        )
                        r_synth_gt = r_s1 + r_s2 + 6.0 * r_amp_getup
                        r_rise_gt = torch.where(has_seq_gt & (gt_clip_q_all is not None), r_mc_track, r_synth_gt)
                        rew_gt = (~ok_gt_step).float() * r_rise_gt + r_s3 + r_reg_gt
                        rew_upr = r_alive + 2.5 * r_amp + r_up + r_fwd + r_lat + r_yaw + r_height + r_stand + r_hdl + r_hdf + drag_pen + smooth_eff
                        rew = torch.where(getup_active, rew_gt, rew_upr)
                        rew = torch.where(term, torch.full_like(rew, -25.0), rew)
                else:
                    # Stage 14: Controlled eccentric stair descent + stair edge centering + safe-foothold stepping on rocks
                    r_stair_desc = torch.zeros_like(r_amp)
                    if arena_curr is not None and t24_nxt is not None:
                        desc_drop = arena_curr.active_descent_mask(qpos_live) | (t24_nxt[:, :12].min(dim=-1).values < -0.055)
                        desc_m = desc_drop & (~roll_phase_m) & (cmd4_cur[:, 0] > 0.15)
                        vz_down = (-v_com[:, 2]).clamp_min(0.0)
                        k_stance = torch.where(r_st_now & (~l_st_now), k_r, torch.where(l_st_now & (~r_st_now), k_l, torch.maximum(k_r, k_l)))
                        r_stair_desc = desc_m.float() * (
                            8.0 * torch.exp(-((vz_down - 0.18).clamp_min(0.0) / 0.22).square())
                            - 28.0 * (vz_down - 0.38).clamp_min(0.0)
                            - 14.0 * (v_fwd - 0.78).clamp_min(0.0)
                            - 14.0 * (-0.12 - r20_live).clamp_min(0.0)
                            + 6.0 * ((k_stance - 0.35) / 0.55).clamp(0.0, 1.0)
                            + 6.0 * (up_r - 0.86).clamp(0.0, 0.14) / 0.14
                        )
                        # Stage 15: Vision-driven safe-foothold stepping + explicit GPU landmine foot avoidance!
                        mine_pen = arena_curr.active_mine_foot_penalty(xpos_live, foot_bids_s13)
                        r_stair_desc = r_stair_desc - 10.0 * (~roll_phase_m).float() * mine_pen
                        rgh_world = ((arena_curr.world_kind == 3) | (arena_curr.world_kind == 4)) & (~roll_phase_m) & (cmd4_cur[:, 0] > 0.25)
                        if bool(rgh_world.any()):
                            r_safe_plant = r_st_now.float() * (kin_p['hc_r'] < 0.036).float() + l_st_now.float() * (kin_p['hc_l'] < 0.036).float()
                            stride_sp = (kin_p['tr_fwd'] - kin_p['tl_fwd']).abs()
                            r_stair_desc = r_stair_desc + rgh_world.float() * (
                                4.5 * r_safe_plant
                                + 6.0 * ((stride_sp - 0.16) / 0.28).clamp(0.0, 1.0)
                                - 8.0 * (0.48 - v_fwd).clamp_min(0.0)
                            )
                    # Stage 14: Diagonal shoulder-roll (ukemi) head protection active from pz < 0.88
                    r_ukemi = torch.zeros_like(r_amp)
                    if bool(roll_phase_m.any()):
                        hz_r = xpos_live[:, head_id, 2] - support_tr.support_z
                        sh_rz = xpos_live[:, sh_r_bid_s13, 2] - support_tr.support_z
                        sh_lz = xpos_live[:, sh_l_bid_s13, 2] - support_tr.support_z
                        sh_min_z = torch.minimum(sh_rz, sh_lz)
                        sh_asym_z = (sh_rz - sh_lz).abs()
                        hand_low = torch.minimum(xpos_live[:, hand_bids_s13[0], 2], xpos_live[:, hand_bids_s13[1], 2]) - support_tr.support_z
                        in_low_roll = roll_phase_m & (pz < 0.88)
                        r_ukemi = in_low_roll.float() * (
                            -42.0 * (0.28 - hz_r).clamp_min(0.0)
                            + 10.0 * ((hz_r - sh_min_z - 0.04) / 0.14).clamp(0.0, 1.0)
                            + 7.0 * (sh_asym_z / 0.14).clamp(0.0, 1.0)
                            + 4.0 * ((0.22 - hand_low) / 0.22).clamp(0.0, 1.0)
                        )
                    run_amp_w = 3.0 if a.jog_specialist else 4.5
                    rew = (
                        upright_rew_m * (
                            r_alive + amp_w * r_amp + r_up + r_fwd + r_lat + r_yaw + r_height + r_crouch_kin + r_stand + r_hdl + r_hdf + r_early_start + r_thrust_sym + r_nat_walk
                            + r_pelv_pitch + r_lumbar_up + r_foot_clear + r_term_knee + r_step_over + r_terrain_clear + r_stair_desc + r_gaze + r_brake + r_capture_step
                            + run_amp_w * run_band.float() * r_amp_run
                        )
                        + (1.0 - upright_rew_m) * 1.0
                        + r_roll_rew + r_ukemi + drag_pen + smooth_eff
                    )
                    rew = torch.where(term, torch.full_like(rew, -35.0), rew)

                if bool(alive_m.any()):
                    ef_l.append(float((v_fwd[alive_m] - cmd4_cur[alive_m, 0]).abs().mean()))
                    el_l.append(float((v_lat[alive_m] - cmd4_cur[alive_m, 1]).abs().mean()))
                    ey_l.append(float((wy_ema[alive_m] - cmd4_cur[alive_m, 2]).abs().mean()))
                    eh_l.append(float((pz_rel[alive_m] - pz_tgt[alive_m]).abs().mean()))

                prev_toes_r.copy_(cur_tr); prev_toes_l.copy_(cur_tl)
                nobs_buf[t].copy_(nobs); act_buf[t].copy_(a_cmd); lp_buf[t].copy_(lp)
                val_buf[t].copy_(v); nval_buf[t].copy_(nv); rew_buf[t].copy_(rew)
                term_buf[t].copy_(term); trunc_buf[t].copy_(trunc)
                total_steps += n

                done_idx = torch.nonzero(term | trunc, as_tuple=False).flatten()
                if len(done_idx):
                    win_surv[0] += len(done_idx)
                    win_surv[1] += int((~term[done_idx]).sum().item())
                    if a.roll_specialist:
                        full_bar_m = (backend.horizons[done_idx] >= int(a.horizon)) | term[done_idx]
                        done_bar = done_idx[bar_on[done_idx] & full_bar_m]
                        done_rsi = done_idx[~bar_on[done_idx]]
                        if len(done_bar):
                            roll_spec_win[0] += len(done_bar)
                            roll_spec_win[1] += int(roll_passed_bar[done_bar].sum().item())
                            cleared_b = (~term[done_bar]) & roll_passed_bar[done_bar] & (pz[done_bar] >= 0.76) & (up_r[done_bar] >= 0.82)
                            roll_spec_win[2] += int(cleared_b.sum().item())
                            roll_spec_win[3] += float(roll_ep_min_dx[done_bar].sum().item())
                            roll_spec_win[4] += int(roll_ever_cleared[done_bar].sum().item())
                    if a.getup_specialist:
                        full_ep_m = (backend.horizons[done_idx] >= int(a.horizon)) if (not a.getup_backward_chain) else torch.ones((len(done_idx),), device=dev, dtype=torch.bool)
                        done_flat = done_idx[world_is_flat_gt[done_idx] & getup_active[done_idx] & full_ep_m]
                        if len(done_flat):
                            win_gt_flat[0] += len(done_flat)
                            if a.getup_backward_chain:
                                win_gt_flat[1] += int((getup_recov_streak[done_flat] >= 25).sum().item())
                            elif a.getup_gravity_curriculum or a.getup_height_ladder:
                                win_gt_flat[1] += int((ever_stood_gt[done_flat] & (~term[done_flat]) & (pz[done_flat] >= 0.74) & (up_r[done_flat] >= 0.78)).sum().item())
                            else:
                                win_gt_flat[1] += int((ever_stood_gt[done_flat] & (pz[done_flat] >= 0.74) & (up_r[done_flat] >= 0.78)).sum().item())
                            win_gt_flat_pz[0] += float(pz[done_flat].sum().item())
                            win_gt_flat_pz[1] += len(done_flat)
                        done_mid = done_idx[(~world_is_flat_gt[done_idx]) & getup_active[done_idx] & full_ep_m]
                        if len(done_mid):
                            win_gt_mid[0] += len(done_mid)
                            if a.getup_backward_chain:
                                win_gt_mid[1] += int((getup_recov_streak[done_mid] >= 25).sum().item())
                            elif a.getup_gravity_curriculum or a.getup_height_ladder:
                                win_gt_mid[1] += int((ever_stood_gt[done_mid] & (~term[done_mid]) & (pz[done_mid] >= 0.74) & (up_r[done_mid] >= 0.78)).sum().item())
                            else:
                                win_gt_mid[1] += int((ever_stood_gt[done_mid] & (pz[done_mid] >= 0.74) & (up_r[done_mid] >= 0.78)).sum().item())
                        if (fam_assist_N is not None) or a.getup_gravity_curriculum or a.getup_height_ladder:
                            done_full = done_idx[full_ep_m & getup_active[done_idx]]
                            if len(done_full):
                                ok_full = ever_stood_gt[done_full] & (pz[done_full] >= 0.74) & (up_r[done_full] >= 0.78)
                                if a.getup_gravity_curriculum or a.getup_height_ladder:
                                    ok_full = ok_full & (~term[done_full])
                                for wi_f, ok_v in zip(done_full.tolist(), ok_full.tolist()):
                                    fi_w = int(world_fam_gt[wi_f].item())
                                    fam_win[fi_w][0] += 1
                                    if ok_v:
                                        fam_win[fi_w][1] += 1
                        if a.getup_height_ladder:
                            done_full_hl = done_idx[full_ep_m & getup_active[done_idx]]
                            if len(done_full_hl):
                                ok_hl = ever_stood_gt[done_full_hl] & (~term[done_full_hl]) & (pz[done_full_hl] >= 0.74) & (up_r[done_full_hl] >= 0.78)
                                for wi_h, ok_hv in zip(done_full_hl.tolist(), ok_hl.tolist()):
                                    k_h = int(world_fallen_local[wi_h].item())
                                    if 0 <= k_h < n_fallen_tpl:
                                        tpl_ep_cnt[k_h] += 1
                                        a_ema = 1.0 / min(8, int(tpl_ep_cnt[k_h]))
                                        tpl_ema_sr[k_h] = (1.0 - a_ema) * tpl_ema_sr[k_h] + a_ema * (1.0 if ok_hv else 0.0)
                            done_fr = done_idx[full_ep_m & getup_active[done_idx] & world_in_frontier_gt[done_idx]]
                            if len(done_fr):
                                ok_fr = ever_stood_gt[done_fr] & (~term[done_fr]) & (pz[done_fr] >= 0.74) & (up_r[done_fr] >= 0.78)
                                win_gt_fr[0] += len(done_fr)
                                win_gt_fr[1] += int(ok_fr.sum().item())
                                win_gt_fr_pz[0] += float(pz[done_fr].sum().item())
                                win_gt_fr_pz[1] += len(done_fr)
                        if a.getup_backward_chain:
                            done_fr = done_idx[getup_active[done_idx] & world_in_frontier_gt[done_idx]]
                            win_gt[0] += len(done_fr)
                            win_gt[1] += int((ever_stood_gt[done_fr] & (~term[done_fr])).sum().item())
                        if tpl_assist_N is not None:
                            for wi_i in done_idx.tolist():
                                k_i = int(world_fallen_local[wi_i].item())
                                if k_i >= 0 and bool(getup_active[wi_i].item()):
                                    if int(getup_recov_streak[wi_i].item()) >= 25:
                                        tpl_assist_N[k_i] = max(0.0, float(tpl_assist_N[k_i].item()) - 18.0)
                                    else:
                                        tpl_assist_N[k_i] = min(580.0, float(tpl_assist_N[k_i].item()) + 20.0)
                            getup_assist_ref[0] = round(float(tpl_assist_N.mean().item()), 1)
                        if a.getup_discovery:
                            done_d = done_idx[((full_ep_m | term[done_idx]) if disc_zero_ready[0] else full_ep_m) & getup_active[done_idx]]
                            if len(done_d):
                                ok_d = ever_stood_gt[done_d] & ((~term[done_d]) if disc_zero_ready[0] else torch.ones_like(ever_stood_gt[done_d])) & (pz[done_d] >= 0.74) & (up_r[done_d] >= 0.78)
                                for wi_d, ok_dv in zip(done_d.tolist(), ok_d.tolist()):
                                    fm_d = int(world_fam_gt[wi_d].item())
                                    sl_d = 0 if fm_d == 0 else (1 if fm_d == 2 else (2 if fm_d == 3 else 3))
                                    disc_slot_win[sl_d][0] += 1
                                    if ok_dv:
                                        disc_slot_win[sl_d][1] += 1
                                    disc_slot_win[sl_d][2] += float(disc_ep_max_pz[wi_d].item())
                                    disc_slot_win[sl_d][3] += float(pz[wi_d].item())
                            disc_ep_max_pz[done_idx] = 0.0
                        ever_stood_gt[done_idx] = False
                    new_c = _sample_curr(len(done_idx))
                    _init_cmd_rows(done_idx, new_c, snap_all=True)
                    cmd_switch_ticks[done_idx] = torch.from_numpy(rng.integers(140, 240, size=len(done_idx))).to(dev)
                    if (a.getup_specialist and (not a.getup_backward_chain)) or a.roll_specialist:
                        backend.horizons[done_idx] = int(a.horizon)
                    raw_cur = backend.reset(done_idx)
                    if len(done_idx) != n:
                        raw_cur = backend.observation
                    _reset_local(done_idx, resample_cmd=False)
                else:
                    raw_cur = obs_next

            collect_s = max(1e-3, time.monotonic() - t0)
            if it >= a.critic_warmup and it % 3 == 0:
                update_amp_discriminator(amp_disc, amp_opt, mocap_d['walk_phi_curr'], mocap_d['walk_phi_next'], fake_ring, steps=1, batch_size=512, r1_coef=30.0)
                if run_fake_ring.size >= 512:
                    update_amp_discriminator(run_amp_disc, run_amp_opt, run_phi_c, run_phi_n, run_fake_ring, steps=1, batch_size=512, r1_coef=30.0)
                if roll_amp_disc is not None and roll_fake_ring is not None and roll_fake_ring.size >= 256:
                    update_amp_discriminator(roll_amp_disc, roll_amp_opt, roll_mc_d['phi_curr'], roll_mc_d['phi_next'], roll_fake_ring, steps=1, batch_size=256, r1_coef=30.0)
                if getup_amp_disc is not None and getup_fake_ring is not None and getup_fake_ring.size >= 256 and getup_mc_d is not None:
                    update_amp_discriminator(getup_amp_disc, getup_amp_opt, getup_mc_d['phi_curr'], getup_mc_d['phi_next'], getup_fake_ring, steps=1, batch_size=256, r1_coef=30.0)

            adv, ret = advantages(rew_buf, val_buf, nval_buf, term_buf, trunc_buf, gamma=0.99, lam=0.95)
            nobs_f, act_f, lp_f = nobs_buf.reshape(-1, obs_dim_eff), act_buf.reshape(-1, ACT_DIM), lp_buf.reshape(-1)
            adv_f, ret_f, dec_f = adv.reshape(-1), ret.reshape(-1), dec_buf.reshape(-1)

            critic.train(); actor.train()
            vl_sum, c_cnt = 0.0, 0
            c_mb = max(a.minibatch, 2048)
            for _ in range(a.epochs):
                order = torch.randperm(len(nobs_f), device=dev)
                for s0 in range(0, len(nobs_f), c_mb):
                    idx = order[s0:s0 + c_mb]
                    pred_v = critic(nobs_f[idx])
                    if a.mirror_equivariant and (not use_asym_low_gate):
                        pred_v = 0.5 * (pred_v + critic(nobs_f[idx][:, op_t] * osgn_t))
                    vl = 0.5 * ((pred_v - ret_f[idx]) / 100.0).square().mean()
                    c_opt.zero_grad(set_to_none=True); vl.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0); c_opt.step()
                    vl_sum += float(vl.detach()); c_cnt += 1

            act_stats = dict(kl=0.0, reverted=0, lr_mult=lr_mult)
            if it >= a.critic_warmup:
                if bc_x_all is not None and float(a.bc_aux_coef) > 0.0:
                    w_bc_cur = max(0.0, float(a.bc_aux_coef) * (1.0 - float(it) / 35.0)) if a.roll_specialist else max(0.02, float(a.bc_aux_coef) * (1.0 - float(it) / 60.0))
                    ppo_bc_x, ppo_bc_y = bc_x_all, bc_y_all
                elif a.roll_specialist and roll_anchor_x is not None:
                    w_bc_cur = 0.05
                    ppo_bc_x, ppo_bc_y = roll_anchor_x, roll_anchor_y
                else:
                    w_bc_cur = 0.0
                    ppo_bc_x, ppo_bc_y = None, None
                act_stats = ppo_lattice_update(
                    actor, a_opt, nobs_f, act_f, lp_f, adv_f, dec_f,
                    epochs=a.epochs, minibatch=a.minibatch, clip=0.20, target_kl=(0.025 if a.roll_specialist else (0.05 if (a.getup_specialist and not a.getup_backward_chain) else (0.06 if a.getup_specialist else 0.04))),
                    lr_mult=lr_mult, base_lr=a.lr, ent_coef=(0.0 if ((a.getup_specialist and a.getup_discovery and disc_zero_ready[0]) or (a.roll_specialist and roll_zero_ready[0])) else (0.0004 if (a.getup_specialist and not a.getup_backward_chain) else (0.0005 if a.getup_specialist else 0.0002))),
                    bc_obs=ppo_bc_x, bc_act=ppo_bc_y, bc_coef=w_bc_cur, bc_batch=256,
                )
                lr_mult = act_stats['lr_mult']; reverted += act_stats['reverted']
                if a.resume is None and not a.getup_specialist:
                    with torch.no_grad():
                        wn = obs_norm(mocap_d['walk_obs'])
                    for _ in range(8):
                        wi = torch.randint(0, len(wn), (256,), device=dev)
                        bc_l = 0.45 * F.smooth_l1_loss(actor.mean_only(wn[wi]), mocap_d['walk_act'][wi], beta=0.1)
                        a_opt.zero_grad(set_to_none=True); bc_l.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), 0.5); a_opt.step()
                    if len(crouch_mc_idx) >= 8:
                        with torch.no_grad():
                            cn_obs = obs_norm(mocap_d['obs'][crouch_mc_idx])
                            cn_act = mocap_d['act'][crouch_mc_idx]
                        bc_bs = min(128, len(crouch_mc_idx))
                        for _ in range(6):
                            ci = torch.randint(0, len(crouch_mc_idx), (bc_bs,), device=dev)
                            bc_c = 0.35 * F.smooth_l1_loss(actor.mean_only(cn_obs[ci]), cn_act[ci], beta=0.1)
                            a_opt.zero_grad(set_to_none=True); bc_c.backward()
                            nn.utils.clip_grad_norm_(actor.parameters(), 0.5); a_opt.step()
                    if len(run_mc_idx) >= 8:
                        with torch.no_grad():
                            rn_raw = mocap_d['obs'][run_mc_idx].clone()
                            rn_raw[:, 163] = 0.0
                            rn_obs = obs_norm(rn_raw)
                            rn_act = mocap_d['act'][run_mc_idx]
                        bc_rbs = min(128, len(run_mc_idx))
                        for _ in range(4):
                            ri = torch.randint(0, len(run_mc_idx), (bc_rbs,), device=dev)
                            bc_r = 0.25 * F.smooth_l1_loss(actor.mean_only(rn_obs[ri]), rn_act[ri], beta=0.1)
                            a_opt.zero_grad(set_to_none=True); bc_r.backward()
                            nn.utils.clip_grad_norm_(actor.parameters(), 0.5); a_opt.step()
                elif a.hybrid_mocap_reanchor and it < 20:
                    with torch.no_grad():
                        wn_a = obs_norm(mocap_d['walk_obs'])
                        rn_a = obs_norm(mocap_d['run_fwd_obs'])
                    bs_wa = min(256, len(wn_a))
                    bs_ra = min(256, len(rn_a))
                    for _ in range(2):
                        wi = torch.randint(0, len(wn_a), (bs_wa,), device=dev)
                        bc_w = 0.10 * F.smooth_l1_loss(actor.mean_only(wn_a[wi]), mocap_d['walk_act'][wi], beta=0.1)
                        a_opt.zero_grad(set_to_none=True); bc_w.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), 0.5); a_opt.step()
                    for _ in range(3):
                        ri = torch.randint(0, len(rn_a), (bs_ra,), device=dev)
                        bc_r = 0.12 * F.smooth_l1_loss(actor.mean_only(rn_a[ri]), mocap_d['run_fwd_act'][ri], beta=0.1)
                        a_opt.zero_grad(set_to_none=True); bc_r.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), 0.5); a_opt.step()
                elif len(run_mc_idx) >= 8 and not a.getup_specialist and it < 30:
                    with torch.no_grad():
                        rn_raw = mocap_d['obs'][run_mc_idx].clone()
                        rn_raw[:, 163] = 0.0
                        rn_obs = obs_norm(rn_raw)
                        rn_act = mocap_d['act'][run_mc_idx]
                    bc_rbs = min(128, len(run_mc_idx))
                    for _ in range(3):
                        ri = torch.randint(0, len(run_mc_idx), (bc_rbs,), device=dev)
                        bc_r = 0.12 * F.smooth_l1_loss(actor.mean_only(rn_obs[ri]), rn_act[ri], beta=0.1)
                        a_opt.zero_grad(set_to_none=True); bc_r.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), 0.5); a_opt.step()
                if fused_roll_x is not None and (not a.roll_specialist) and it < 60 and len(fused_roll_x) >= 16:
                    bc_rlbs = min(256, len(fused_roll_x))
                    for _ in range(4):
                        rli = torch.randint(0, len(fused_roll_x), (bc_rlbs,), device=dev)
                        bc_rl = 0.20 * F.smooth_l1_loss(actor.mean_only(fused_roll_x[rli]), fused_roll_y[rli], beta=0.1)
                        a_opt.zero_grad(set_to_none=True); bc_rl.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), 0.5); a_opt.step()
                elif roll_mc_d is not None and (not a.roll_specialist) and it < 30 and len(roll_mc_d['obs']) >= 16:
                    with torch.no_grad():
                        rl_obs = obs_norm(roll_mc_d['obs'])
                        rl_act = roll_mc_d['act']
                    bc_rlbs = min(128, len(rl_obs))
                    n_rl_bc_it = 8
                    w_rl_bc_it = 0.38
                    for _ in range(n_rl_bc_it):
                        rli = torch.randint(0, len(rl_obs), (bc_rlbs,), device=dev)
                        bc_rl = w_rl_bc_it * F.smooth_l1_loss(actor.mean_only(rl_obs[rli]), rl_act[rli], beta=0.1)
                        a_opt.zero_grad(set_to_none=True); bc_rl.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), 0.5); a_opt.step()
                if fused_gt_x is not None and (not a.getup_specialist) and (not a.roll_specialist) and it < 60 and len(fused_gt_x) >= 16:
                    bc_gtbs = min(256, len(fused_gt_x))
                    for _ in range(4):
                        gti = torch.randint(0, len(fused_gt_x), (bc_gtbs,), device=dev)
                        bc_gt = 0.20 * F.smooth_l1_loss(actor.mean_only(fused_gt_x[gti]), fused_gt_y[gti], beta=0.1)
                        a_opt.zero_grad(set_to_none=True); bc_gt.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), 0.5); a_opt.step()
                if a.getup_specialist and a.getup_discovery and disc_zero_ready[0]:
                    s_hi_d = max(0.030, 0.14 - 0.110 * min(1.0, float(it) / 90.0))
                    actor.log_std_h.data.clamp_(math.log(0.025), math.log(s_hi_d))
                elif a.roll_specialist and roll_zero_ready[0]:
                    s_hi_r = max(0.040, 0.14 - 0.100 * min(1.0, float(max(0, it - roll_zero_it[0])) / 60.0))
                    actor.log_std_h.data.clamp_(math.log(0.030), math.log(s_hi_r))
                elif a.roll_specialist:
                    actor.log_std_h.data.clamp_(math.log(0.06), math.log(0.26))
                elif a.getup_specialist and (not a.getup_backward_chain):
                    actor.log_std_h.data.clamp_(math.log(0.06), math.log(0.28))
                elif a.getup_specialist:
                    actor.log_std_h.data.clamp_(math.log(0.06), math.log(0.28))
                else:
                    actor.log_std_h.data.clamp_(math.log(0.06), math.log(0.24))
                if len(mocap_d['brake_trans_obs']) >= 16 and not a.getup_specialist and not a.jog_specialist and not a.roll_specialist and it < 35:
                    with torch.no_grad():
                        bt_obs = obs_norm(mocap_d['brake_trans_obs'])
                        bt_act = mocap_d['brake_trans_act']
                    bt_bs = min(128, len(bt_obs))
                    for _ in range(3):
                        bi = torch.randint(0, len(bt_obs), (bt_bs,), device=dev)
                        bc_bt = 0.14 * F.smooth_l1_loss(actor.mean_only(bt_obs[bi]), bt_act[bi], beta=0.1)
                        a_opt.zero_grad(set_to_none=True); bc_bt.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), 0.5); a_opt.step()
                if a.getup_specialist and a.getup_discovery and disc_zero_ready[0]:
                    s_hi_d = max(0.030, 0.14 - 0.110 * min(1.0, float(it) / 90.0))
                    actor.log_std_a.data.clamp_(math.log(0.025), math.log(s_hi_d))
                elif a.roll_specialist and roll_zero_ready[0]:
                    s_hi_r = max(0.040, 0.14 - 0.100 * min(1.0, float(max(0, it - roll_zero_it[0])) / 60.0))
                    actor.log_std_a.data.clamp_(math.log(0.030), math.log(s_hi_r))
                elif a.roll_specialist:
                    actor.log_std_a.data.clamp_(math.log(0.06), math.log(0.22))
                elif a.getup_specialist and (not a.getup_backward_chain):
                    actor.log_std_a.data.clamp_(math.log(0.05), math.log(0.26))
                elif a.getup_specialist:
                    actor.log_std_a.data.clamp_(math.log(0.05), math.log(0.24))
                elif a.jog_specialist:
                    actor.log_std_a.data.clamp_(math.log(0.06), math.log(0.20))
                else:
                    actor.log_std_a.data.clamp_(math.log(0.04), math.log(0.16))

            if heartbeat is not None:
                heartbeat.beat()
            it += 1
            it_ref[0] = it
            if a.jog_specialist or a.roll_specialist or a.step_over_specialist:
                push_prob_ref[0] = 0.0
            elif a.init_bridge is not None:
                cmd_scale_ref[0] = min(1.0, 0.50 + 0.50 * float(it) / 15.0)
                if it < 15 or last_det_surv[0] < 0.70:
                    push_prob_ref[0] = 0.0
                else:
                    push_prob_ref[0] = min(0.30, 0.30 * float(it - 15) / 25.0)
            elif a.resume is not None:
                push_prob_ref[0] = 0.45
            else:
                if it < 20:
                    push_prob_ref[0] = 0.0
                elif it < 60:
                    push_prob_ref[0] = 0.35 * float(it - 20) / 40.0
                else:
                    push_prob_ref[0] = 0.35
            if a.roll_specialist and it % 5 == 0:
                bn, bpass, bclr, smdx, bstood = roll_spec_win
                mdx_v = (smdx / bn) if bn > 0 else 3.00
                clr_r = (bclr / bn) if bn > 0 else 0.0
                pass_r = (bpass / bn) if bn > 0 else 0.0
                stood_r = (bstood / bn) if bn > 0 else 0.0
                at_target_bar = (roll_bar_lo_z[0] >= 0.319) and (roll_bar_up_z[0] <= 1.251)
                if bn >= 60 and (not at_target_bar):
                    if clr_r >= 0.55:
                        d_lo, d_up = 0.04, 0.06
                    elif clr_r >= 0.35 or stood_r >= 0.50:
                        d_lo, d_up = 0.025, 0.04
                    elif clr_r >= 0.20 or pass_r >= 0.55:
                        d_lo, d_up = 0.015, 0.025
                    else:
                        d_lo, d_up = 0.0, 0.0
                    if d_lo > 0.0 or d_up > 0.0:
                        roll_bar_lo_z[0] = min(0.32, round(roll_bar_lo_z[0] + d_lo, 3))
                        roll_bar_up_z[0] = max(1.25, round(roll_bar_up_z[0] - d_up, 3))
                    if (roll_bar_lo_z[0] >= 0.319) and (roll_bar_up_z[0] <= 1.251) and (not roll_zero_reset_done[0]):
                        best_score = -999.0
                        roll_zero_reset_done[0] = True
                        roll_zero_ready[0] = True
                        roll_zero_it[0] = it
                print(
                    f'[RollSpec] it={it} F=0.0N lo={roll_bar_lo_z[0]:.3f} up={roll_bar_up_z[0]:.3f} bar_n={bn} min_dx={mdx_v:.3f} passed={bpass}({pass_r:.2f}) cleared={bclr}({clr_r:.2f}) stood={bstood}({stood_r:.2f})',
                    flush=True,
                )
                roll_spec_win = [0, 0, 0, 0.0, 0]
            if a.getup_specialist and a.getup_discovery and it % 5 == 0:
                if disc_assist_N is not None:
                    for s_i in range(4):
                        c_s, sc_s, _, _ = disc_slot_win[s_i]
                        if c_s >= 32:
                            sr_s = sc_s / c_s
                            f_cur_s = float(disc_assist_N[s_i].item())
                            d_f = (15.0, 10.0, 6.0, 4.0) if f_cur_s <= 80.0 else (30.0, 20.0, 12.0, 6.0)
                            if sr_s >= 0.70:
                                disc_assist_N[s_i] = max(0.0, f_cur_s - d_f[0])
                            elif sr_s >= 0.50:
                                disc_assist_N[s_i] = max(0.0, f_cur_s - d_f[1])
                            elif sr_s >= 0.35:
                                disc_assist_N[s_i] = max(0.0, f_cur_s - d_f[2])
                            elif sr_s >= 0.25:
                                disc_assist_N[s_i] = max(0.0, f_cur_s - d_f[3])
                    getup_assist_ref[0] = round(float(disc_assist_N.mean().item()), 1)
                    if float(disc_assist_N.max().item()) <= 0.1 and (not disc_zero_reset_done[0]):
                        best_score = -999.0
                        disc_zero_reset_done[0] = True
                        disc_zero_ready[0] = True
                else:
                    getup_assist_ref[0] = 0.0
                def _dfmt(s_i: int) -> str:
                    c, sc, smx, sed = disc_slot_win[s_i]
                    f_s = int(round(float(disc_assist_N[s_i].item()))) if disc_assist_N is not None else 0
                    return f'mx={smx/c:.2f} end={sed/c:.2f} sr={sc/c:.2f} F={f_s}N' if c > 0 else f'n=0 F={f_s}N'
                print(f'[Discovery] it={it} sup({_dfmt(0)}) pro({_dfmt(1)}) sid({_dfmt(2)}) knl({_dfmt(3)})', flush=True)
                disc_slot_win = [[0, 0, 0.0, 0.0] for _ in range(4)]
            if a.getup_specialist and a.getup_height_ladder and win_gt_fr[0] >= 140:
                fr_r = win_gt_fr[1] / win_gt_fr[0]
                fr_pz = win_gt_fr_pz[0] / max(1, win_gt_fr_pz[1])
                sup_r = (fam_win[0][1] / fam_win[0][0]) if fam_win[0][0] > 0 else 0.0
                pro_r = (fam_win[2][1] / fam_win[2][0]) if fam_win[2][0] > 0 else 0.0
                sid_r = (fam_win[3][1] / fam_win[3][0]) if fam_win[3][0] > 0 else 0.0
                fr_idx_cur = np.nonzero((fallen_pz0_np >= ladder_pz_lo[0]) & (fallen_pz0_np <= ladder_pz_lo[0] + 0.10))[0] if len(fallen_pz0_np) == n_fallen_tpl else np.empty((0,), dtype=np.int64)
                fr_t_ok = float((tpl_ema_sr[fr_idx_cur] >= 0.40).mean()) if len(fr_idx_cur) else 0.0
                if ladder_pz_lo[0] > 0.0 and it >= ladder_next_step_it[0]:
                    prev_pz_lo = ladder_pz_lo[0]
                    if fr_r >= 0.55:
                        ladder_pz_lo[0] = max(0.0, round(ladder_pz_lo[0] - 0.04, 2))
                    elif fr_r >= 0.38 or (fr_t_ok >= 0.45 and fr_r >= 0.30):
                        ladder_pz_lo[0] = max(0.0, round(ladder_pz_lo[0] - 0.02, 2))
                    if ladder_pz_lo[0] < prev_pz_lo:
                        ladder_next_step_it[0] = it + 4
                    if ladder_pz_lo[0] <= 0.16 and (not ladder_zero_reset_done[0]):
                        best_score = -999.0
                        ladder_zero_reset_done[0] = True
                print(
                    f'[HeightLadder] it={it} pz_lo={ladder_pz_lo[0]:.2f} fr_succ={fr_r:.2f} fr_t_ok={fr_t_ok:.2f} fr_end_pz={fr_pz:.2f} '
                    f'(sup={sup_r:.2f} pro={pro_r:.2f} sid={sid_r:.2f})',
                    flush=True,
                )
                win_gt_fr = [0, 0]; win_gt_fr_pz = [0.0, 0]
                for fi_k in range(n_gt_fam):
                    fam_win[fi_k] = [0, 0]
            elif a.getup_specialist and a.getup_gravity_curriculum and win_gt_flat[0] >= 140:
                flat_r = win_gt_flat[1] / win_gt_flat[0]
                mid_r = (win_gt_mid[1] / win_gt_mid[0]) if win_gt_mid[0] > 0 else 0.0
                mean_end_pz = win_gt_flat_pz[0] / max(1, win_gt_flat_pz[1])
                sup_r = (fam_win[0][1] / fam_win[0][0]) if fam_win[0][0] > 0 else flat_r
                pro_r = (fam_win[2][1] / fam_win[2][0]) if fam_win[2][0] > 0 else flat_r
                sid_r = (fam_win[3][1] / fam_win[3][0]) if fam_win[3][0] > 0 else flat_r
                min_3 = min(sup_r, pro_r, sid_r)
                if getup_g_ref[0] < 9.81:
                    if flat_r >= 0.60 and min_3 >= 0.40:
                        getup_g_ref[0] = min(9.81, round(getup_g_ref[0] + 0.70, 2))
                    elif flat_r >= 0.42 and min_3 >= 0.20:
                        getup_g_ref[0] = min(9.81, round(getup_g_ref[0] + 0.45, 2))
                    elif flat_r >= 0.25 or (mid_r >= 0.55 and mean_end_pz >= 0.50):
                        getup_g_ref[0] = min(9.81, round(getup_g_ref[0] + 0.25, 2))
                    wm_grav[0, 2] = -float(getup_g_ref[0])
                    wp.synchronize()
                    if getup_g_ref[0] >= 9.80 and (not grav_earth_reset_done[0]):
                        best_score = -999.0
                        grav_earth_reset_done[0] = True
                print(
                    f'[GravGetup] it={it} g={getup_g_ref[0]:.2f} flat={flat_r:.2f} '
                    f'(sup={sup_r:.2f} pro={pro_r:.2f} sid={sid_r:.2f}) mid={mid_r:.2f} end_pz={mean_end_pz:.2f}',
                    flush=True,
                )
                win_gt_flat = [0, 0]; win_gt_mid = [0, 0]; win_gt_flat_pz = [0.0, 0]
                for fi_k in range(n_gt_fam):
                    fam_win[fi_k] = [0, 0]
            elif a.getup_specialist and (not a.getup_backward_chain) and fam_assist_N is not None:
                for fi_k in fam_active_ids:
                    if fam_win[fi_k][0] >= 24:
                        sr_k = fam_win[fi_k][1] / fam_win[fi_k][0]
                        fam_last_sr[fi_k] = sr_k
                        cur_f = float(fam_assist_N[fi_k].item())
                        if sr_k >= 0.55 and cur_f > 0.0:
                            fam_assist_N[fi_k] = max(0.0, round(cur_f - 30.0, 1))
                        elif sr_k >= 0.35 and cur_f > 0.0:
                            fam_assist_N[fi_k] = max(0.0, round(cur_f - 15.0, 1))
                        elif sr_k < 0.08 and it < 40 and cur_f < 560.0:
                            fam_assist_N[fi_k] = min(560.0, round(cur_f + 15.0, 1))
                        fam_win[fi_k] = [0, 0]
                getup_assist_ref[0] = round(float(fam_assist_N[fam_active_ids].mean().item()), 1) if fam_active_ids else 0.0
                max_f_gt = float(fam_assist_N[fam_active_ids].max().item()) if fam_active_ids else 0.0
                if max_f_gt <= 0.1 and (not fam_zero_reset_done[0]):
                    best_score = -999.0
                    fam_zero_reset_done[0] = True
                if it % 2 == 0:
                    short_nm = ('sup', 'supr', 'pro', 'sid', 'push', 'knl', 'tri', 'lng', 'sqt', 'cmuF', 'cmuM')
                    fam_str = ' '.join(f'{short_nm[fi_k]}:{int(round(float(fam_assist_N[fi_k].item())))}({fam_last_sr[fi_k]:.2f})' for fi_k in fam_active_ids)
                    print(f'[HoST Fam] it={it} mean_F={getup_assist_ref[0]:.1f} max_F={max_f_gt:.1f} | {fam_str}', flush=True)
            elif a.getup_specialist and (not a.getup_backward_chain) and (not a.getup_discovery) and win_gt_flat[0] >= 180:
                flat_r = win_gt_flat[1] / win_gt_flat[0]
                mid_r = (win_gt_mid[1] / win_gt_mid[0]) if win_gt_mid[0] > 0 else 0.0
                mean_end_pz = win_gt_flat_pz[0] / max(1, win_gt_flat_pz[1])
                if getup_assist_ref[0] > 0.0:
                    if flat_r >= 0.45:
                        getup_assist_ref[0] = max(0.0, round(getup_assist_ref[0] - 25.0, 1))
                    elif flat_r >= 0.25 or (mid_r >= 0.55 and mean_end_pz >= 0.55):
                        getup_assist_ref[0] = max(0.0, round(getup_assist_ref[0] - 15.0, 1))
                    elif flat_r >= 0.15 and mid_r >= 0.45:
                        getup_assist_ref[0] = max(0.0, round(getup_assist_ref[0] - 10.0, 1))
                    if getup_assist_ref[0] <= 0.1:
                        best_score = -999.0
                print(f'[HoST Getup Assist] it={it} flat_succ={flat_r:.3f} mid_succ={mid_r:.3f} end_pz={mean_end_pz:.3f} assist_N={getup_assist_ref[0]:.1f}', flush=True)
                win_gt_flat = [0, 0]
                win_gt_mid = [0, 0]
                win_gt_flat_pz = [0.0, 0]
            if a.getup_specialist and a.getup_backward_chain and win_gt[0] >= 120:
                gt_succ_r = win_gt[1] / win_gt[0]
                if gt_succ_r >= 0.45 and getup_stage_lo[0] > 0.0:
                    getup_stage_lo[0] = max(0.0, round(getup_stage_lo[0] - 0.08, 2))
                    if getup_stage_lo[0] <= 0.01:
                        best_score = -999.0
                print(f'[Backward-Chain] it={it} gt_succ={gt_succ_r:.3f} stage_lo={getup_stage_lo[0]:.2f}', flush=True)
                win_gt = [0, 0]
            surv_rt = round(win_surv[1] / win_surv[0], 4) if win_surv[0] > 0 else None
            if win_surv[0] >= 120:
                win_surv[0] //= 2; win_surv[1] //= 2
            is_last = (time.monotonic() - started >= a.seconds) or (it >= a.iterations) or (a.out / 'STOP').exists()
            det_m = {}
            if it % max(1, int(a.eval_every)) == 0 or is_last:
                det_m = _run_det_axis_eval()
                last_det_surv[0] = float(det_m['det_surv'])
                last_det_getup[0] = float(det_m.get('det_getup_rate') or 0.0)
                raw_cur = det_m.pop('raw_cur')
                _stagger_getup_horizons()
                pp = det_m.pop('per_profile', None)
                if a.jog_specialist:
                    jog_score = round(
                        10.0 * float(det_m['det_jog_surv'])
                        + 35.0 * min(float(det_m['det_jog_flight']), 0.28)
                        + 4.0 * min(float(det_m['det_jog_elb']), 1.65)
                        + 0.80 * min(float(det_m['det_jog_sh_pitch_min']), 52.0)
                        - 0.80 * max(0.0, 38.0 - float(det_m['det_jog_sh_pitch_min']))
                        + 12.0 * min(float(det_m['det_jog_hand_amp']), 0.55)
                        - 10.0 * max(0.0, float(det_m['det_jog_hand_fwd']) - 0.14)
                        - 4.0 * abs(float(det_m['det_jog_vf']) - 1.90)
                        - 8.0 * max(0.0, float(det_m['det_jog_hand_lat']) - 0.26),
                        4,
                    )
                    det_m['det_jog_score'] = jog_score
                    cand_score = jog_score
                    save_ok = (cand_score > best_score) and (float(det_m['det_jog_surv']) >= 0.80)
                elif a.roll_specialist:
                    roll_score = round(
                        18.0 * float(det_m.get('det_roll_clear') or 0.0)
                        + 8.0 * float(det_m['det_roll_clean'] or 0.0)
                        + 4.0 * float(det_m['det_roll_surv'] or 0.0)
                        + 6.0 * (1.0 - max(0.0, float(det_m['det_roll_min_up'] or 1.0)))
                        - 8.0 * max(0.0, float(det_m['det_roll_min_hz'] or 1.6) - 1.15)
                        - 18.0 * max(0.0, 0.18 - float(det_m['det_roll_min_hz'] or 0.30)),
                        4,
                    )
                    det_m['det_roll_score'] = roll_score
                    cand_score = roll_score
                    save_ok = (cand_score > best_score) and (float(det_m.get('det_roll_clear') or 0.0) >= 0.10)
                elif a.getup_specialist:
                    gu_r = float(det_m.get('det_getup_rate') or 0.0)
                    gu_t = float(det_m.get('det_getup_time_s') or 6.0)
                    gu_min = min(
                        float(det_m.get('det_getup_supine') or 0.0),
                        float(det_m.get('det_getup_prone') or 0.0),
                        float(det_m.get('det_getup_side') or 0.0),
                    )
                    getup_score = round(25.0 * gu_r + 6.0 * gu_min - 1.0 * min(gu_t, 6.0), 4)
                    det_m['det_getup_score'] = getup_score
                    cand_score = getup_score
                    save_ok = (cand_score > best_score) and (gu_r >= 0.05)
                elif a.step_over_specialist:
                    st_s = float(det_m.get('det_step_over_surv') or 0.0)
                    st_z = float(det_m.get('det_step_over_toe_z') or 0.0)
                    st_vf = float(pp['step_over']['meas']['vf']) if (pp and 'step_over' in pp) else 0.72
                    step_over_score = round(14.0 * st_s + 45.0 * min(st_z, 0.34) - 8.0 * abs(st_vf - 0.72), 4)
                    det_m['det_step_over_score'] = step_over_score
                    cand_score = step_over_score
                    save_ok = (cand_score > best_score) and (st_s >= 0.85)
                else:
                    cand_score = float(det_m['det_axis_score']) + (8.0 * float(det_m.get('det_getup_rate') or 0.0) if getup_eval_enabled else 0.0)
                    save_ok = (cand_score > best_score) and (float(det_m['det_surv']) >= 0.70)
                if save_ok:
                    best_score = cand_score
                    save_ckpt('best', it)
                    if pp is not None:
                        (a.out / 'eval_axis.json').write_text(json.dumps(dict(**det_m, per_profile=pp), indent=2))
                if is_last and pp is not None:
                    (a.out / 'eval_axis_last.json').write_text(json.dumps(dict(**det_m, per_profile=pp), indent=2))

            row = dict(
                algo='axis_loco_v1', iteration=it, steps=total_steps,
                decisions_per_s=round((roll_steps * n) / collect_s, 1),
                rew_mean=round(float(rew_buf.mean()), 3),
                surv_rate=surv_rt,
                tr_err_fwd=round(float(np.mean(ef_l)), 3) if ef_l else None,
                tr_err_lat=round(float(np.mean(el_l)), 3) if el_l else None,
                tr_err_yaw=round(float(np.mean(ey_l)), 3) if ey_l else None,
                tr_err_h=round(float(np.mean(eh_l)), 3) if eh_l else None,
                **det_m,
                vl=round(vl_sum / max(1, c_cnt), 5),
                kl=round(act_stats['kl'], 5), reverted=reverted, lr_mult=round(lr_mult, 4),
                wall=round(time.monotonic() - started, 1),
            )
            if a.getup_specialist:
                row['assist_N'] = round(getup_assist_ref[0], 1)
                if a.getup_gravity_curriculum:
                    row['gravity_g'] = round(getup_g_ref[0], 2)
                if a.getup_height_ladder:
                    row['pz_lo'] = round(ladder_pz_lo[0], 2)
                if a.getup_backward_chain:
                    row['stage_lo'] = round(getup_stage_lo[0], 2)
            log.write(json.dumps(row) + '\n'); log.flush()
            print(json.dumps(row), flush=True)
            if it % max(1, a.save_every) == 0:
                save_ckpt(f'{it:05d}', it)
            if a.roll_specialist and roll_zero_ready[0] and it >= 40 and float(det_m.get('det_roll_clear') or 0.0) >= 0.85 and float(det_m.get('det_roll_surv') or 0.0) >= 0.90:
                print(f'[Roll Specialist Early Stop] it={it} det_roll_clear={det_m.get("det_roll_clear")} det_roll_surv={det_m.get("det_roll_surv")}', flush=True)
                break
            if a.getup_specialist and it >= 75 and getup_assist_ref[0] <= 0.1 and float(det_m.get('det_getup_rate') or 0.0) >= 0.80 and ((not a.getup_backward_chain) or getup_stage_lo[0] <= 0.01) and ((not a.getup_gravity_curriculum) or getup_g_ref[0] >= 9.80) and ((not a.getup_height_ladder) or ladder_pz_lo[0] <= 0.16):
                print(f'[Getup Specialist Early Stop] it={it} det_getup_rate={det_m.get("det_getup_rate")} assist_N=0.0', flush=True)
                break

        save_ckpt('final', it)
    finally:
        if saved_last != it:
            save_ckpt('final', it)
        if heartbeat is not None:
            heartbeat.close()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cloud-unthrottled', action='store_true')
    p.add_argument('--mirror-equivariant', action='store_true')
    p.add_argument('--walk-clip-npz', type=Path, required=True)
    p.add_argument('--omni-clips-npz', type=Path, default=None)
    p.add_argument('--jog-clips-npz', type=Path, default=None)
    p.add_argument('--roll-clips-npz', type=Path, default=None)
    p.add_argument('--extra-clips-npz', type=Path, default=None)
    p.add_argument('--getup-clips-npz', type=Path, default=None)
    p.add_argument('--roll-prob', type=float, default=0.14)
    p.add_argument('--arena-curriculum', action='store_true')
    p.add_argument('--arena-prob', type=float, default=0.30)
    p.add_argument('--arm-kp-scale', type=float, default=1.0)
    p.add_argument('--arm-kd-scale', type=float, default=1.0)
    p.add_argument('--elv-kp-scale', type=float, default=1.0)
    p.add_argument('--bc-demos-pt', type=Path, default=None)
    p.add_argument('--bc-steps', type=int, default=1200)
    p.add_argument('--bc-aux-coef', type=float, default=0.25)
    p.add_argument('--hybrid-mocap-reanchor', action='store_true')
    p.add_argument('--jog-specialist', action='store_true')
    p.add_argument('--roll-specialist', action='store_true')
    p.add_argument('--step-over-specialist', action='store_true')
    p.add_argument('--getup-specialist', action='store_true')
    p.add_argument('--getup-backward-chain', action='store_true')
    p.add_argument('--getup-gravity-curriculum', action='store_true')
    p.add_argument('--getup-height-ladder', action='store_true')
    p.add_argument('--ladder-pz-lo', type=float, default=0.60)
    p.add_argument('--getup-discovery', action='store_true')
    p.add_argument('--getup-discovery-all-poses', action='store_true')
    p.add_argument('--disc-init-assist', type=float, default=440.0)
    p.add_argument('--disc-init-slots', type=str, default=None)
    p.add_argument('--max-fallen-tpl', type=int, default=84)
    p.add_argument('--arena-model', action='store_true')
    p.add_argument('--extra-obs-dim', type=int, default=0)
    p.add_argument('--skip-spec-bc', action='store_true')
    p.add_argument('--fuse-jog-ckpt', type=Path, default=None)
    p.add_argument('--fuse-slow-ckpt', type=Path, default=None)
    p.add_argument('--fuse-roll-ckpt', type=Path, default=None)
    p.add_argument('--fuse-step-over-ckpt', type=Path, default=None)
    p.add_argument('--fuse-getup-ckpt', type=Path, default=None)
    p.add_argument('--eval-every', type=int, default=10)
    p.add_argument('--templates-npz', type=Path, required=True)
    p.add_argument('--base-ckpt', type=Path, default=None)
    p.add_argument('--init-bridge', type=Path, default=None)
    p.add_argument('--resume', type=Path, default=None)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--worlds', type=int, default=512)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--horizon', type=int, default=500)
    p.add_argument('--alpha-smooth', type=float, default=0.65)
    p.add_argument('--mapper-iters', type=int, default=15)
    p.add_argument('--iterations', type=int, default=260)
    p.add_argument('--seconds', type=float, default=2400.0)
    p.add_argument('--lr', type=float, default=1.0e-4)
    p.add_argument('--critic-lr', type=float, default=5e-4)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=2048)
    p.add_argument('--critic-warmup', type=int, default=5)
    p.add_argument('--save-every', type=int, default=25)
    p.add_argument('--pause-ms', type=float, default=9.0)
    p.add_argument('--substep-pause-ms', type=float, default=3.5)
    p.add_argument('--warp-limit', type=float, default=4.2e9)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261217)
    return p.parse_args()


def main():
    a = parse_args()
    _train_main(a)


if __name__ == '__main__':
    main()
