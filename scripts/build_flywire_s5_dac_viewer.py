"""Build standalone 3D Walking Lab viewer + review page for Stage 5 Interior-Trigger FlyWire Binary-DAC.

Drives `FlyWireDACPolicy` exclusively via binary `{0, 1}^{24}` optogenetic stimulation
on real unmodified FlyWire v783 interior trigger neurons `U = U_fwd ∪ U_lat ∪ U_turn ∪ U_height`
flowing strictly through frozen synapses `U -> H -> L_post -> M` alongside fast reflexes `P -> L_prop -> M`.
Includes non-clipping fly-swatter visuals and fruit-fly head asset.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import gzip
import html
import json
import math
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from human_fly.arena_rollout import WALL_MINE_BODY_NAMES, compute_course_score, scenario_time_target_s
from human_fly.axis_symmetry import build_symmetric_stand_qpos, pelvis_heading_cs
from human_fly.common_evaluation import (
    DT,
    HORIZON,
    RecoverableFallTracker,
    RollTolerantFallTracker,
    failure_outcome,
    should_continue,
)
from human_fly.disturbances import FallMonitor
from human_fly.flywire_dac_policy import DEFAULT_DAC_CONFIG, load_flywire_dac_policy
from human_fly.flywire_dac_vision import VISION_SCENARIO_SPECS, eval_vision_scenario_step
from human_fly.free_mocap import BODY
from human_fly.measurements import AlignedBalanceSampler
from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import sha256


def _sanitize_json(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj
from human_fly.terrain_arena import (
    ARENA_BODY,
    EXTRA_SENSORY_DIM,
    EXTRA_SENSORY_DIM_S13,
    ROLLER_RADIUS,
    CentralComplexHazardMemory,
    LandmineController,
    SarlaccController,
    StanceSupportTracker,
    apply_arena_layout,
    build_or_load_arena_model,
    compute_hazard_gaze_cue,
    get_leg_actuator_indices,
    get_loose_rock_body_ids,
    local_ground_z,
    read_loose_poses,
    read_roller_poses,
    sample_lookdown_heightmap_cpu,
    sample_tactile_and_golgi_cpu,
    set_floor_collision_enabled,
    transform_layout_to_world,
)
from human_fly.three_export import PackedArrays, geometry
from scripts.build_bal4_viewer import raw_input, shift_aligned_times
from scripts.build_flywire_s4_viewer import (
    DEFAULT_INIT_STATES_NPZ,
    DEFAULT_SELECTION_REPORT,
    InitStateReviewWorld,
)

DEFAULT_DAC_CKPT = Path('/home/mark/tmp/human-fly/agy/s5_flywire_dac/out_flywire_dac_s5/dac-best.pt')
DEFAULT_DAC_EVAL = Path('/home/mark/tmp/human-fly/agy/s5_flywire_dac/out_flywire_dac_s5/eval_dac_s5.json')


def make_dac_viewer_specs(ckpt: str, steps: int, *, include_dac_roll: bool = False) -> list[dict]:
    """Curated Stage 13 autonomous vision sections (A1–A3, B1–B4, C1–C4, G1–G3, P1–P3) + compact DAC reference (D1–D4)."""
    g_dac = '6 · Scripted Binary-DAC Reference (D1–D4)'
    specs_v = [
        dict(
            slug=slug,
            short_id=str(sc.get('short_id', '')),
            case_id='calm-000',
            ckpt=ckpt,
            controller_type='flywire-dac-s5-vision',
            algo='upstream_vision_ste',
            steps=steps,
            group=str(sc.get('section', '1 · Autonomous Vision -> FlyWire Triggers')),
            base_label=sc['title'],
            reason=sc['reason'],
            horizon_ticks=int(sc.get('horizon_ticks', 1000)),
            preroll_ticks=40,
            scenario=sc,
            pulses=list(sc.get('pulses', [])),
        )
        for slug, sc in VISION_SCENARIO_SPECS.items()
        if include_dac_roll or slug not in ('vis-05-double-bar-roll', 'vis-10-corridor-double-bar-roll')
    ]
    specs_dac = [
        dict(
            slug='dac-01-speed-ramp',
            short_id='D1',
            case_id='calm-000',
            ckpt=ckpt,
            controller_type='flywire-dac-s5',
            algo='interior_binary_dac',
            steps=steps,
            group=g_dac,
            base_label='[D1] Scripted DAC · Quiet Stand & Speed Ramp (Stand -> Walk -> Jog -> Stand)',
            reason='Binary stimulation on U_fwd only: neutral 000000 quiet stand -> slow 0.6 m/s -> normal 1.05 m/s -> jog 1.80 m/s -> walk -> quiet stand.',
            horizon_ticks=1000,
            quiet_start=True,
            preroll_ticks=0,
            schedule=[
                (0.0, 2.5, 'stand (000000)', [0.00, 0.0, 0.0, 0.0]),
                (2.5, 6.0, 'slow_walk', [0.60, 0.0, 0.0, 0.0]),
                (6.0, 10.5, 'normal_walk', [1.05, 0.0, 0.0, 0.0]),
                (10.5, 14.5, 'jog_run', [1.80, 0.0, 0.0, 0.0]),
                (14.5, 17.5, 'normal_walk', [1.05, 0.0, 0.0, 0.0]),
                (17.5, 20.0, 'stand (000000)', [0.00, 0.0, 0.0, 0.0]),
            ],
            pulses=[],
        ),
        dict(
            slug='dac-05-4axis-choreo',
            short_id='D2',
            case_id='calm-000',
            ckpt=ckpt,
            controller_type='flywire-dac-s5',
            algo='interior_binary_dac',
            steps=steps,
            group=g_dac,
            base_label='[D2] Scripted DAC · Combined 4-Axis Choreography',
            reason='Simultaneous binary combinations across U_fwd, U_lat, U_turn, and U_height: jog -> deep crouch left turn -> strafe right -> relaxed walk.',
            horizon_ticks=1000,
            quiet_start=False,
            preroll_ticks=40,
            schedule=[
                (0.0, 3.0, 'normal_walk', [1.05, 0.00, 0.00, 0.00]),
                (3.0, 7.0, 'jog', [1.80, 0.00, 0.00, 0.00]),
                (7.0, 11.5, 'crouch_turn_left', [0.65, 0.00, 0.75, -0.16]),
                (11.5, 15.5, 'strafe_right_turn', [0.10, -0.65, -0.25, 0.00]),
                (15.5, 20.0, 'normal_walk', [1.05, 0.00, 0.00, 0.00]),
            ],
            pulses=[],
        ),
        dict(
            slug='dac-08-head-jab-recovery',
            short_id='D3',
            case_id='calm-000',
            ckpt=ckpt,
            controller_type='flywire-dac-s5',
            algo='interior_binary_dac',
            steps=steps,
            group=g_dac,
            base_label='[D3] Scripted DAC · Walk + 165 N Frontal Head Swatter Strike',
            reason='High head_neck swatter strike (-165 N) during normal-walk binary trigger: P->L_prop->M reflexes arrest stagger and return to commanded walk.',
            horizon_ticks=1000,
            quiet_start=False,
            preroll_ticks=40,
            schedule=[
                (0.0, 20.0, 'normal_walk', [1.05, 0.0, 0.0, 0.0]),
            ],
            pulses=[
                dict(start_tick=200, duration_ticks=5, body='head_neck', force=[-165.0, 0.0, 0.0]),
            ],
        ),
    ]
    if include_dac_roll:
        specs_dac.append(dict(
            slug='dac-09-double-bar-roll',
            short_id='D4',
            case_id='calm-000',
            ckpt=ckpt,
            controller_type='flywire-dac-s5',
            algo='interior_binary_dac',
            steps=steps,
            group=g_dac,
            base_label='[D4] Scripted DAC · Physical Double-Bar Dive Roll & Walk Recovery',
            reason='Binary stimulation on U_height=-0.23 m (h_height=-0.90) dives through a real physical [0.32 m, 1.25 m] double-bar corridor gate before rolling back to upright walk.',
            horizon_ticks=1000,
            quiet_start=False,
            preroll_ticks=40,
            roll_grace_s=6.0,
            roll_zone_window=(3.6, 10.5),
            static_layout=dict(
                low_bars=[
                    dict(x=5.6, y=0.0, height=0.45, bar_bottom_z=1.25, lower_bar_top_z=0.32, width_y=2.4, depth_x=0.22, is_roll_gate=True),
                ],
                walls=[
                    dict(x=5.6, y=1.35, yaw=0.0, size_x=3.0, size_y=0.26, size_z=1.8),
                    dict(x=5.6, y=-1.35, yaw=0.0, size_x=3.0, size_y=0.26, size_z=1.8),
                ],
            ),
            schedule=[
                (0.0, 2.5, 'normal_walk', [1.05, 0.0, 0.0, 0.0]),
                (2.5, 4.0, 'roll_approach', [1.80, 0.0, 0.0, 0.0]),
                (4.0, 5.1, 'roll_trigger (-0.23m)', [1.80, 0.0, 0.0, -0.23]),
                (5.1, 20.0, 'post_roll_walk', [1.05, 0.0, 0.0, 0.0]),
            ],
            pulses=[],
        ))
    return [
        *specs_v,
        *specs_dac,
    ]


def _seg_for_time(schedule: list[tuple[float, float, str, list[float]]], t_s: float):
    for t0, t1, lbl, cmd4 in schedule:
        if t0 <= t_s < t1:
            return lbl, cmd4
    return schedule[-1][2], schedule[-1][3]


def record_dac_viewer_episode(
    world: InitStateReviewWorld,
    sampler: AlignedBalanceSampler,
    scene: mujoco.MjvScene,
    option: mujoco.MjvOption,
    camera: mujoco.MjvCamera,
    policy,
    base_case: dict,
    spec: dict,
    output_dir: Path,
    geometry_data: dict | None,
    *,
    hide_tendons: bool = False,
    stand_pose: np.ndarray | None = None,
    recoverable_falls: bool = True,
    max_down_s: float = 6.5,
) -> tuple[dict, dict, list[dict]]:
    torch.set_num_threads(1)
    m, d = world.model, world.data
    pelvis_id = int(m.body('pelvis').id)
    head_id = int(m.body('head_neck').id)
    tr_id, cr_id = int(m.body('toes_r').id), int(m.body('calcn_r').id)
    tl_id, cl_id = int(m.body('toes_l').id), int(m.body('calcn_l').id)
    thor_id = int(m.body('thoracic1').id)
    hr_id, hl_id = int(m.body('hand_r').id), int(m.body('hand_l').id)
    hum_r_id, hum_l_id = int(m.body('humerus_r').id), int(m.body('humerus_l').id)
    uln_r_id, uln_l_id = int(m.body('ulna_r').id), int(m.body('ulna_l').id)
    elb_r_q = int(m.jnt_qposadr[m.joint('elbow_flexion_r').id])
    elb_l_q = int(m.jnt_qposadr[m.joint('elbow_flexion_l').id])
    neck_fe_qadr = int(m.jnt_qposadr[m.joint('T1_head_neck_FE').id])
    wall_bids_v = [
        int(m.body(k).id)
        for k in WALL_MINE_BODY_NAMES
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, k) >= 0
    ]
    n_human = sum(1 for i in range(m.nbody) if not m.body(i).name.startswith('arena_'))
    floor_z = 0.0
    render_view = mujoco.MjData(m)
    terr_neutral = torch.zeros((1, int(getattr(policy, 'terrain_dim', 0))), dtype=torch.float32)
    if terr_neutral.shape[1] >= EXTRA_SENSORY_DIM:
        terr_neutral[0, 24] = -0.05
    case = dict(base_case)
    case['pulses'] = list(spec.get('pulses', []))
    world.set_case(case)
    apply_arena_layout(m, d, {}, floor_z=floor_z)
    world.refresh()
    if stand_pose is not None and spec.get('quiet_start'):
        nq_sp = min(len(stand_pose), m.nq)
        d.qpos[:nq_sp] = stand_pose[:nq_sp]
        d.qvel[:min(85, m.nv)] = 0.0
        d.act[:] = 0.05
        d.xfrc_applied[:] = 0.0
        if m.nmocap > 0:
            d.mocap_pos[:, 2] = floor_z - 5.0
        mujoco.mj_fwdPosition(m, d)
        mujoco.mj_fwdVelocity(m, d)
        world.rollout_start = float(d.time)
        world.refresh()
        world.monitor = FallMonitor(SimpleNamespace(model=m, data=world.view, pelvis_id=pelvis_id))
        world.monitor.sample()
        world.first_failure = None

    mem_state = None
    preroll_ticks = int(spec.get('preroll_ticks', 0))
    if preroll_ticks > 0 and not spec.get('quiet_start'):
        u_pre, _, _ = policy.codec.encode_cmd4(torch.tensor([[1.05, 0.0, 0.0, 0.0]], dtype=torch.float32))
        for _ in range(preroll_ticks):
            raw_pre = raw_input(world)
            with torch.inference_mode():
                act_pre, mem_state = policy.step(
                    torch.from_numpy(raw_pre)[None], mem_state, u_binary=u_pre,
                    terrain_obs=(terr_neutral if int(getattr(policy, 'terrain_dim', 0)) > 0 else None),
                    optogenetic_clamp=True,
                )
            world.step(act_pre[0].cpu().numpy())
            if world.first_failure is not None:
                world.set_case(case)
                mem_state = None
                break
        world.rollout_start = float(d.time)
        world.refresh()
        world.monitor = FallMonitor(SimpleNamespace(model=m, data=world.view, pelvis_id=pelvis_id))
        world.monitor.sample()
        world.first_failure = None

    rollout_start = float(world.rollout_start)
    horizon_ticks = int(spec.get('horizon_ticks', 1000))
    scenario = spec.get('scenario')
    schedule = spec.get('schedule', [(0.0, 20.0, 'autonomous_vision', [0.0, 0.0, 0.0, 0.0])])

    times, bodies, references, muscles, offsets, forces, points, telemetry = [], [], [], [], [0], [], [], []
    seg_stats: dict[str, dict] = {}
    wp_idx = 0
    origin_xy = None
    origin_ch, origin_sh = 1.0, 0.0
    vis_under_bar_pz, vis_bar_head_z, vis_pil_clears, vis_u_codes = [], [], [], []
    vis_roll_min_up, vis_roll_min_pz = [], []
    vis_last_info = {}
    roll_grace_s = float(spec.get('roll_grace_s', scenario.get('roll_grace_s', 0.0) if scenario is not None else 0.0))
    roll_tracker = RollTolerantFallTracker(roll_grace_s=roll_grace_s)
    fall_tracker = RecoverableFallTracker(max_down_s=float(max_down_s))
    roll_win = spec.get('roll_zone_window')
    roller_poses_flat: list[float] = []
    loose_poses_flat: list[float] = []
    layout_world = None
    roller_body_ids: list[int] = []
    loose_body_ids: list[int] = []
    mine_ctrl: LandmineController | None = None

    def capture_state():
        nonlocal geometry_data
        t_rel = round(float(d.time - rollout_start), 6)
        times.append(t_rel)
        mujoco.mj_copyData(render_view, m, d)
        mujoco.mj_forward(m, render_view)
        if geometry_data is None or not hide_tendons:
            mujoco.mjv_updateScene(m, render_view, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
        if geometry_data is None:
            g_raw = geometry(m, scene)
            g_raw['geoms'] = [g for g in g_raw['geoms'] if int(g['body']) < n_human]
            g_raw['parents'] = g_raw['parents'][:n_human]
            g_raw['body_names'] = g_raw['body_names'][:n_human]
            geometry_data = g_raw
        bodies.append(np.concatenate([render_view.xpos[:n_human], render_view.xquat[:n_human]], axis=1).astype(np.float32))
        if hide_tendons:
            muscles.append(np.zeros((0, 7), dtype=np.float32))
            offsets.append(offsets[-1])
        else:
            segs = []
            for g in scene.geoms[:scene.ngeom]:
                if g.objtype == mujoco.mjtObj.mjOBJ_TENDON:
                    axis = np.asarray(g.mat).reshape(3, 3)[:, 2] * g.size[2]
                    segs.append([*(g.pos - axis), *(g.pos + axis), g.size[0]])
            muscles.append(np.asarray(segs, dtype=np.float32).reshape(-1, 7))
            offsets.append(offsets[-1] + len(segs))

        aligned = shift_aligned_times(sampler.sample(desired_velocity=(1.0, 0.0), include_contacts=True), rollout_start)
        telemetry.append(dict(
            time=t_rel,
            height=float(aligned['pelvis_height']),
            pose_mae=0.0,
            balance=dict(
                feet=aligned['feet'],
                com_velocity_world=aligned['com_velocity_world'],
                upright_cosine=aligned['upright_cosine'],
            ),
            aligned_balance=aligned,
        ))
        return aligned

    sarlacc_ctrl = None
    cx_mem = CentralComplexHazardMemory()
    prev_yaw_val: float | None = None
    leg_r_act_idx, leg_l_act_idx = get_leg_actuator_indices(m)
    has_pits = False
    pit_or_sarlacc_death = False
    static_layout = spec.get('static_layout')
    if scenario is not None:
        raw0 = raw_input(world)
        origin_xy = world.data.xpos[pelvis_id, :2].astype(np.float64).copy()
        ch0_t, sh0_t = pelvis_heading_cs(torch.from_numpy(raw0).float())
        origin_ch, origin_sh = float(ch0_t), float(sh0_t)
        layout_world = transform_layout_to_world(scenario, origin_xy, origin_ch, origin_sh, floor_z=floor_z)
        roller_body_ids = apply_arena_layout(m, d, layout_world, floor_z=floor_z)
        loose_body_ids = get_loose_rock_body_ids(m, len(layout_world.get('loose_rocks', ())))
        mine_ctrl = LandmineController(layout_world['landmines'], floor_z=floor_z)
        sarlacc_ctrl = SarlaccController(layout_world.get('sarlaccs', []), floor_z=floor_z)
        has_pits = bool(layout_world.get('pits'))
        world.refresh()
    elif static_layout is not None:
        raw0 = raw_input(world)
        origin_xy = world.data.xpos[pelvis_id, :2].astype(np.float64).copy()
        ch0_t, sh0_t = pelvis_heading_cs(torch.from_numpy(raw0).float())
        origin_ch, origin_sh = float(ch0_t), float(sh0_t)
        layout_world = transform_layout_to_world(static_layout, origin_xy, origin_ch, origin_sh, floor_z=floor_z)
        roller_body_ids = apply_arena_layout(m, d, layout_world, floor_z=floor_z)
        world.refresh()
    else:
        apply_arena_layout(m, d, {}, floor_z=floor_z)
        world.refresh()
    capture_state()
    if roller_body_ids:
        roller_poses_flat.extend(read_roller_poses(d, roller_body_ids))
    if loose_body_ids:
        loose_poses_flat.extend(read_loose_poses(d, loose_body_ids))
    first_fall_tick = None
    tick = 0
    finish_dwell = 0
    completed_finish = False
    support_tr = StanceSupportTracker(floor_z=floor_z)
    roll_state: dict = {'done': set(), 'active_ticks': 0}

    try:
      while should_continue(tick, first_fall_tick, horizon_ticks):
        t_s = tick * DT
        raw = raw_input(world)
        sup_z = support_tr.update(
            float(d.xpos[pelvis_id, 2]),
            [float(d.xpos[tr_id, 2]), float(d.xpos[cr_id, 2]), float(d.xpos[tl_id, 2]), float(d.xpos[cl_id, 2])],
            floor_z=floor_z,
        )
        raw_adj = raw.copy()
        raw_adj[0] -= (sup_z - floor_z)
        in_roll_zone_now = bool(roll_win is not None and roll_win[0] <= t_s <= roll_win[1])
        is_fallen_now = bool((float(d.xpos[pelvis_id, 2]) - sup_z) < 0.50 or float(d.xmat[pelvis_id, 7]) < 0.65)
        if scenario is not None:
            pel_xy = world.data.xpos[pelvis_id, :2].astype(np.float64)
            chv_t, shv_t = pelvis_heading_cs(torch.from_numpy(raw).float())
            c_hv, s_hv = float(chv_t), float(shv_t)
            live_rollers_xy = [(float(d.xpos[bid, 0]), float(d.xpos[bid, 1])) for bid in roller_body_ids]
            vis_128, cmd4_t, info_v, wp_idx = eval_vision_scenario_step(
                scenario,
                pelvis_xy=pel_xy,
                c_h=c_hv,
                s_h=s_hv,
                origin_xy=origin_xy,
                origin_ch=origin_ch,
                origin_sh=origin_sh,
                wp_idx=wp_idx,
                support_z_rel=(sup_z - floor_z),
                live_rollers_xy=live_rollers_xy,
                sim_tick=tick,
                is_fallen=is_fallen_now,
                roll_state=roll_state,
            )
            vis_last_info = info_v
            in_roll_zone_now = bool(info_v.get('in_roll_zone', False))
            cmd4_list = [round(float(x), 3) for x in cmd4_t[0].tolist()]
            cmd4_q = cmd4_t
            seg_lbl = f'vis_win_{int(t_s // 5.0) * 5:02d}s'
            terr_in = None
            t_dim = int(getattr(policy, 'terrain_dim', 0))
            if t_dim >= EXTRA_SENSORY_DIM and layout_world is not None:
                live_rollers_xyz = [
                    (
                        float(d.xpos[bid, 0]),
                        float(d.xpos[bid, 1]),
                        float(d.xpos[bid, 2]) + ROLLER_RADIUS,
                        math.atan2(
                            2.0 * (float(d.xquat[bid, 0]) * float(d.xquat[bid, 3]) + float(d.xquat[bid, 1]) * float(d.xquat[bid, 2])),
                            1.0 - 2.0 * (float(d.xquat[bid, 2]) ** 2 + float(d.xquat[bid, 3]) ** 2),
                        ),
                    )
                    for bid in roller_body_ids
                ]
                live_loose_xyz = [(float(d.xpos[bid, 0]), float(d.xpos[bid, 1]), float(d.xpos[bid, 2]) + 0.04) for bid in loose_body_ids]
                t24 = sample_lookdown_heightmap_cpu(
                    layout_world, pel_xy, c_hv, s_hv, sup_z,
                    head_pitch_rad=float(d.qpos[neck_fe_qadr]),
                    floor_z=floor_z,
                    live_rollers_xy=live_rollers_xyz,
                    live_loose_xy=live_loose_xyz,
                )
                if t_dim >= EXTRA_SENSORY_DIM_S13:
                    tac16 = sample_tactile_and_golgi_cpu(
                        m, d, c_hv, s_hv, [cr_id, tr_id, cl_id, tl_id], [hr_id, hl_id],
                        leg_r_act_idx=leg_r_act_idx, leg_l_act_idx=leg_l_act_idx,
                    )
                    cur_yaw = math.atan2(s_hv, c_hv)
                    dyaw = 0.0 if prev_yaw_val is None else math.atan2(math.sin(cur_yaw - prev_yaw_val), math.cos(cur_yaw - prev_yaw_val))
                    prev_yaw_val = cur_yaw
                    mem4 = cx_mem.step(t24, tac16, dyaw=dyaw)
                    terr_in = torch.from_numpy(np.concatenate((t24, info_v['gaze_cue'], tac16, mem4), axis=0))[None]
                else:
                    terr_in = torch.from_numpy(np.concatenate((t24, info_v['gaze_cue']), axis=0))[None]
            with torch.inference_mode():
                act, mem_state = policy.step(
                    torch.from_numpy(raw_adj)[None], mem_state,
                    vision_obs=vis_128, terrain_obs=terr_in, optogenetic_clamp=False, binary_ste=True,
                )
                u_bin = policy._last_u_act
                h_act = policy._last_h_act[0].cpu().numpy().tolist()
            vis_u_codes.append(''.join(str(int(round(v))) for v in u_bin[0].tolist()))
            if info_v['under_bar']:
                vis_under_bar_pz.append(float(world.data.xpos[pelvis_id, 2]))
                vis_bar_head_z.append(float(world.data.xpos[head_id, 2]))
            if in_roll_zone_now:
                vis_roll_min_up.append(float(world.data.xmat[pelvis_id, 7]))
                vis_roll_min_pz.append(float(world.data.xpos[pelvis_id, 2]))
            if scenario.get('pillars'):
                vis_pil_clears.append(float(info_v['min_pil_clear']))
        else:
            seg_lbl, cmd4_list = _seg_for_time(schedule, t_s)
            cmd4_t = torch.tensor([cmd4_list], dtype=torch.float32)
            u_bin, _, cmd4_q = policy.codec.encode_cmd4(cmd4_t)
            terr_in = None
            if int(getattr(policy, 'terrain_dim', 0)) >= EXTRA_SENSORY_DIM:
                chd_t, shd_t = pelvis_heading_cs(torch.from_numpy(raw).float())
                c_hd, s_hd = float(chd_t), float(shd_t)
                sw_alert, g_dx, g_dy = 0.0, 4.0, 0.0
                for p_it in case.get('pulses', ()):
                    st_tk = int(p_it.get('start_tick', -999))
                    if (st_tk - 18) <= tick <= (st_tk + int(p_it.get('duration_ticks', 8))):
                        frc_p = p_it.get('force', [0.0, 0.0, 0.0])
                        a_ex = c_hd * (-float(frc_p[0])) + s_hd * (-float(frc_p[1]))
                        a_ey = -s_hd * (-float(frc_p[0])) + c_hd * (-float(frc_p[1]))
                        f_n = max(1.0, math.hypot(a_ex, a_ey))
                        if a_ex > -0.35 * f_n:
                            sw_alert, g_dx, g_dy = 1.0, max(0.6, a_ex / f_n), a_ey / f_n
                            break
                g4_dac = compute_hazard_gaze_cue(
                    target_dx=g_dx, target_dy=g_dy, target_z_rel=0.0,
                    hazard_alert=0.0, swatter_alert=sw_alert,
                    is_roll_or_down=bool(is_fallen_now or float(cmd4_list[3]) < -0.20),
                )
                t_dim_d = int(getattr(policy, 'terrain_dim', 0))
                if t_dim_d >= EXTRA_SENSORY_DIM_S13:
                    tac16_d = sample_tactile_and_golgi_cpu(
                        m, d, c_hd, s_hd, [cr_id, tr_id, cl_id, tl_id], [hr_id, hl_id],
                        leg_r_act_idx=leg_r_act_idx, leg_l_act_idx=leg_l_act_idx,
                    )
                    terr_in = torch.from_numpy(np.concatenate((np.zeros(24, dtype=np.float32), g4_dac, tac16_d, np.zeros(4, dtype=np.float32)), axis=0))[None]
                else:
                    terr_in = torch.from_numpy(np.concatenate((np.zeros(24, dtype=np.float32), g4_dac), axis=0))[None]
            with torch.inference_mode():
                act, mem_state = policy.step(
                    torch.from_numpy(raw_adj)[None], mem_state, u_binary=u_bin,
                    terrain_obs=terr_in, optogenetic_clamp=True,
                )
                h_act = policy._last_h_act[0].cpu().numpy().tolist()
        action = act[0].cpu().numpy().copy()

        expected_body, expected_force = world.force()
        blast_f = None
        extra_bf = []
        f_bids_v = [cr_id, tr_id, cl_id, tl_id]
        foot_xyz = np.asarray([d.xpos[b] for b in f_bids_v], dtype=np.float64)
        if mine_ctrl is not None:
            wall_xyz = np.asarray([d.xpos[b] for b in wall_bids_v], dtype=np.float64)
            blast_f, blast_fbid, blast_ff = mine_ctrl.step_multibody(
                sim_time=t_s,
                foot_positions=foot_xyz,
                pelvis_xy=d.xpos[pelvis_id, :2],
                foot_body_ids=f_bids_v,
                extra_body_positions=wall_xyz,
                extra_body_ids=wall_bids_v,
            )
            if blast_fbid is not None and blast_ff is not None:
                extra_bf.append((blast_fbid, blast_ff))
            if blast_f is not None and float(np.linalg.norm(expected_force)) <= 0.05:
                expected_force = blast_ff if blast_ff is not None else blast_f
                expected_body = blast_fbid if blast_fbid is not None else pelvis_id
        if sarlacc_ctrl is not None:
            sar_pf, sar_bid, sar_bf = sarlacc_ctrl.step(
                sim_time=t_s,
                pelvis_xyz=d.xpos[pelvis_id].copy(),
                foot_positions=foot_xyz,
                foot_body_ids=f_bids_v,
            )
            if sarlacc_ctrl.swallowing:
                set_floor_collision_enabled(m, False)
            if sar_pf is not None:
                blast_f = sar_pf if blast_f is None else (blast_f + sar_pf)
            if sar_bid is not None and sar_bf is not None:
                extra_bf.append((sar_bid, sar_bf))
            if sar_pf is not None and float(np.linalg.norm(expected_force)) <= 0.05:
                expected_force = sar_bf if sar_bf is not None else sar_pf
                expected_body = sar_bid if sar_bid is not None else pelvis_id
        anchor_pos = world.view.xipos[expected_body].astype(np.float32).copy()
        f_pair = np.zeros((2, 3), dtype=np.float32)
        p_pair = np.zeros((2, 3), dtype=np.float32)
        f_pair[1] = expected_force.astype(np.float32)
        p_pair[1] = anchor_pos
        forces.append(f_pair)
        points.append(p_pair)

        world.step(action, extra_pelvis_force=blast_f, extra_body_forces=(extra_bf or None))
        tick += 1
        aligned = capture_state()
        if roller_body_ids:
            roller_poses_flat.extend(read_roller_poses(d, roller_body_ids))
        if loose_body_ids:
            loose_poses_flat.extend(read_loose_poses(d, loose_body_ids))
        if sarlacc_ctrl is not None and sarlacc_ctrl.swallowing:
            pit_or_sarlacc_death = True
            if first_fall_tick is None:
                world.first_failure = float(times[-1])
                first_fall_tick = tick
            if sarlacc_ctrl.swallow_done:
                break
            continue
        if has_pits and float(d.xpos[pelvis_id, 2]) < floor_z - 0.55:
            pit_or_sarlacc_death = True
            if first_fall_tick is None:
                world.first_failure = float(times[-1])
                first_fall_tick = tick
            break
        gz_cur = local_ground_z(layout_world, float(d.xpos[pelvis_id, 0]), float(d.xpos[pelvis_id, 1]), floor_z=floor_z) if layout_world is not None else floor_z
        if first_fall_tick is None:
            if roll_grace_s > 0.0:
                if world.first_failure is not None:
                    world.first_failure = None
                f_rt = roll_tracker.update(
                    sim_time=round(float(times[-1]), 4),
                    pelvis_z=float(world.data.xpos[pelvis_id, 2]) - gz_cur,
                    upright=float(world.data.xmat[pelvis_id, 7]),
                    monitor_failure=False,
                    in_roll_zone=in_roll_zone_now,
                )
                if f_rt is not None:
                    world.first_failure = f_rt
                    first_fall_tick = tick
            elif recoverable_falls:
                mon_fail = bool(world.first_failure is not None)
                world.first_failure = None
                world.monitor.first = None
                st_ft = fall_tracker.update(
                    sim_time=round(float(times[-1]), 4),
                    pelvis_z=float(world.data.xpos[pelvis_id, 2]),
                    upright=float(world.data.xmat[pelvis_id, 7]),
                    monitor_failure=mon_fail,
                    local_ground_z=gz_cur,
                )
                if st_ft['timed_out']:
                    unrec_t = fall_tracker.summary()['first_unrecovered_time']
                    world.first_failure = unrec_t if unrec_t is not None else float(times[-1])
                    first_fall_tick = tick
            elif world.first_failure is not None:
                first_fall_tick = tick

        if scenario is not None and first_fall_tick is None:
            pz_chk = float(world.data.xpos[pelvis_id, 2]) - gz_cur
            up_chk = float(world.data.xmat[pelvis_id, 7])
            if vis_last_info.get('at_finish', False) and pz_chk >= 0.72 and up_chk >= 0.80:
                finish_dwell += 1
            else:
                finish_dwell = 0

        # Accumulate segment velocity/height stats (skip first 0.4 s transition per segment)
        t_next = tick * DT
        if seg_lbl not in seg_stats:
            bits_list = [int(round(v)) for v in u_bin[0].tolist()]
            seg_stats[seg_lbl] = dict(
                label=seg_lbl,
                cmd4=cmd4_list,
                cmd4_q=[round(x, 3) for x in cmd4_q[0].tolist()],
                bits=''.join(str(b) for b in bits_list),
                bits_by_axis=' '.join(''.join(str(b) for b in bits_list[k * 6:(k + 1) * 6]) for k in range(4)),
                hub_vals=[round(x, 3) for x in h_act],
                t_start=t_s,
                vf=[], vl=[], wy=[], pz=[], hdf=[], thor_f=[], r20=[], rst=[], lst=[],
                heel_r=[], heel_l=[], hand_lat=[], hrout=[], hlout=[], sh_abdr=[], sh_abdl=[], elb=[],
                flight=[], sh_tw=[], shpr=[], shpl=[], td_fwd=[], tr_f=[], tl_f=[],
                rfz=[], lfz=[], rst_f=[], lst_f=[], com_lat=[],
            )
        st = seg_stats[seg_lbl]
        if t_next - st['t_start'] >= 0.4:
            ch_t, sh_t = pelvis_heading_cs(torch.from_numpy(raw).float())
            ch, sh = float(ch_t), float(sh_t)
            v_w = aligned['com_velocity_world']
            st['vf'].append(ch * float(v_w[0]) + sh * float(v_w[1]))
            st['vl'].append(-sh * float(v_w[0]) + ch * float(v_w[1]))
            st['wy'].append(float(raw[91]))
            st['pz'].append(float(world.data.xpos[pelvis_id, 2]))
            st['hdf'].append(ch * float(raw[2274]) + sh * float(raw[2275]))
            thor_rel = world.data.xpos[thor_id] - world.data.xpos[pelvis_id]
            st['thor_f'].append(ch * float(thor_rel[0]) + sh * float(thor_rel[1]))
            st['r20'].append(float(raw[5]))
            rz_t = float(world.data.xpos[tr_id, 2] - floor_z)
            rz_c = float(world.data.xpos[cr_id, 2] - floor_z)
            lz_t = float(world.data.xpos[tl_id, 2] - floor_z)
            lz_c = float(world.data.xpos[cl_id, 2] - floor_z)
            st['rst'].append(float(min(rz_t, rz_c) < 0.038))
            st['lst'].append(float(min(lz_t, lz_c) < 0.038))
            st['heel_r'].append(float(rz_c < 0.048))
            st['heel_l'].append(float(lz_c < 0.048))
            st['flight'].append(float(min(rz_t, rz_c) > 0.042 and min(lz_t, lz_c) > 0.042))
            tr_r = world.data.xpos[tr_id] - world.data.xpos[pelvis_id]
            tl_r = world.data.xpos[tl_id] - world.data.xpos[pelvis_id]
            st['tr_f'].append(ch * float(tr_r[0]) + sh * float(tr_r[1]))
            st['tl_f'].append(ch * float(tl_r[0]) + sh * float(tl_r[1]))
            hr_r = world.data.xpos[hr_id] - world.data.xpos[pelvis_id]
            hl_r = world.data.xpos[hl_id] - world.data.xpos[pelvis_id]
            hr_lat_v = -sh * float(hr_r[0]) + ch * float(hr_r[1])
            hl_lat_v = -sh * float(hl_r[0]) + ch * float(hl_r[1])
            st['hand_lat'].append(0.5 * (abs(hr_lat_v) + abs(hl_lat_v)))
            st['hrout'].append(-hr_lat_v)
            st['hlout'].append(hl_lat_v)
            st['elb'].append(0.5 * (float(world.data.qpos[elb_r_q]) + float(world.data.qpos[elb_l_q])))
            hum_d = world.data.xpos[hum_r_id] - world.data.xpos[hum_l_id]
            st['sh_tw'].append(ch * float(hum_d[0]) + sh * float(hum_d[1]))
            svr = world.data.xpos[uln_r_id] - world.data.xpos[hum_r_id]
            svl = world.data.xpos[uln_l_id] - world.data.xpos[hum_l_id]
            st['shpr'].append(math.degrees(math.atan2(ch * float(svr[0]) + sh * float(svr[1]), max(1e-4, -float(svr[2])))))
            st['shpl'].append(math.degrees(math.atan2(ch * float(svl[0]) + sh * float(svl[1]), max(1e-4, -float(svl[2])))))
            st['sh_abdr'].append(math.degrees(math.atan2(-(-sh * float(svr[0]) + ch * float(svr[1])), max(1e-4, -float(svr[2])))))
            st['sh_abdl'].append(math.degrees(math.atan2(-sh * float(svl[0]) + ch * float(svl[1]), max(1e-4, -float(svl[2])))))
            st['td_fwd'].append(
                ch * float(world.data.xpos[tr_id, 0] - world.data.xpos[tl_id, 0])
                + sh * float(world.data.xpos[tr_id, 1] - world.data.xpos[tl_id, 1])
            )
            r_fz_v = float(aligned['feet']['r']['normal_force_newtons'])
            l_fz_v = float(aligned['feet']['l']['normal_force_newtons'])
            st['rfz'].append(r_fz_v)
            st['lfz'].append(l_fz_v)
            st['rst_f'].append(r_fz_v > 40.0)
            st['lst_f'].append(l_fz_v > 40.0)
            f_mid = 0.25 * (
                world.view.xpos[tr_id] + world.view.xpos[cr_id] + world.view.xpos[tl_id] + world.view.xpos[cl_id]
            )
            d_com = world.view.subtree_com[pelvis_id] - f_mid
            st['com_lat'].append(-sh * float(d_com[0]) + ch * float(d_com[1]))
        if scenario is not None and finish_dwell >= 100 and first_fall_tick is None:
            completed_finish = True
            break
    finally:
        apply_arena_layout(m, d, {}, floor_z=floor_z)

    forces.append(np.zeros((2, 3), dtype=np.float32))
    points.append(np.zeros((2, 3), dtype=np.float32))

    probes = []
    for fi in (0, len(times) // 2, len(times) - 1):
        b_frame = bodies[fi]
        sample = []
        for geom_index, descriptor in enumerate(geometry_data['geoms']):
            if descriptor['type'] == 'mesh' and geom_index % 9 == 0:
                gid = descriptor['geom_id']
                bid = int(m.geom_bodyid[gid])
                mid = int(m.geom_dataid[gid])
                vertex = m.mesh_vert[m.mesh_vertadr[mid]].astype(float)
                b_pos = b_frame[bid, :3].astype(float)
                b_quat = b_frame[bid, 3:7].astype(float)
                b_mat = np.empty(9); mujoco.mju_quat2Mat(b_mat, b_quat / np.linalg.norm(b_quat))
                g_mat = np.empty(9); mujoco.mju_quat2Mat(g_mat, np.asarray(descriptor['quaternion_wxyz'], dtype=float))
                world_pos = b_pos + b_mat.reshape(3, 3) @ np.asarray(descriptor['position'], dtype=float)
                sample.append(dict(
                    geom=geom_index,
                    local=vertex.tolist(),
                    world=(world_pos + (b_mat.reshape(3, 3) @ g_mat.reshape(3, 3)) @ vertex).tolist(),
                ))
        probes.append(dict(frame=fi, vertices=sample))

    if roll_grace_s > 0.0:
        if world.first_failure is None:
            fin_f = roll_tracker.finalize()
            if fin_f is not None:
                world.first_failure = fin_f
        roll_fell = 1 if world.first_failure is not None else 0
        fall_summary = dict(
            fall_count=roll_fell, recovered_falls=0, unrecovered_falls=roll_fell,
            timed_out=bool(roll_fell),
            first_fall_time=float(world.first_failure) if roll_fell else None,
            first_unrecovered_time=float(world.first_failure) if roll_fell else None,
            score_penalty=8.0 * float(roll_fell),
            events=([dict(fall_time=float(world.first_failure), recovered=False)] if roll_fell else []),
        )
    elif recoverable_falls:
        fall_summary = fall_tracker.finalize(float(times[-1]))
        if fall_summary['timed_out'] and world.first_failure is None:
            world.first_failure = fall_summary['first_unrecovered_time']
    else:
        fall_summary = dict(
            fall_count=0, recovered_falls=0, unrecovered_falls=0, timed_out=False,
            first_fall_time=None, first_unrecovered_time=None, score_penalty=0.0, events=[],
        )

    eff_horizon = float(times[-1]) if completed_finish else (horizon_ticks * DT)
    outcome = failure_outcome(world.first_failure, None, float(times[-1]), eff_horizon)
    end_pz = float(bodies[-1][pelvis_id, 2])
    end_up = float(telemetry[-1]['balance']['upright_cosine'])
    falling_at_horizon = bool(world.first_failure is None and (end_pz < 0.65 or end_up < 0.80))
    disp = (bodies[-1][pelvis_id, :3] - bodies[0][pelvis_id, :3]).astype(float).tolist()
    pushes_cfg = [
        dict(
            start_seconds=round(p['start_tick'] * DT, 4),
            duration_seconds=round(p['duration_ticks'] * DT, 4),
            location=p['body'],
            force_newtons=p['force'],
            force_world_newtons=p['force'],
            impulse_Ns=round(math.hypot(p['force'][0], p['force'][1]) * p['duration_ticks'] * DT, 2),
        )
        for p in case['pulses']
    ]
    seg_rows = []
    for st in seg_stats.values():
        r_st_m = float(np.mean(st['rst'])) if st['rst'] else None
        l_st_m = float(np.mean(st['lst'])) if st['lst'] else None
        sh_tw_span = round(float(np.quantile(st['sh_tw'], 0.95) - np.quantile(st['sh_tw'], 0.05)), 3) if len(st['sh_tw']) >= 5 else None
        sh_pitch_min = None
        if len(st['shpr']) >= 5 and len(st['shpl']) >= 5:
            spr_s = float(np.quantile(st['shpr'], 0.95) - np.quantile(st['shpr'], 0.05))
            spl_s = float(np.quantile(st['shpl'], 0.95) - np.quantile(st['shpl'], 0.05))
            sh_pitch_min = round(min(spr_s, spl_s), 1)
        stride_t_seg = None
        if len(st['td_fwd']) >= 10:
            c_state, crossings = 0, []
            for k_t, v_td in enumerate(st['td_fwd']):
                if c_state == 0:
                    if v_td > 0.05:
                        c_state = 1
                    elif v_td < -0.05:
                        c_state = -1
                elif c_state == 1 and v_td < -0.05:
                    c_state = -1
                    crossings.append(k_t)
                elif c_state == -1 and v_td > 0.05:
                    c_state = 1
                    crossings.append(k_t)
            if len(crossings) >= 3:
                dts = [0.02 * (crossings[k_c + 2] - crossings[k_c]) for k_c in range(len(crossings) - 2)]
                dts = [d_s for d_s in dts if 0.30 <= d_s <= 2.50]
                if dts:
                    stride_t_seg = round(float(np.median(dts)), 2)
            elif len(crossings) == 2:
                d_s = 0.04 * (crossings[1] - crossings[0])
                if 0.30 <= d_s <= 2.50:
                    stride_t_seg = round(float(d_s), 2)
        st_asym_f = ss_asym = fz_ratio = com_frac_l = com_lat_mm = dt_rl_m = dt_lr_m = pz_lr_mm = None
        if st['rst_f']:
            rf_arr = np.asarray(st['rst_f'], dtype=bool)
            lf_arr = np.asarray(st['lst_f'], dtype=bool)
            pz_arr = np.asarray(st['pz'], dtype=np.float64)
            com_arr = np.asarray(st['com_lat'], dtype=np.float64)
            r_only_arr = rf_arr & (~lf_arr)
            l_only_arr = lf_arr & (~rf_arr)
            st_asym_f = round(abs(float(rf_arr.mean()) - float(lf_arr.mean())), 3)
            ss_asym = round(abs(float(r_only_arr.mean()) - float(l_only_arr.mean())), 3)
            rfz_m = float(np.mean(st['rfz']))
            lfz_m = float(np.mean(st['lfz']))
            fz_ratio = round(rfz_m / max(1.0, lfz_m), 3)
            com_frac_l = round(float((com_arr > 0.0).mean()), 3)
            com_lat_mm = round(float(com_arr.mean()) * 1000.0, 1)
            if r_only_arr.any() and l_only_arr.any():
                pz_lr_mm = round((float(pz_arr[r_only_arr].mean()) - float(pz_arr[l_only_arr].mean())) * 1000.0, 1)
            r_tds = np.where((~rf_arr[:-1]) & rf_arr[1:])[0] + 1
            l_tds = np.where((~lf_arr[:-1]) & lf_arr[1:])[0] + 1
            evs = sorted([(int(ti), 'R') for ti in r_tds] + [(int(ti), 'L') for ti in l_tds])
            dt_rl_l = [(t2 - t1) * DT for (t1, s1), (t2, s2) in zip(evs, evs[1:]) if s1 == 'R' and s2 == 'L']
            dt_lr_l = [(t2 - t1) * DT for (t1, s1), (t2, s2) in zip(evs, evs[1:]) if s1 == 'L' and s2 == 'R']
            dt_rl_m = round(float(np.mean(dt_rl_l)), 3) if dt_rl_l else None
            dt_lr_m = round(float(np.mean(dt_lr_l)), 3) if dt_lr_l else None
        seg_rows.append(dict(
            label=st['label'],
            cmd4_q=st['cmd4_q'],
            bits_by_axis=st['bits_by_axis'],
            hub_vals=st['hub_vals'],
            meas_vf=round(float(np.mean(st['vf'])), 3) if st['vf'] else None,
            meas_vl=round(float(np.mean(st['vl'])), 3) if st['vl'] else None,
            meas_wy=round(float(np.mean(st['wy'])), 3) if st['wy'] else None,
            meas_pz=round(float(np.mean(st['pz'])), 3) if st['pz'] else None,
            meas_hdf=round(float(np.mean(st['hdf'])), 3) if st['hdf'] else None,
            meas_thor_f=round(float(np.mean(st['thor_f'])), 3) if st['thor_f'] else None,
            meas_r20=round(float(np.mean(st['r20'])), 3) if st['r20'] else None,
            st_asym=round(abs(r_st_m - l_st_m), 3) if (r_st_m is not None and l_st_m is not None) else None,
            st_asym_f=st_asym_f,
            ss_asym=ss_asym,
            fz_ratio=fz_ratio,
            com_frac_l=com_frac_l,
            com_lat_mm=com_lat_mm,
            dt_rl=dt_rl_m,
            dt_lr=dt_lr_m,
            pz_lr_mm=pz_lr_mm,
            heel_r=round(float(np.mean(st['heel_r'])), 2) if st['heel_r'] else None,
            heel_l=round(float(np.mean(st['heel_l'])), 2) if st['heel_l'] else None,
            hand_lat=round(float(np.mean(st['hand_lat'])), 3) if st['hand_lat'] else None,
            hand_lat_p95=round(float(0.5 * (np.quantile(st['hrout'], 0.95) + np.quantile(st['hlout'], 0.95))), 3) if len(st['hrout']) >= 5 else None,
            arm_abd_span=round(float(max(np.quantile(st['sh_abdr'], 0.95) - np.quantile(st['sh_abdr'], 0.05), np.quantile(st['sh_abdl'], 0.95) - np.quantile(st['sh_abdl'], 0.05))), 1) if len(st['sh_abdr']) >= 5 else None,
            elb_mean=round(float(np.mean(st['elb'])), 3) if st['elb'] else None,
            foot_fwd_max=round(float(min(np.max(st['tr_f']), np.max(st['tl_f']))), 3) if st['tr_f'] else None,
            flight=round(float(np.mean(st['flight'])), 3) if st['flight'] else None,
            sh_twist=sh_tw_span,
            sh_pitch_min=sh_pitch_min,
            stride_T=stride_t_seg,
        ))

    obstacles_world = None
    if layout_world is not None:
        obstacles_world = dict(layout_world)
        obstacles_world['waypoints'] = [
            dict(wp, index=idx) for idx, wp in enumerate(layout_world.get('waypoints', ()))
        ]
        src_bars = list((scenario or static_layout or {}).get('low_bars', ()))
        obstacles_world['low_bars'] = [
            dict(bar_w, is_roll_gate=bool(src_bars[bi].get('is_roll_gate', False)) if bi < len(src_bars) else False)
            for bi, bar_w in enumerate(layout_world.get('low_bars', ()))
        ]

    mines_trig = [float(lm['triggered_time']) for lm in (layout_world or {}).get('landmines', []) if lm.get('triggered_time') is not None]
    pace_tier = str(scenario.get('pace_tier', 'casual')) if scenario is not None else None
    t_target_s = scenario_time_target_s(scenario) if scenario is not None else None
    c_score = (
        compute_course_score(
            pace_tier=pace_tier,
            time_target_s=t_target_s,
            survived_s=float(times[-1]),
            completed_finish=bool(completed_finish),
            fall_penalty=float(fall_summary['score_penalty']),
            mines_triggered=len(mines_trig),
            pit_or_sarlacc_death=bool(pit_or_sarlacc_death),
            unrecovered_falls=int(fall_summary['unrecovered_falls']),
        )
        if scenario is not None
        else None
    )
    eff_unrec = int(fall_summary['unrecovered_falls']) if (pit_or_sarlacc_death and int(fall_summary['unrecovered_falls']) > 0) else (int(fall_summary['unrecovered_falls']) + (1 if pit_or_sarlacc_death else 0))
    eff_falls = int(fall_summary['fall_count']) if (pit_or_sarlacc_death and int(fall_summary['unrecovered_falls']) > 0) else (int(fall_summary['fall_count']) + (1 if pit_or_sarlacc_death else 0))

    metrics = dict(
        case_id=case['id'],
        short_id=str(spec.get('short_id', '')),
        condition='autonomous_vision' if scenario is not None else 'dac_binary',
        checkpoint=spec['ckpt'],
        controller_type=spec['controller_type'],
        training_algorithm=spec['algo'],
        student_training_steps=int(spec['steps']),
        seed=int(case['source_seed']),
        source_index=int(case['source_index']),
        reference_cycles=15,
        control_dt=DT,
        simulation_seconds=float(times[-1]),
        pace_tier=pace_tier,
        time_target_s=t_target_s,
        course_score=c_score,
        landmines_triggered=mines_trig,
        pit_or_sarlacc_death=bool(pit_or_sarlacc_death),
        sarlacc_grabs=int(sarlacc_ctrl.grab_count) if sarlacc_ctrl is not None else 0,
        sarlacc_escapes=int(sarlacc_ctrl.escape_count) if sarlacc_ctrl is not None else 0,
        pelvis_displacement=disp,
        end_pz=round(end_pz, 3),
        end_up=round(end_up, 3),
        falling_at_horizon=falling_at_horizon,
        completed_finish=bool(completed_finish),
        termination_reason=('completed' if completed_finish else ('horizon' if not outcome['event'] else 'fall')),
        diagnostic_continuation=True,
        first_tracking_failure_seconds=None,
        physical_fall=None if world.first_failure is None else dict(time=float(world.first_failure)),
        fall_events=fall_summary['events'],
        fall_count=eff_falls,
        recovered_falls=int(fall_summary['recovered_falls']),
        unrecovered_falls=eff_unrec,
        falls_count=eff_falls,
        falls_recovered=int(fall_summary['recovered_falls']),
        fall_penalty=float(fall_summary['score_penalty']),
        recoverable_falls=bool(recoverable_falls),
        invalid_transition=None,
        physics_backend='mujoco-native',
        aligned_measurement_version='aligned-centroidal-v1',
        teacher_calls=0,
        disturbances=dict(
            pushes_cancelled_at_seconds=None if world.first_failure is None else float(world.first_failure),
            config=dict(wind=False, pushes=pushes_cfg),
        ),
        segments=seg_rows,
        obstacles=obstacles_world,
        vision_summary=dict(
            waypoints_reached=int(wp_idx + (1 if vis_last_info.get('goal_dist', 99.0) < 0.85 else 0)),
            total_waypoints=len(scenario['waypoints']),
            final_goal_dist=round(float(vis_last_info.get('goal_dist', 99.0)), 2),
            under_bar_min_pz=round(float(np.min(vis_under_bar_pz)), 3) if vis_under_bar_pz else None,
            under_bar_max_head_z=round(float(np.max(vis_bar_head_z)), 3) if vis_bar_head_z else None,
            roll_min_upright=round(float(np.min(vis_roll_min_up)), 3) if vis_roll_min_up else None,
            roll_min_pz=round(float(np.min(vis_roll_min_pz)), 3) if vis_roll_min_pz else None,
            bar_clear_pass=bool(
                roll_grace_s > 0.0 and world.first_failure is None
                and float(vis_last_info.get('loc_x', 0.0)) > float(max((b['x'] for b in scenario.get('low_bars', [])), default=0.0)) + 0.55
            ) if roll_grace_s > 0.0 else None,
            min_pillar_clearance=round(float(np.min(vis_pil_clears)), 3) if vis_pil_clears else None,
            unique_binary_trigger_codes=len(set(vis_u_codes)),
        ) if scenario is not None else None,
    )
    ep_dir = output_dir / 'episodes' / spec['slug']
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')

    packed = PackedArrays()
    packed.add('bodies', np.asarray(bodies, dtype=np.float32))
    packed.add('muscles', np.concatenate(muscles) if muscles else np.zeros((0, 7), dtype=np.float32))
    packed.add('muscle_offsets', np.asarray(offsets, dtype=np.uint32), '<u4')
    packed.add('forces', np.asarray(forces, dtype=np.float32))
    packed.add('points', np.asarray(points, dtype=np.float32))

    rel_path = str(ep_dir.resolve().relative_to(ROOT.resolve()))
    run_entry = dict(
        path=rel_path,
        slug=spec['slug'],
        group=spec['group'],
        label=spec['base_label'],
        reason=spec['reason'],
        metrics=metrics,
        times=times,
        telemetry=telemetry,
        packed=packed.finish(),
        body_count=int(n_human),
        pelvis=pelvis_id,
        max_muscles=int(max(np.diff(offsets))) if len(offsets) > 1 else 0,
        threshold_frame=None,
        probes=probes,
        roller_poses=roller_poses_flat,
        loose_poses=loose_poses_flat,
    )
    return run_entry, geometry_data, seg_rows


def build_dac_review_html(
    review_path: Path,
    viewer_path: Path,
    runs: list[dict],
    dac_cfg: dict,
    eval_json: Path,
    vision_eval_json: Path | None = None,
) -> None:
    review_path.parent.mkdir(parents=True, exist_ok=True)
    viewer_rel = html.escape(os.path.relpath(viewer_path / 'index.html', review_path.parent), quote=True)
    ev = json.loads(eval_json.read_text()) if eval_json.exists() else {}
    norm_ev = ev.get('normal_binary_dac', {})
    sil_ev = ev.get('silence_hubs_ablation', {})
    vis_ev = json.loads(vision_eval_json.read_text()) if (vision_eval_json is not None and vision_eval_json.exists()) else {}

    hub_rows = []
    for ax in dac_cfg['axis_names']:
        ax_d = dac_cfg['axes'][ax]
        tr_str = ', '.join(f"{t['root_id']} ({t['raw_synapse_count']:+d})" for t in ax_d['triggers'])
        hub_rows.append(
            f"<tr><td><code>{html.escape(ax)}</code></td>"
            f"<td><code>{ax_d['hub_root_id']}</code> (gain={ax_d['hub_gain']}, M_reach={ax_d['m_reach_2hop_weighted']})</td>"
            f"<td><code>{html.escape(tr_str)}</code></td></tr>"
        )

    seg_html_rows = []
    for r in runs:
        pf = r['metrics']['physical_fall']
        n_f = int(r['metrics'].get('falls_count', 0))
        n_rec = int(r['metrics'].get('falls_recovered', 0))
        pen_f = float(r['metrics'].get('fall_penalty', 0.0))
        if pf is not None:
            out_s = f"Timed out unrecovered at {pf['time']:.2f} s ({n_rec}/{n_f} recovered, pen=-{pen_f:.1f})"
        elif n_f > 0:
            out_s = f"<strong>Recovered {n_rec}/{n_f} falls ({r['duration_s']:.2f} s, pen=-{pen_f:.1f})</strong>"
        elif r['metrics'].get('falling_at_horizon'):
            out_s = f"<strong>FALLING AT HORIZON ({r['duration_s']:.2f} s, pz={r['metrics'].get('end_pz')}m)</strong>"
        else:
            out_s = f"<strong>Survived {r['duration_s']:.2f} s (0 falls)</strong>"
        for sr in r['metrics']['segments']:
            seg_html_rows.append(
                f"<tr><td>{html.escape(r['slug'])}</td><td>{out_s}</td>"
                f"<td>{html.escape(sr['label'])}</td>"
                f"<td><code>{html.escape(sr['bits_by_axis'])}</code></td>"
                f"<td><code>{sr['hub_vals']}</code></td>"
                f"<td>vf={sr['meas_vf']}, vl={sr['meas_vl']}, wy={sr['meas_wy']}, pz={sr['meas_pz']}, hdf={sr.get('meas_hdf')}, "
                f"COM L%={round(100 * sr['com_frac_l'], 1) if sr.get('com_frac_l') is not None else None}%, "
                f"StAsym={sr.get('st_asym_f')}/{sr.get('st_asym')}, SS_Asym={sr.get('ss_asym')}, "
                f"Fz R/L={sr.get('fz_ratio')}, dt R/L={sr.get('dt_rl')}/{sr.get('dt_lr')}, "
                f"pz_RL={sr.get('pz_lr_mm')}mm, heel={sr.get('heel_r')}/{sr.get('heel_l')}, fwdMax={sr.get('foot_fwd_max')}, "
                f"hlat={sr.get('hand_lat')}(p95={sr.get('hand_lat_p95')}), abdSp={sr.get('arm_abd_span')}deg, elb={sr.get('elb_mean')}, fl={sr.get('flight')}, shP={sr.get('sh_pitch_min')}deg, stT={sr.get('stride_T')}</td></tr>"
            )

    ab_row = ''
    if norm_ev:
        ab_row = (
            f"<tr><td><strong>Normal Binary DAC (U->H->M active)</strong></td>"
            f"<td>{norm_ev.get('det_surv', 0):.3f}</td><td>{norm_ev.get('err_fwd', 0):.3f} m/s</td>"
            f"<td>{norm_ev.get('err_lat', 0):.3f} m/s</td><td>{norm_ev.get('err_yaw', 0):.3f} rad/s</td><td>{norm_ev.get('err_h', 0):.3f} m</td></tr>"
        )
    if sil_ev:
        ab_row += (
            f"<tr><td><strong>Causal Ablation (<code>silence_hubs=True</code>)</strong></td>"
            f"<td>{sil_ev.get('det_surv', 0):.3f}</td><td>{sil_ev.get('err_fwd', 0):.3f} m/s</td>"
            f"<td>{sil_ev.get('err_lat', 0):.3f} m/s</td><td>{sil_ev.get('err_yaw', 0):.3f} rad/s</td><td>{sil_ev.get('err_h', 0):.3f} m</td></tr>"
        )

    vis_section = ''
    if vis_ev:
        v_norm = vis_ev.get('normal_autonomous_vision', {})
        v_sil = vis_ev.get('silence_hubs_ablation', {})
        v_rows = []
        for slug, nr in v_norm.items():
            sr = v_sil.get(slug, {})
            v_rows.append(
                f"<tr><td>{html.escape(slug)}</td>"
                f"<td>surv={nr.get('survived_s')}s, wp={nr.get('waypoints_reached')}/{nr.get('total_waypoints')}, dx={nr.get('disp_loc_x')}m, bar_pz={nr.get('under_bar_min_pz')}, pil_clr={nr.get('min_pillar_clearance')}, codes={nr.get('unique_binary_trigger_codes')}</td>"
                f"<td>surv={sr.get('survived_s')}s, wp={sr.get('waypoints_reached')}/{sr.get('total_waypoints')}, dx={sr.get('disp_loc_x')}m, bar_pz={sr.get('under_bar_min_pz')}, pil_clr={sr.get('min_pillar_clearance')}</td></tr>"
            )
        vis_section = (
            f"<h2>Phase 2 Autonomous Vision -> FlyWire Triggers (<code>S -> L_pre -> U -> H -> L_post -> M</code>, val_hub_mae={vis_ev.get('phase2a_val_hub_mae')})</h2>"
            f"<table><thead><tr><th>Scenario</th><th>Normal Autonomous Vision (STE Binary)</th><th>Causal Ablation (<code>silence_hubs=True</code>)</th></tr></thead><tbody>{''.join(v_rows)}</tbody></table>"
        )

    review_path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Stage 15 FlyWire Binary-DAC — Roll-to-Stand, Vision Mine Placement, Combos, 60s Labyrinth &amp; Cinematic Sarlacc</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1360px;margin:2.5rem auto;padding:0 1.2rem;background:#0d141b;color:#e1ecf2}}a{{color:#7be1ca}}h1,h2{{letter-spacing:-.02em}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem;font-size:.90rem}}th,td{{text-align:left;padding:.55rem .7rem;border-bottom:1px solid #2a3c49;vertical-align:top}}.cta{{display:inline-block;padding:.65rem 1.1rem;background:#234e49;border:1px solid #5cc9b4;border-radius:8px;color:#ddfff7;text-decoration:none;font-weight:600;margin:.25rem 0}}</style>
<h1>Human Fly · Stage 15 FlyWire Binary-DAC — Roll-to-Stand, Vision Mine Avoidance, Hazard Combos &amp; 60s Labyrinth</h1>
<p><a class="cta" href="{viewer_rel}">▶ Open {len(runs)}-Run Interactive 3D Binary-Neuron Replay Viewer</a></p>
<p>Unmodified FlyWire v783 4-axis binary-to-continuous hub architecture: binary stimulation on 24 interior trigger neurons <code>U</code> flows through frozen FlyWire synapses (<code>0</code> inter-axis cross-talk) into axis integrators <code>H = [h_fwd, h_lat, h_turn, h_height]</code> and 2 hops downstream to motor readout <code>M</code>, while <code>S = 512</code> sensory/vision nodes drive all 24 triggers autonomously in 2 hops.</p>
<h2>Mined FlyWire v783 Interior Trigger -> Axis Hub Circuit (<code>unmodified signed_counts.npz</code>)</h2>
<table><thead><tr><th>Axis</th><th>Hub Root ID</th><th>6 Binary Trigger Root IDs (Raw Synapse Weight)</th></tr></thead><tbody>{''.join(hub_rows)}</tbody></table>
<h2>Binary-DAC Evaluation &amp; Causal Hub-Silencing Ablation</h2>
<table><thead><tr><th>Mode</th><th>Survival</th><th>Fwd Err</th><th>Lat Err</th><th>Yaw Err</th><th>Height Err</th></tr></thead><tbody>{ab_row}</tbody></table>
{vis_section}
<h2>Scripted Binary Stimulation &amp; Autonomous Vision Demos</h2>
<table><thead><tr><th>Run</th><th>Outcome</th><th>Segment</th><th>Binary Bits (fwd lat turn height)</th><th>Hub Outputs h_a</th><th>Measured Kinematics</th></tr></thead><tbody>{''.join(seg_html_rows)}</tbody></table>
</html>
""")


_WORKER_CTX: dict = {}


def _init_viewer_worker(cfg: dict) -> None:
    torch.set_num_threads(1)
    policy = load_flywire_dac_policy(Path(cfg['ckpt']), arithmetic='sparse').eval()
    m_path = ARENA_BODY if cfg['arena_model'] else BODY
    world = InitStateReviewWorld(Path(cfg['init_states_npz']), model_path=m_path)
    m = world.model
    sampler = AlignedBalanceSampler(SimpleNamespace(model=m, data=world.data, pelvis_id=m.body('pelvis').id))
    scene = mujoco.MjvScene(m, maxgeom=10000)
    option, camera = mujoco.MjvOption(), mujoco.MjvCamera()
    if cfg['hide_tendons']:
        option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        world=world,
        sampler=sampler,
        scene=scene,
        option=option,
        camera=camera,
        policy=policy,
        calm0=cfg['calm0'],
        output=Path(cfg['output']),
        hide_tendons=bool(cfg['hide_tendons']),
        stand_pose=cfg['stand_pose'],
        recoverable_falls=bool(cfg['recoverable_falls']),
        max_down_s=float(cfg['max_down_s']),
    )


def _render_one_worker(task: tuple[int, dict, bool]) -> tuple[int, dict, dict | None, str]:
    idx, spec, need_geom = task
    ctx = _WORKER_CTX
    heavy_keys = ('times', 'telemetry', 'packed', 'probes', 'roller_poses', 'loose_poses')
    run_entry, geometry_data, _ = record_dac_viewer_episode(
        ctx['world'], ctx['sampler'], ctx['scene'], ctx['option'], ctx['camera'],
        ctx['policy'], ctx['calm0'], spec, ctx['output'], ctx.get('geometry_data'),
        hide_tendons=ctx['hide_tendons'], stand_pose=ctx['stand_pose'],
        recoverable_falls=ctx['recoverable_falls'], max_down_s=ctx['max_down_s'],
    )
    ctx['geometry_data'] = geometry_data
    duration_s = float(run_entry['times'][-1])
    frame_count = len(run_entry['times'])
    pf = run_entry['metrics']['physical_fall']
    n_f = int(run_entry['metrics'].get('falls_count', 0))
    n_rec = int(run_entry['metrics'].get('falls_recovered', 0))
    if pf is not None:
        st_s = f"unrecovered {pf['time']:.2f}s"
    elif n_f > 0:
        st_s = f"recovered {n_rec}/{n_f} falls · {duration_s:.2f}s"
    elif run_entry['metrics'].get('falling_at_horizon'):
        st_s = f"FALLING AT HORIZON ({duration_s:.2f}s, pz={run_entry['metrics'].get('end_pz')}m)"
    else:
        st_s = f"survived {duration_s:.2f}s"
    run_entry['label'] = f"{spec['base_label']} ({st_s})"
    slug = run_entry['slug']
    ep_dir = ctx['output'] / 'episodes' / slug
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / 'metrics.json').write_text(json.dumps(run_entry['metrics'], indent=2) + '\n')
    heavy = {k: run_entry[k] for k in heavy_keys if k in run_entry}
    gz_bytes = gzip.compress(
        json.dumps(_sanitize_json(heavy), separators=(',', ':'), allow_nan=False).encode('utf-8'),
        compresslevel=6,
    )
    (ep_dir / 'run.json.gz').write_bytes(gz_bytes)
    stub = {k: v for k, v in run_entry.items() if k not in heavy_keys}
    stub['duration_s'] = duration_s
    stub['frame_count'] = frame_count
    stub['data_url'] = f'episodes/{slug}/run.json.gz'
    msg = f"Rendered {spec['slug']:24s}: {st_s} disp_x={run_entry['metrics']['pelvis_displacement'][0]:+.2f}m"
    return idx, stub, (geometry_data if need_geom else None), msg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, default=DEFAULT_DAC_CKPT)
    p.add_argument('--eval-json', type=Path, default=DEFAULT_DAC_EVAL)
    p.add_argument('--vision-eval-json', type=Path, default=None)
    p.add_argument('--dac-config', type=Path, default=DEFAULT_DAC_CONFIG)
    p.add_argument('--init-states-npz', type=Path, default=DEFAULT_INIT_STATES_NPZ)
    p.add_argument('--omni-clips-npz', type=Path, default=Path('/home/mark/tmp/human-fly/agy/omni_clip_bank_v2.npz'))
    p.add_argument('--cases', type=Path, default=ROOT / 'artifacts/verification/common-native-review-v2-20261127/cases.json')
    p.add_argument('--selection-report', type=Path, default=DEFAULT_SELECTION_REPORT)
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/three-viewer-flywire-s5-dac-20261217')
    p.add_argument('--review', type=Path, default=ROOT / 'artifacts/flywire-s5-dac-review-20261217/index.html')
    p.add_argument('--hide-tendons', action='store_true')
    p.add_argument('--include-dac-roll', action='store_true')
    p.add_argument('--arena-model', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--recoverable-falls', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--max-down-s', type=float, default=6.5)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--skip-review', action='store_true')
    args = p.parse_args()

    started = time.perf_counter()
    torch.set_num_threads(1)
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    meta = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    steps = int(meta.get('steps', 0))
    dac_cfg = json.loads(args.dac_config.read_text())

    sel_ids = {r['id'] for r in json.loads(args.selection_report.read_text())['rows']}
    all_cases = json.loads(args.cases.read_text())['cases']
    calm0 = next(c for c in all_cases if c['id'] in sel_ids and c['condition'] == 'calm')

    if args.arena_model:
        build_or_load_arena_model()
    omni_npz_p = Path(args.omni_clips_npz) if args.omni_clips_npz else Path('/home/mark/tmp/human-fly/agy/omni_clip_bank_v2.npz')
    stand_pose = None
    if omni_npz_p.exists():
        zo_v = np.load(omni_npz_p, allow_pickle=True)
        rgs_v = json.loads(str(zo_v['ranges'].item() if hasattr(zo_v['ranges'], 'item') else zo_v['ranges']))
        st_v = [it for it in rgs_v if str(it.get('clip', '')) == 'stand_to_walk']
        if st_v:
            stand_pose = zo_v['qpos'][int(st_v[0]['start'])].copy()

    specs = make_dac_viewer_specs(str(args.ckpt), steps, include_dac_roll=bool(args.include_dac_roll))
    heavy_keys = ('times', 'telemetry', 'packed', 'probes', 'roller_poses', 'loose_poses')
    geometry_data = None

    if int(args.workers) > 1:
        worker_cfg = dict(
            ckpt=str(args.ckpt),
            arena_model=bool(args.arena_model),
            init_states_npz=str(args.init_states_npz),
            hide_tendons=bool(args.hide_tendons),
            calm0=calm0,
            output=str(args.output),
            stand_pose=stand_pose,
            recoverable_falls=bool(args.recoverable_falls),
            max_down_s=float(args.max_down_s),
        )
        ordered_stubs: list[dict | None] = [None] * len(specs)
        with ProcessPoolExecutor(
            max_workers=int(args.workers),
            initializer=_init_viewer_worker,
            initargs=(worker_cfg,),
        ) as ex:
            futs = [ex.submit(_render_one_worker, (i, spec, i == 0)) for i, spec in enumerate(specs)]
            for fut in as_completed(futs):
                idx, stub, g_data, msg = fut.result()
                ordered_stubs[idx] = stub
                if g_data is not None:
                    geometry_data = g_data
                print(msg, flush=True)
        lazy_runs = [s for s in ordered_stubs if s is not None]
    else:
        policy = load_flywire_dac_policy(args.ckpt, arithmetic='sparse').eval()
        world = InitStateReviewWorld(args.init_states_npz, model_path=(ARENA_BODY if args.arena_model else BODY))
        m = world.model
        floor_z_v = float(m.geom_pos[m.geom('floor').id, 2])
        if stand_pose is None:
            stand_pose, _ = build_symmetric_stand_qpos(m, floor_z=floor_z_v)
        sampler = AlignedBalanceSampler(SimpleNamespace(model=m, data=world.data, pelvis_id=m.body('pelvis').id))
        scene = mujoco.MjvScene(m, maxgeom=10000)
        option, camera = mujoco.MjvOption(), mujoco.MjvCamera()
        if args.hide_tendons:
            option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
        lazy_runs = []
        for spec in specs:
            run_entry, geometry_data, _ = record_dac_viewer_episode(
                world, sampler, scene, option, camera, policy, calm0, spec, args.output, geometry_data,
                hide_tendons=bool(args.hide_tendons), stand_pose=stand_pose,
                recoverable_falls=bool(args.recoverable_falls), max_down_s=float(args.max_down_s),
            )
            duration_s = float(run_entry['times'][-1])
            frame_count = len(run_entry['times'])
            pf = run_entry['metrics']['physical_fall']
            n_f = int(run_entry['metrics'].get('falls_count', 0))
            n_rec = int(run_entry['metrics'].get('falls_recovered', 0))
            if pf is not None:
                st_s = f"unrecovered {pf['time']:.2f}s"
            elif n_f > 0:
                st_s = f"recovered {n_rec}/{n_f} falls · {duration_s:.2f}s"
            elif run_entry['metrics'].get('falling_at_horizon'):
                st_s = f"FALLING AT HORIZON ({duration_s:.2f}s, pz={run_entry['metrics'].get('end_pz')}m)"
            else:
                st_s = f"survived {duration_s:.2f}s"
            run_entry['label'] = f"{spec['base_label']} ({st_s})"
            slug = run_entry['slug']
            ep_dir = args.output / 'episodes' / slug
            ep_dir.mkdir(parents=True, exist_ok=True)
            (ep_dir / 'metrics.json').write_text(json.dumps(run_entry['metrics'], indent=2) + '\n')
            heavy = {k: run_entry[k] for k in heavy_keys if k in run_entry}
            gz_bytes = gzip.compress(
                json.dumps(_sanitize_json(heavy), separators=(',', ':'), allow_nan=False).encode('utf-8'),
                compresslevel=6,
            )
            (ep_dir / 'run.json.gz').write_bytes(gz_bytes)
            stub = {k: v for k, v in run_entry.items() if k not in heavy_keys}
            stub['duration_s'] = duration_s
            stub['frame_count'] = frame_count
            stub['data_url'] = f'episodes/{slug}/run.json.gz'
            lazy_runs.append(stub)
            print(f"Rendered {spec['slug']:24s}: {st_s} disp_x={run_entry['metrics']['pelvis_displacement'][0]:+.2f}m", flush=True)

    if not args.skip_review:
        build_dac_review_html(args.review, args.output, lazy_runs, dac_cfg, args.eval_json, args.vision_eval_json)

    payload = dict(
        geometry=geometry_data, runs=lazy_runs, three_version='0.180.0', body_variant='full', tendons_hidden=bool(args.hide_tendons),
    )
    template = (ROOT / 'web/viewer/index.html').read_text()
    template = template.replace(
        '<h1>Walking lab</h1><p class="intro">Watch the gait. Follow the push. Inspect where tracking breaks.</p>',
        '<h1>Walking lab · Stage 15 FlyWire Binary-DAC (24 Episodes)</h1>'
        '<p class="intro">Strictly binary {0,1}^24 stimulation on unmodified FlyWire v783 interior trigger neurons with supervised fallen-posture shunt (P -| H), autonomous double-bar dive-roll-to-stand ([C4]), vision-driven mine/debris foot placement, full-body landmines, 2.5 s cinematic Sarlacc swallow, devious hazard combos ([P5]), and a 60s multi-path labyrinth ([G4]).</p>',
    )
    template = template.replace('<option value="load">Foot loads</option>', '<option value="load" selected>Foot loads</option>')
    template = template.replace('../review/index.html', html.escape(os.path.relpath(args.review, args.output), quote=True))
    bundle = (ROOT / 'web/viewer/dist/viewer.js').read_text()
    page = template.replace(
        '__RUN_DATA__',
        json.dumps(_sanitize_json(payload), separators=(',', ':'), allow_nan=False).replace('<', '\\u003c'),
    )
    page = page.replace('__VIEWER_BUNDLE__', bundle.replace('</script', '<\\/script'))
    (args.output / 'index.html').write_text(page)
    shutil.copy2(ROOT / 'web/viewer/node_modules/three/LICENSE', args.output / 'THREE-LICENSE.txt')
    if (ROOT / 'web/viewer/FLYBODY-LICENSE.txt').exists():
        shutil.copy2(ROOT / 'web/viewer/FLYBODY-LICENSE.txt', args.output / 'FLYBODY-LICENSE.txt')

    manifest = dict(
        created_at=datetime.now(ZONE).isoformat(),
        episodes=len(lazy_runs),
        frames=sum(int(r['frame_count']) for r in lazy_runs),
        html_bytes=(args.output / 'index.html').stat().st_size,
        elapsed_seconds=round(time.perf_counter() - started, 2),
        checkpoint_sha256=sha256(args.ckpt),
        dac_config=str(args.dac_config),
        review_page=str(args.review),
        runs=[dict(slug=s['slug'], label=r['label'], frames=int(r['frame_count']), path=r['path']) for s, r in zip(specs, lazy_runs)],
    )
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(viewer=str(args.output / 'index.html'), review=str(args.review), episodes=len(lazy_runs), frames=manifest['frames'], html_mb=round(manifest['html_bytes'] / 1e6, 2))), flush=True)


if __name__ == '__main__':
    main()
