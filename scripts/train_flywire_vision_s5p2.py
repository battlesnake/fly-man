"""Stage 5 Phase 2 Trainer: Unmodified Upstream FlyWire Vision/Sensory -> Trigger (`S -> L_pre -> U`).

Loads a frozen Phase 1 `FlyWireDACPolicy` checkpoint (`U -> H -> L_post -> M` and `P -> L_prop -> M`
stay 100% frozen), trains ONLY `vision_encoder`, `raw_gain_lpre`, `bias_lpre`, `raw_gain_u`, `bias_u`
with Straight-Through Estimator (STE) binary spikes `{0, 1}^{24}` at `U`, then verifies closed-loop
native MuJoCo obstacle-course navigation + causal `silence_hubs=True` ablation.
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
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.train_flywire_vision_s5p2', *sys.argv[1:]], _env)

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from human_fly.flywire_dac_policy import (
    cmd4_to_hub_targets,
    load_flywire_dac_policy,
    save_flywire_dac_checkpoint,
)
from human_fly.flywire_dac_vision import (
    VISION_SCENARIO_SPECS,
    encode_egocentric_scene_128,
    eval_vision_scenario_step,
    scene_target_cmd4,
)
from human_fly.runtime import ROOT

DEFAULT_INIT_STATES_NPZ = Path('/home/mark/tmp/human-fly/agy/v2_selection_init_states.npz')
DEFAULT_SELECTION_REPORT = ROOT / 'artifacts/claude/eval/l4-v3-i090-v2-selection/report.json'


def sample_vision_dataset(
    n_samples: int,
    rng: np.random.Generator,
    codec,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate diverse ego-centric visual scenes and corresponding target `[u_bin, h_des, cmd4]`."""
    cats = rng.choice(
        ['slalom', 'stop_goal', 'low_bar', 'double_bar_roll', 'pillar', 'step_over', 'rough_ground', 'combo_course', 'combo_step', 'combo_rough'],
        size=n_samples,
        p=[0.09, 0.07, 0.12, 0.14, 0.11, 0.14, 0.07, 0.08, 0.12, 0.06],
    )
    # 3-way bearing mix: 35% tight straight [-0.14, 0.14], 35% medium [-0.65, 0.65], 30% full [-pi, pi]
    u_ang = rng.random(n_samples)
    ang = np.where(
        u_ang < 0.35,
        rng.uniform(-0.14, 0.14, size=n_samples),
        np.where(u_ang < 0.70, rng.uniform(-0.65, 0.65, size=n_samples), rng.uniform(-math.pi, math.pi, size=n_samples)),
    ).astype(np.float32)
    dist = np.where(
        cats == 'stop_goal',
        rng.uniform(0.05, 0.42, size=n_samples),
        rng.uniform(0.55, 14.0, size=n_samples),
    ).astype(np.float32)
    goal_dx = (dist * np.cos(ang)).astype(np.float32)
    goal_dy = (dist * np.sin(ang)).astype(np.float32)

    # Continuous 3-tier pace sampling (careful ~0.72, casual ~1.00, reckless ~1.35-1.65) + explicit stand 0.0
    u_pace = rng.random(n_samples)
    pace_choices = np.where(
        u_pace < 0.08,
        0.0,
        np.where(
            u_pace < 0.32,
            rng.uniform(0.58, 0.86, size=n_samples),
            np.where(u_pace < 0.72, rng.uniform(0.88, 1.16, size=n_samples), rng.uniform(1.18, 1.70, size=n_samples)),
        ),
    ).astype(np.float32)
    pace_choices = np.where(cats == 'stop_goal', np.float32(0.0), pace_choices)
    pace_choices = np.where((cats != 'stop_goal') & (pace_choices == 0.0), np.float32(1.0), pace_choices)

    is_step_cat = (cats == 'step_over') | (cats == 'combo_step')
    is_rough_cat = (cats == 'rough_ground') | (cats == 'combo_rough')
    bar_active = ((cats == 'low_bar') | (cats == 'double_bar_roll') | is_step_cat | is_rough_cat | (cats == 'combo_course')).astype(np.float32)
    bar_dx = np.where(
        bar_active > 0.5,
        np.where(is_step_cat | is_rough_cat, rng.uniform(-0.65, 2.7, size=n_samples), rng.uniform(-2.1, 5.2, size=n_samples)),
        12.0,
    ).astype(np.float32)
    bar_dy = np.where(
        bar_active > 0.5,
        np.where(rng.random(n_samples) < 0.60, rng.uniform(-0.45, 0.45, size=n_samples), rng.uniform(-3.2, 3.2, size=n_samples)),
        0.0,
    ).astype(np.float32)
    bar_h_duck = rng.uniform(0.70, 0.86, size=n_samples)
    bar_h_rough = rng.uniform(0.905, 0.965, size=n_samples)
    bar_h_step = rng.uniform(1.02, 1.18, size=n_samples)
    bar_h_roll = rng.uniform(0.40, 0.52, size=n_samples)
    bar_h = np.where(
        bar_active > 0.5,
        np.where(
            cats == 'double_bar_roll',
            bar_h_roll,
            np.where(is_step_cat, bar_h_step, np.where(is_rough_cat, bar_h_rough, bar_h_duck)),
        ),
        2.0,
    ).astype(np.float32)

    obs_active = ((cats == 'pillar') | (cats == 'combo_course') | (cats == 'combo_step') | (cats == 'combo_rough')).astype(np.float32)
    obs_dx = np.where(obs_active > 0.5, rng.uniform(-0.6, 5.8, size=n_samples), 12.0).astype(np.float32)
    # Widened obs_dy [-2.2, 2.2] & obs_r [0.15, 1.80] so wide Pits & Sarlaccs (r ~ 1.47 m) are 100% in-distribution!
    obs_dy = np.where(obs_active > 0.5, rng.uniform(-2.20, 2.20, size=n_samples), 0.0).astype(np.float32)
    obs_r = np.where(
        obs_active > 0.5,
        np.where(rng.random(n_samples) < 0.35, rng.uniform(0.95, 1.80, size=n_samples), rng.uniform(0.15, 0.72, size=n_samples)),
        0.0,
    ).astype(np.float32)

    kw = dict(
        goal_dx=torch.from_numpy(goal_dx).to(dev),
        goal_dy=torch.from_numpy(goal_dy).to(dev),
        pace_mode=torch.from_numpy(pace_choices).to(dev),
        bar_active=torch.from_numpy(bar_active).to(dev),
        bar_dx=torch.from_numpy(bar_dx).to(dev),
        bar_dy=torch.from_numpy(bar_dy).to(dev),
        bar_h=torch.from_numpy(bar_h).to(dev),
        obs_active=torch.from_numpy(obs_active).to(dev),
        obs_dx=torch.from_numpy(obs_dx).to(dev),
        obs_dy=torch.from_numpy(obs_dy).to(dev),
        obs_r=torch.from_numpy(obs_r).to(dev),
    )
    vis = encode_egocentric_scene_128(**kw)
    cmd4 = scene_target_cmd4(**kw)
    u_bin, h_quant, _ = codec.encode_cmd4(cmd4)
    h_des = cmd4_to_hub_targets(cmd4)
    return vis, u_bin, h_quant, h_des


def eval_closed_loop_vision_scenarios(
    policy,
    *,
    init_states_npz: Path,
    cases_json: Path,
    selection_report: Path,
    silence_hubs: bool = False,
    include_roll: bool = False,
    symmetric_stand: bool = False,
    arena_model: bool = True,
    recoverable_falls: bool = True,
    max_down_s: float = 6.0,
) -> dict[str, dict]:
    """Run closed-loop 20 s MuJoCo scenarios strictly via autonomous 128-D vision."""
    from human_fly.arena_rollout import WALL_MINE_BODY_NAMES, compute_course_score, scenario_time_target_s
    from human_fly.axis_symmetry import build_symmetric_stand_qpos, pelvis_heading_cs
    from human_fly.common_evaluation import RecoverableFallTracker, RollTolerantFallTracker
    from human_fly.disturbances import FallMonitor
    from human_fly.free_mocap import BODY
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
        get_leg_actuator_indices,
        get_loose_rock_body_ids,
        local_ground_z,
        sample_lookdown_heightmap_cpu,
        sample_tactile_and_golgi_cpu,
        set_floor_collision_enabled,
        transform_layout_to_world,
    )
    from scripts.build_bal4_viewer import raw_input
    from scripts.build_flywire_s4_viewer import InitStateReviewWorld
    from types import SimpleNamespace
    import mujoco

    torch.set_num_threads(1)
    sel_ids = {r['id'] for r in json.loads(selection_report.read_text())['rows']}
    calm0 = next(c for c in json.loads(cases_json.read_text())['cases'] if c['id'] in sel_ids and c['condition'] == 'calm')
    m_path = ARENA_BODY if (arena_model and ARENA_BODY.exists()) else BODY
    world = InitStateReviewWorld(init_states_npz, model_path=m_path)
    pelvis_id = int(world.model.body('pelvis').id)
    head_id = int(world.model.body('head_neck').id)
    neck_fe_qadr = int(world.model.jnt_qposadr[world.model.joint('T1_head_neck_FE').id])
    foot_bids = [int(world.model.body(k).id) for k in ('calcn_r', 'toes_r', 'calcn_l', 'toes_l')]
    hand_bids = [int(world.model.body(k).id) for k in ('hand_r', 'hand_l')]
    wall_mine_bids = [
        int(world.model.body(k).id)
        for k in WALL_MINE_BODY_NAMES
        if mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, k) >= 0
    ]
    leg_r_act_idx, leg_l_act_idx = get_leg_actuator_indices(world.model)
    floor_z_v = float(world.model.geom_pos[world.model.geom('floor').id, 2])
    stand_q, stand_v = build_symmetric_stand_qpos(world.model, floor_z=floor_z_v)
    terr_neutral = torch.zeros((1, int(getattr(policy, 'terrain_dim', 0))), dtype=torch.float32)
    if terr_neutral.shape[1] >= EXTRA_SENSORY_DIM:
        terr_neutral[0, 24] = -0.05
    results = {}

    for slug, sc in VISION_SCENARIO_SPECS.items():
        if not include_roll and slug in ('vis-05-double-bar-roll', 'vis-10-corridor-double-bar-roll'):
            continue
        case = dict(calm0)
        case['pulses'] = list(sc.get('pulses', []))
        world.set_case(case)
        if m_path != BODY:
            apply_arena_layout(world.model, world.data, {}, floor_z=floor_z_v)
            world.refresh()
        if symmetric_stand:
            world.data.qpos[:86] = stand_q[:86]
            world.data.qvel[:85] = stand_v[:85]
            world.data.act[:] = 0.05
            world.data.xfrc_applied[:] = 0.0
            mujoco.mj_fwdPosition(world.model, world.data)
            mujoco.mj_fwdVelocity(world.model, world.data)
            world.rollout_start = float(world.data.time)
            world.refresh()
            world.monitor = FallMonitor(SimpleNamespace(model=world.model, data=world.view, pelvis_id=pelvis_id))
            world.monitor.sample()
            world.first_failure = None

        # Calm 40-tick (0.80 s) normal-walk pre-roll so autonomous vision scenarios start from settled stride
        u_pre, _, _ = policy.codec.encode_cmd4(torch.tensor([[1.05, 0.0, 0.0, 0.0]], dtype=torch.float32))
        mem_pre = None
        for _ in range(40):
            raw_pre = raw_input(world)
            with torch.inference_mode():
                act_pre, mem_pre = policy.step(
                    torch.from_numpy(raw_pre)[None], mem_pre, u_binary=u_pre,
                    terrain_obs=(terr_neutral if int(getattr(policy, 'terrain_dim', 0)) > 0 else None),
                    optogenetic_clamp=True,
                )
            world.step(act_pre[0].cpu().numpy())
            if world.first_failure is not None:
                world.set_case(case)
                mem_pre = None
                break
        world.rollout_start = float(world.data.time)
        world.first_failure = None
        world.monitor = FallMonitor(SimpleNamespace(model=world.model, data=world.view, pelvis_id=pelvis_id))
        world.monitor.sample()

        raw0 = raw_input(world)
        origin_xy = world.data.xpos[pelvis_id, :2].astype(np.float64).copy()
        ch0_t, sh0_t = pelvis_heading_cs(torch.from_numpy(raw0).float())
        origin_ch, origin_sh = float(ch0_t), float(sh0_t)
        layout_world = transform_layout_to_world(sc, origin_xy, origin_ch, origin_sh, floor_z=floor_z_v)
        roller_bids: list[int] = []
        loose_bids: list[int] = []
        if m_path != BODY:
            roller_bids = apply_arena_layout(world.model, world.data, layout_world, floor_z=floor_z_v)
            loose_bids = get_loose_rock_body_ids(world.model, len(layout_world.get('loose_rocks', ())))
            world.refresh()
        landmine_ctrl = LandmineController(layout_world.get('landmines', []), floor_z=floor_z_v)
        sarlacc_ctrl = SarlaccController(layout_world.get('sarlaccs', []), floor_z=floor_z_v)
        cx_mem = CentralComplexHazardMemory()
        prev_yaw_val: float | None = None
        pit_death = False
        has_pits = bool(layout_world.get('pits'))

        roll_grace_s = float(sc.get('roll_grace_s', 0.0))
        tracker = RollTolerantFallTracker(roll_grace_s=roll_grace_s)
        rec_tracker = RecoverableFallTracker(max_down_s=float(max_down_s)) if recoverable_falls else None
        mem_state = mem_pre
        wp_idx = 0
        pz_all, under_bar_pz, pil_clears, vl_near_pil, u_codes = [], [], [], [], []
        roll_min_up, roll_min_pz, bar_head_z = [], [], []
        last_info = dict(loc_x=0.0, loc_y=0.0, wp_idx=0, goal_dist=99.0, in_roll_zone=False, at_finish=False)
        max_ticks = int(sc.get('horizon_ticks', 1000))
        survived_ticks = 0
        finish_dwell = 0
        completed_finish = False
        support_tr = StanceSupportTracker(floor_z=floor_z_v)

        roll_state: dict = {'done': set(), 'active_ticks': 0}
        for tick in range(max_ticks):
            t_next = round((tick + 1) * 0.02, 4)
            raw = raw_input(world)
            sup_z = support_tr.update(
                float(world.data.xpos[pelvis_id, 2]),
                world.data.xpos[foot_bids, 2],
                floor_z=floor_z_v,
            )
            raw_adj = raw.copy()
            raw_adj[0] -= (sup_z - floor_z_v)
            pel_xy = world.data.xpos[pelvis_id, :2].astype(np.float64)
            ch_t, sh_t = pelvis_heading_cs(torch.from_numpy(raw).float())
            c_h, s_h = float(ch_t), float(sh_t)
            live_rollers_xy = [(float(world.data.xpos[bid, 0]), float(world.data.xpos[bid, 1])) for bid in roller_bids]
            is_fallen_now = bool((float(world.data.xpos[pelvis_id, 2]) - sup_z) < 0.50 or float(world.data.xmat[pelvis_id, 7]) < 0.65)
            vis_128, _, info, wp_idx = eval_vision_scenario_step(
                sc,
                pelvis_xy=pel_xy,
                c_h=c_h,
                s_h=s_h,
                origin_xy=origin_xy,
                origin_ch=origin_ch,
                origin_sh=origin_sh,
                wp_idx=wp_idx,
                support_z_rel=(sup_z - floor_z_v),
                live_rollers_xy=live_rollers_xy,
                sim_tick=tick,
                is_fallen=is_fallen_now,
                roll_state=roll_state,
            )
            last_info = info
            terr_in = None
            t_dim = int(getattr(policy, 'terrain_dim', 0))
            if t_dim >= EXTRA_SENSORY_DIM:
                live_rollers_xyz = [
                    (
                        float(world.data.xpos[bid, 0]),
                        float(world.data.xpos[bid, 1]),
                        float(world.data.xpos[bid, 2]) + ROLLER_RADIUS,
                        math.atan2(
                            2.0 * (float(world.data.xquat[bid, 0]) * float(world.data.xquat[bid, 3]) + float(world.data.xquat[bid, 1]) * float(world.data.xquat[bid, 2])),
                            1.0 - 2.0 * (float(world.data.xquat[bid, 2]) ** 2 + float(world.data.xquat[bid, 3]) ** 2),
                        ),
                    )
                    for bid in roller_bids
                ]
                live_loose_xyz = [(float(world.data.xpos[bid, 0]), float(world.data.xpos[bid, 1]), float(world.data.xpos[bid, 2]) + 0.04) for bid in loose_bids]
                t24 = sample_lookdown_heightmap_cpu(
                    layout_world, pel_xy, c_h, s_h, sup_z,
                    head_pitch_rad=float(world.data.qpos[neck_fe_qadr]),
                    floor_z=floor_z_v,
                    live_rollers_xy=live_rollers_xyz,
                    live_loose_xy=live_loose_xyz,
                )
                if t_dim >= EXTRA_SENSORY_DIM_S13:
                    tac16 = sample_tactile_and_golgi_cpu(
                        world.model, world.data, c_h, s_h, foot_bids, hand_bids,
                        leg_r_act_idx=leg_r_act_idx, leg_l_act_idx=leg_l_act_idx,
                    )
                    cur_yaw = math.atan2(s_h, c_h)
                    dyaw = 0.0 if prev_yaw_val is None else math.atan2(math.sin(cur_yaw - prev_yaw_val), math.cos(cur_yaw - prev_yaw_val))
                    prev_yaw_val = cur_yaw
                    mem4 = cx_mem.step(t24, tac16, dyaw=dyaw)
                    terr_in = torch.from_numpy(np.concatenate((t24, info['gaze_cue'], tac16, mem4), axis=0))[None]
                else:
                    terr_in = torch.from_numpy(np.concatenate((t24, info['gaze_cue']), axis=0))[None]
            with torch.inference_mode():
                act, mem_state = policy.step(
                    torch.from_numpy(raw_adj)[None],
                    mem_state,
                    vision_obs=vis_128,
                    terrain_obs=terr_in,
                    optogenetic_clamp=False,
                    binary_ste=True,
                    silence_hubs=silence_hubs,
                )
                u_bin = policy._last_u_act[0].cpu().numpy()
            u_codes.append(''.join(str(int(round(v))) for v in u_bin.tolist()))

            pz_val = float(world.data.xpos[pelvis_id, 2])
            pz_all.append(pz_val)
            if info['under_bar']:
                under_bar_pz.append(pz_val)
                bar_head_z.append(float(world.data.xpos[head_id, 2]))
            if info.get('in_roll_zone'):
                roll_min_up.append(float(world.data.xmat[pelvis_id, 7]))
                roll_min_pz.append(pz_val)
            if sc.get('pillars'):
                pil_clears.append(info['min_pil_clear'])
                if info['min_pil_clear'] < 1.2:
                    vl_near_pil.append(abs(-s_h * float(world.data.qvel[0]) + c_h * float(world.data.qvel[1])))

            foot_xyz = world.data.xpos[foot_bids].copy()
            extra_wall_xyz = world.data.xpos[wall_mine_bids].copy()
            blast_pf, blast_fbid, blast_ff = landmine_ctrl.step_multibody(
                sim_time=round(tick * 0.02, 4),
                foot_positions=foot_xyz,
                pelvis_xy=pel_xy,
                foot_body_ids=foot_bids,
                extra_body_positions=extra_wall_xyz,
                extra_body_ids=wall_mine_bids,
            )
            sar_pf, sar_bid, sar_bf = sarlacc_ctrl.step(
                sim_time=round(tick * 0.02, 4),
                pelvis_xyz=world.data.xpos[pelvis_id].copy(),
                foot_positions=foot_xyz,
                foot_body_ids=foot_bids,
            )
            if sarlacc_ctrl.swallowing and m_path != BODY:
                set_floor_collision_enabled(world.model, False)
            tot_pf = None
            if blast_pf is not None or sar_pf is not None:
                tot_pf = (blast_pf if blast_pf is not None else np.zeros(3)) + (sar_pf if sar_pf is not None else np.zeros(3))
            extra_bf = []
            if blast_fbid is not None and blast_ff is not None:
                extra_bf.append((blast_fbid, blast_ff))
            if sar_bid is not None and sar_bf is not None:
                extra_bf.append((sar_bid, sar_bf))
            world.step(act[0].cpu().numpy().copy(), extra_pelvis_force=tot_pf, extra_body_forces=(extra_bf or None))
            survived_ticks = tick + 1
            pz_post = float(world.data.xpos[pelvis_id, 2])
            up_post = float(world.data.xmat[pelvis_id, 7])
            if sarlacc_ctrl.swallowing:
                pit_death = True
                if sarlacc_ctrl.swallow_done:
                    break
                continue
            if has_pits and pz_post < floor_z_v - 0.55:
                pit_death = True
                break
            gz_post = local_ground_z(layout_world, float(world.data.xpos[pelvis_id, 0]), float(world.data.xpos[pelvis_id, 1]), floor_z=floor_z_v)
            if roll_grace_s > 0.0:
                world.first_failure = None
                f_time = tracker.update(
                    sim_time=t_next,
                    pelvis_z=pz_post - gz_post,
                    upright=up_post,
                    monitor_failure=False,
                    in_roll_zone=bool(info.get('in_roll_zone', False)),
                )
                if f_time is not None:
                    break
            elif rec_tracker is not None:
                mon_fail = bool(world.first_failure is not None)
                world.first_failure = None
                world.monitor.first = None
                rst = rec_tracker.update(
                    sim_time=t_next, pelvis_z=pz_post, upright=up_post,
                    monitor_failure=mon_fail, local_ground_z=gz_post,
                )
                if rst['timed_out']:
                    break
            elif world.first_failure is not None:
                break
            if info.get('at_finish', False) and (pz_post - gz_post >= 0.72) and (up_post >= 0.80):
                finish_dwell += 1
                if finish_dwell >= 100:
                    completed_finish = True
                    break
            else:
                finish_dwell = 0

        if roll_grace_s > 0.0:
            fell_t = tracker.finalize()
            rec_sum = dict(fall_count=(1 if fell_t is not None else 0), recovered_falls=0, unrecovered_falls=(1 if fell_t is not None else 0), timed_out=bool(fell_t is not None), score_penalty=(10.5 if fell_t is not None else 0.0), events=[])
        elif rec_tracker is not None:
            rec_sum = rec_tracker.finalize(round(survived_ticks * 0.02, 4))
            fell_t = rec_sum['first_unrecovered_time']
        else:
            fell_t = world.first_failure
            rec_sum = dict(fall_count=(1 if fell_t is not None else 0), recovered_falls=0, unrecovered_falls=(1 if fell_t is not None else 0), timed_out=bool(fell_t is not None), score_penalty=(10.5 if fell_t is not None else 0.0), events=[])
        end_pz = float(world.data.xpos[pelvis_id, 2])
        end_up = float(world.data.xmat[pelvis_id, 7])
        mines_trig = [float(lm['triggered_time']) for lm in layout_world.get('landmines', []) if lm.get('triggered_time') is not None]
        mine_penalty = 6.0 * float(len(mines_trig))
        pit_penalty = 12.0 if pit_death else 0.0
        if pit_death and fell_t is None:
            fell_t = round(survived_ticks * 0.02, 2)
        has_roll_gate = any(bool(b.get('is_roll_gate', False) or b.get('lower_bar_top_z', 0.0) > 0.0) for b in sc.get('low_bars', ()))
        bar_clear_pass = None
        if has_roll_gate:
            bar_x0 = float(sc['low_bars'][0]['x'])
            bar_clear_pass = bool((fell_t is None) and (float(last_info['loc_x']) >= bar_x0 + 0.60) and (end_pz >= 0.72) and (end_up >= 0.78))
        t_tgt = scenario_time_target_s(sc)
        t_surv = round(survived_ticks * 0.02, 2)
        c_score = compute_course_score(
            pace_tier=str(sc.get('pace_tier', 'casual')),
            time_target_s=t_tgt,
            survived_s=t_surv,
            completed_finish=bool(completed_finish),
            fall_penalty=float(rec_sum['score_penalty']),
            mines_triggered=len(mines_trig),
            pit_or_sarlacc_death=bool(pit_death),
            unrecovered_falls=int(rec_sum['unrecovered_falls']),
        )
        # Single-count fatal pit/Sarlacc death cleanly
        eff_unrec = int(rec_sum['unrecovered_falls']) if (pit_death and int(rec_sum['unrecovered_falls']) > 0) else (int(rec_sum['unrecovered_falls']) + (1 if pit_death else 0))
        eff_falls = int(rec_sum['fall_count']) if (pit_death and int(rec_sum['unrecovered_falls']) > 0) else (int(rec_sum['fall_count']) + (1 if pit_death else 0))
        if m_path != BODY:
            apply_arena_layout(world.model, world.data, {}, floor_z=floor_z_v)
        results[slug] = dict(
            short_id=str(sc.get('short_id', '')),
            pace_tier=str(sc.get('pace_tier', 'casual')),
            time_target_s=t_tgt,
            survived_s=t_surv,
            completed_finish=bool(completed_finish),
            fell_at=None if fell_t is None else round(float(fell_t), 2),
            fall_count=eff_falls,
            recovered_falls=int(rec_sum['recovered_falls']),
            unrecovered_falls=eff_unrec,
            pit_or_sarlacc_death=bool(pit_death),
            sarlacc_grabs=int(sarlacc_ctrl.grab_count),
            sarlacc_escapes=int(sarlacc_ctrl.escape_count),
            score_penalty=round(float(rec_sum['score_penalty']) + mine_penalty + pit_penalty, 3),
            course_score=c_score,
            fall_events=rec_sum['events'],
            landmines_triggered=mines_trig,
            bar_clear_pass=bar_clear_pass,
            disp_loc_x=round(float(last_info['loc_x']), 2),
            disp_loc_y=round(float(last_info['loc_y']), 2),
            waypoints_reached=int(wp_idx + (1 if last_info['goal_dist'] < 0.85 else 0)),
            total_waypoints=len(sc['waypoints']),
            final_goal_dist=round(float(last_info['goal_dist']), 2),
            mean_pz=round(float(np.mean(pz_all)), 3) if pz_all else None,
            under_bar_min_pz=round(float(np.min(under_bar_pz)), 3) if under_bar_pz else None,
            under_bar_mean_pz=round(float(np.mean(under_bar_pz)), 3) if under_bar_pz else None,
            under_bar_max_head_z=round(float(np.max(bar_head_z)), 3) if bar_head_z else None,
            roll_min_upright=round(float(np.min(roll_min_up)), 3) if roll_min_up else None,
            roll_min_pz=round(float(np.min(roll_min_pz)), 3) if roll_min_pz else None,
            min_pillar_clearance=round(float(np.min(pil_clears)), 3) if pil_clears else None,
            max_abs_vl_near_pillar=round(float(np.max(vl_near_pil)), 3) if vl_near_pil else None,
            unique_binary_trigger_codes=len(set(u_codes)),
            end_pz=round(end_pz, 3),
            end_up=round(end_up, 3),
        )
    return results


def _train_vision_main(a):
    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(int(rng.integers(2**62)))
    best_val_mae = 999.0
    best_path = a.out / 'vision-s5p2-best.pt'

    if a.eval_only:
        ck_prev = torch.load(best_path, map_location='cpu', weights_only=False)
        best_val_mae = float(ck_prev.get('val_hub_mae', ck_prev.get('extra', {}).get('val_hub_mae', 0.0)))
    else:
        policy = load_flywire_dac_policy(a.dac_ckpt, arithmetic=('dense' if a.device.startswith('cuda') else 'sparse')).to(dev)
        if int(getattr(a, 'vision_hidden', 0)) > 0 and int(policy.vision_hidden) != int(a.vision_hidden):
            vh = int(a.vision_hidden)
            n_s = len(policy.s_nodes)
            ve = nn.Sequential(
                nn.Linear(policy.vision_dim, vh),
                nn.LayerNorm(vh),
                nn.SiLU(),
                nn.Linear(vh, n_s),
            ).to(dev)
            nn.init.orthogonal_(ve[0].weight, gain=1.0); nn.init.zeros_(ve[0].bias)
            nn.init.orthogonal_(ve[3].weight, gain=0.5); nn.init.zeros_(ve[3].bias)
            policy.vision_encoder = ve
            policy.vision_hidden = vh
            policy.config['vision_hidden'] = vh
        policy.codec.to(dev)

        upstream_prefixes = ('vision_encoder.', 'raw_gain_lpre', 'bias_lpre', 'raw_gain_u', 'bias_u')
        for nm, prm in policy.named_parameters():
            prm.requires_grad_(nm.startswith(upstream_prefixes))
        trainable = [p for p in policy.parameters() if p.requires_grad]
        n_train_params = sum(p.numel() for p in trainable)
        n_frozen_params = sum(p.numel() for p in policy.parameters() if not p.requires_grad)
        print(f'[Phase 2 Vision Init] Trainable upstream params={n_train_params}, frozen downstream params={n_frozen_params}', flush=True)

        vis_tr, ub_tr, _, h_tr = sample_vision_dataset(a.train_samples, rng, policy.codec, dev)
        vis_va, ub_va, _, h_va = sample_vision_dataset(a.val_samples, rng, policy.codec, dev)
        raw_dummy_tr = torch.zeros((a.batch, 2304), dtype=torch.float32, device=dev)
        raw_dummy_va = torch.zeros((len(vis_va), 2304), dtype=torch.float32, device=dev)

        opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=3e-5)

        best_w_mae = 999.0
        log_path = a.out / 'metrics_vision.jsonl'
        log = log_path.open('w')

        axis_w = torch.tensor([1.0, 1.2, 4.0, 2.8], device=dev, dtype=torch.float32)

        for step in range(1, a.steps + 1):
            policy.train()
            idx = torch.randint(0, len(vis_tr), (a.batch,), device=dev)
            xb, u_tgt, h_tgt = vis_tr[idx], ub_tr[idx], h_tr[idx]

            _, _, h_ste = policy.forward_pre_tanh(
                raw_dummy_tr, vision_obs=xb, optogenetic_clamp=False, binary_ste=True, x_norm=raw_dummy_tr,
            )
            u_prob = policy._last_u_prob
            h_soft = torch.tanh(policy.hub_gains.unsqueeze(0) * (u_prob @ policy.W_uh.T))

            loss_ste = ((h_ste - h_tgt).square() * axis_w).mean()
            loss_soft = ((h_soft - h_tgt).square() * axis_w).mean()
            # Analytic bit-variance glitch penalty: penalizes opposing high-weight cancellation bits hovering near p=0.5!
            w_eff_sq = (policy.W_uh * policy.hub_gains.unsqueeze(1)).square()
            loss_glitch = (((u_prob * (1.0 - u_prob)) @ w_eff_sq.T) * axis_w).mean()
            loss_bce = F.binary_cross_entropy(u_prob.clamp(1e-5, 1.0 - 1e-5), u_tgt)
            loss_no_back = F.relu(-h_ste[:, 0]).square().mean() + F.relu(-h_soft[:, 0]).square().mean()
            loss = 4.5 * loss_ste + 1.5 * loss_soft + 0.16 * loss_glitch + 0.12 * loss_bce + 2.0 * loss_no_back

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            if dev.type == 'cuda' and float(a.gentle_pause_ms) > 0.0:
                torch.cuda.synchronize()
                time.sleep(float(a.gentle_pause_ms) * 1e-3)

            if step == 1 or step % 100 == 0 or step == a.steps:
                policy.eval()
                with torch.no_grad():
                    _, _, hv_ste = policy.forward_pre_tanh(
                        raw_dummy_va, vision_obs=vis_va, optogenetic_clamp=False, binary_ste=True, x_norm=raw_dummy_va,
                    )
                    u_val = policy._last_u_act
                    is_strict_bin = bool(torch.all((u_val == 0.0) | (u_val == 1.0)))
                    axis_mae = (hv_ste - h_va).abs().mean(dim=0).cpu().numpy().tolist()
                    mean_mae = float(np.mean(axis_mae))
                    w_mae = float(np.dot(axis_mae, [1.0, 1.2, 4.0, 2.8]) / 9.0)
                row = dict(
                    step=step,
                    loss=round(float(loss.detach()), 5),
                    val_hub_mae=round(mean_mae, 4),
                    val_weighted_mae=round(w_mae, 4),
                    axis_mae=[round(float(x), 4) for x in axis_mae],
                    strict_binary=is_strict_bin,
                    wall=round(time.monotonic() - started, 1),
                )
                log.write(json.dumps(row) + '\n'); log.flush()
                print(json.dumps(row), flush=True)
                if is_strict_bin and w_mae < best_w_mae:
                    best_w_mae = w_mae
                    best_val_mae = mean_mae
                    save_flywire_dac_checkpoint(
                        policy, best_path, phase='vision_s5p2', iteration=step, steps=step * a.batch,
                        extra=dict(val_hub_mae=mean_mae, val_weighted_mae=w_mae, val_axis_mae=axis_mae),
                    )
        log.close()
        if a.train_only:
            print(f'[Phase 2a Train Only Complete] best_val_mae={best_val_mae:.4f} -> {best_path}', flush=True)
            return

    # Load best checkpoint onto CPU sparse mode for exact closed-loop native MuJoCo verification
    pol_cpu = load_flywire_dac_policy(best_path, arithmetic='sparse').eval()
    norm_res = eval_closed_loop_vision_scenarios(
        pol_cpu,
        init_states_npz=a.init_states_npz,
        cases_json=a.cases,
        selection_report=a.selection_report,
        silence_hubs=False,
        include_roll=bool(a.include_roll),
        symmetric_stand=False,
        arena_model=bool(a.arena_model),
        recoverable_falls=bool(a.recoverable_falls),
    )
    sil_res = eval_closed_loop_vision_scenarios(
        pol_cpu,
        init_states_npz=a.init_states_npz,
        cases_json=a.cases,
        selection_report=a.selection_report,
        silence_hubs=True,
        include_roll=bool(a.include_roll),
        symmetric_stand=False,
        arena_model=bool(a.arena_model),
        recoverable_falls=bool(a.recoverable_falls),
    )
    eval_report = dict(
        ckpt=str(best_path),
        phase2a_val_hub_mae=round(best_val_mae, 4),
        normal_autonomous_vision=norm_res,
        silence_hubs_ablation=sil_res,
    )
    (a.out / 'eval_vision_s5p2.json').write_text(json.dumps(eval_report, indent=2) + '\n')
    print(f'[Phase 2 Closed-Loop Summary] val_mae={best_val_mae:.4f}', flush=True)
    for slug in norm_res:
        print(f'  {slug:28s}: normal={norm_res[slug]} | silenced={sil_res[slug]}', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dac-ckpt', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3.0e-3)
    p.add_argument('--train-samples', type=int, default=240_000)
    p.add_argument('--val-samples', type=int, default=16_384)
    p.add_argument('--seed', type=int, default=20261218)
    p.add_argument('--init-states-npz', type=Path, default=DEFAULT_INIT_STATES_NPZ)
    p.add_argument('--cases', type=Path, default=ROOT / 'artifacts/verification/common-native-review-v2-20261127/cases.json')
    p.add_argument('--selection-report', type=Path, default=DEFAULT_SELECTION_REPORT)
    p.add_argument('--include-roll', action='store_true')
    p.add_argument('--arena-model', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--recoverable-falls', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--gentle-pause-ms', type=float, default=0.0)
    p.add_argument('--vision-hidden', type=int, default=0)
    p.add_argument('--train-only', action='store_true')
    p.add_argument('--eval-only', action='store_true')
    return p.parse_args()


def main():
    a = parse_args()
    _train_vision_main(a)


if __name__ == '__main__':
    main()
