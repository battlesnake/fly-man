"""Real-time 50 Hz interactive MuJoCo + FlyWire Binary-DAC server for browser play.

Drives real `MS-Human-700` (700 muscles, 81 human bodies) via the live `FlyWireDACPolicy`
binary optogenetic triggers `U in {0, 1}^24` (either Human WASD/Shift/Ctrl/Space/Q/E or
Autonomous FlyWire Vision `S -> L_pre -> U`), plus live mouse-aimed Flyswatter strikes,
landmines, `"300"` bottomless well pits, and interactive Sarlacc pits with 2.5 s swallow!

Serves static UI on HTTP port 8766 and streams 50 Hz binary poses over WebSocket port 8767.
"""
from __future__ import annotations

import argparse
import asyncio
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import mujoco
import numpy as np
import torch
import websockets

from human_fly.arena_rollout import WALL_MINE_BODY_NAMES
from human_fly.axis_symmetry import build_symmetric_stand_qpos, pelvis_heading_cs
from human_fly.flywire_dac_policy import load_flywire_dac_policy
from human_fly.flywire_dac_vision import VISION_SCENARIO_SPECS, eval_vision_scenario_step
from human_fly.runtime import ROOT
from human_fly.terrain_arena import (
    ARENA_BODY,
    EXTRA_SENSORY_DIM,
    EXTRA_SENSORY_DIM_S13,
    ROLLER_RADIUS,
    CentralComplexHazardMemory,
    LandmineController,
    SarlaccController,
    StanceSupportTracker,
    SurfacePatchController,
    apply_arena_layout,
    compute_hazard_gaze_cue,
    get_leg_actuator_indices,
    get_loose_rock_body_ids,
    read_loose_poses,
    read_roller_poses,
    sample_lookdown_heightmap_cpu,
    sample_tactile_and_golgi_cpu,
    set_floor_collision_enabled,
    transform_layout_to_world,
)
from human_fly.three_export import geometry
from scripts.build_bal4_viewer import raw_input
from scripts.build_flywire_s4_viewer import DEFAULT_INIT_STATES_NPZ, InitStateReviewWorld

DEFAULT_PLAY_CKPT = Path('/home/mark/tmp/human-fly/agy/s14_v2/s14_winner/vision-s5p2-best.pt')
DEFAULT_CASES_JSON = ROOT / 'artifacts/verification/common-native-review-v2-20261127/cases.json'
WEB_PLAY_DIR = ROOT / 'web/play'

PLAY_ARENAS: list[dict[str, Any]] = [
    dict(id='flat', label='1 · Flat Sandbox (WASD + Swatter)', scenario=None),
    dict(id='vis-14-bottomless-pit-ledge', label='2 · [P1] "300" Bottomless Well Pits', scenario='vis-14-bottomless-pit-ledge'),
    dict(id='vis-15-sarlacc-pit-gauntlet', label='3 · [P2] Sarlacc Pit Arena', scenario='vis-15-sarlacc-pit-gauntlet'),
    dict(id='vis-16-wallmine-maze-sprint', label='4 · [P3] Wall-Mine S-Maze', scenario='vis-16-wallmine-maze-sprint'),
    dict(id='vis-17-ultimate-kitchen-sink-gauntlet', label='5 · [P4] Ultimate Kitchen-Sink Gauntlet', scenario='vis-17-ultimate-kitchen-sink-gauntlet'),
    dict(id='vis-18-hazard-combos-gauntlet', label='6 · [P5] Devious Hazard Combos', scenario='vis-18-hazard-combos-gauntlet'),
    dict(id='vis-19-multipath-labyrinth-60s', label='7 · [G4] 60s Multi-Path Labyrinth', scenario='vis-19-multipath-labyrinth-60s'),
    dict(id='dac-09-double-bar-roll', label='8 · [D4] Double-Bar Dive-Roll Gate', scenario='vis-10-corridor-double-bar-roll'),
    dict(
        id='ice-sand-playground',
        label='9 · Ice, Thin Ice, Sand & Quicksand + Full-Body Mines',
        scenario='__custom_ice_sand__',
    ),
]

ICE_SAND_PLAYGROUND_SPEC: dict[str, Any] = dict(
    slug='ice-sand-playground',
    short_id='S9',
    waypoints=[(3.5, 0.0), (8.0, 0.0), (13.0, 0.0), (18.0, 0.0)],
    pace_mode=0.95,
    low_bars=[],
    pillars=[],
    walls=[],
    ramps=[],
    steps=[],
    debris=[],
    rocks=[],
    loose_rocks=[],
    banana_peels=[],
    rollers=[],
    pits=[],
    sarlaccs=[],
    landmines=[
        dict(x=1.9, y=0.65, radius=0.16, avoid=True),
        dict(x=5.6, y=-0.75, radius=0.16, avoid=True),
    ],
    surface_patches=[
        dict(x=3.2, y=0.0, size_x=2.6, size_y=2.6, kind='thick_ice'),
        dict(x=7.2, y=0.0, size_x=2.6, size_y=2.6, kind='thin_ice', crack_threshold=0.55),
        dict(x=11.4, y=0.0, size_x=2.8, size_y=2.6, kind='sand'),
        dict(x=15.8, y=0.0, size_x=2.8, size_y=2.6, kind='quicksand'),
    ],
    pulses=[],
)


class LiveFlyManSession:
    """Single live 50 Hz MuJoCo + FlyWire Binary-DAC interactive simulation instance."""

    def __init__(self, ckpt_path: Path, *, init_states_npz: Path = DEFAULT_INIT_STATES_NPZ, cases_json: Path = DEFAULT_CASES_JSON):
        torch.set_num_threads(1)
        self.ckpt_path = Path(ckpt_path)
        self.policy = load_flywire_dac_policy(self.ckpt_path, arithmetic='sparse').eval()
        self.world = InitStateReviewWorld(init_states_npz, model_path=ARENA_BODY)
        self.m = self.world.model
        self.d = self.world.data
        cases = json.loads(cases_json.read_text())['cases']
        self.calm_case = next(c for c in cases if c['id'] == 'calm-000')
        self.calm_case = dict(self.calm_case, pulses=[])

        self.floor_z = float(self.m.geom_pos[self.m.geom('floor').id, 2])
        self.pelvis_id = int(self.m.body('pelvis').id)
        self.head_id = int(self.m.body('head_neck').id)
        self.thor_id = int(self.m.body('thoracic1').id)
        self.neck_fe_qadr = int(self.m.jnt_qposadr[self.m.joint('T1_head_neck_FE').id])
        self.foot_bids = [int(self.m.body(k).id) for k in ('calcn_r', 'toes_r', 'calcn_l', 'toes_l')]
        self.hand_bids = [int(self.m.body(k).id) for k in ('hand_r', 'hand_l')]
        self.wall_mine_bids = [
            int(self.m.body(k).id)
            for k in WALL_MINE_BODY_NAMES
            if mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, k) >= 0
        ]
        self.leg_r_idx, self.leg_l_idx = get_leg_actuator_indices(self.m)
        self.stand_q, self.stand_v = build_symmetric_stand_qpos(self.m, floor_z=self.floor_z)

        # Export exact 81-body Three.js geometry ONCE
        self.n_human_bodies = next(
            (i for i in range(1, int(self.m.nbody)) if str(mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith('arena_')),
            int(self.m.nbody),
        )
        scene = mujoco.MjvScene(self.m, maxgeom=10_000)
        mujoco.mjv_updateScene(self.m, self.d, mujoco.MjvOption(), None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL, scene)
        geo = geometry(self.m, scene)
        geo['body_names'] = geo['body_names'][:self.n_human_bodies]
        geo['parents'] = geo['parents'][:self.n_human_bodies]
        geo['geoms'] = [g for g in geo['geoms'] if int(g['body']) < self.n_human_bodies]
        self.geometry_payload = geo

        self.arena_id = 'flat'
        self.control_mode = 'human'  # 'human' (WASD) or 'vision' (Autonomous FlyWire S->L_pre->U)
        self.paused = False
        self.keys: dict[str, bool] = {}
        self.roll_burst_ticks = 0
        self.swat_queue: list[dict[str, Any]] = []
        self.active_swat: dict[str, Any] | None = None

        self.layout_world: dict[str, Any] = {}
        self.scenario: dict[str, Any] | None = None
        self.roller_bids: list[int] = []
        self.loose_bids: list[int] = []
        self.mine_ctrl: LandmineController | None = None
        self.sarlacc_ctrl: SarlaccController | None = None
        self.surface_ctrl: SurfacePatchController | None = None
        self.support_tr = StanceSupportTracker(floor_z=self.floor_z)
        self.cx_mem = CentralComplexHazardMemory()
        self.prev_yaw: float | None = None
        self.mem_state: torch.Tensor | None = None
        self.origin_xy = np.zeros(2, dtype=np.float64)
        self.origin_ch = 1.0
        self.origin_sh = 0.0
        self.wp_idx = 0
        self.roll_state: dict[str, Any] = {}
        self.tick = 0
        self.dead = False
        self.dead_reason = ''
        self.last_cmd4 = [0.0, 0.0, 0.0, 0.0]
        self.last_u_bits = [0] * 24

        self.reset_arena('flat')

    def reset_arena(self, arena_id: str | None = None) -> dict[str, Any]:
        if arena_id is not None:
            self.arena_id = arena_id
        spec_entry = next((a for a in PLAY_ARENAS if a['id'] == self.arena_id), PLAY_ARENAS[0])
        sc_key = spec_entry['scenario']
        if sc_key == '__custom_ice_sand__':
            self.scenario = ICE_SAND_PLAYGROUND_SPEC
        else:
            self.scenario = VISION_SCENARIO_SPECS.get(sc_key) if sc_key else None

        set_floor_collision_enabled(self.m, True)
        self.world.set_case(self.calm_case)
        apply_arena_layout(self.m, self.d, {}, floor_z=self.floor_z)

        # Start from clean settled symmetric standing pose in Human mode, or 30-tick settled stride in Vision mode
        if self.control_mode == 'human' and self.scenario is None:
            self.d.qpos[:86] = self.stand_q[:86]
            self.d.qvel[:85] = self.stand_v[:85]
            self.d.act[:] = 0.05
            self.d.xfrc_applied[:] = 0.0
            mujoco.mj_forward(self.m, self.d)
            self.world.refresh()
            self.mem_state = None
        else:
            u_pre, _, _ = self.policy.codec.encode_cmd4(torch.tensor([[1.05, 0.0, 0.0, 0.0]], dtype=torch.float32))
            terr_z = torch.zeros((1, int(getattr(self.policy, 'terrain_dim', 0))), dtype=torch.float32)
            if terr_z.shape[1] >= EXTRA_SENSORY_DIM:
                terr_z[0, 24] = -0.05
            mem = None
            for _ in range(30):
                raw_p = raw_input(self.world)
                with torch.inference_mode():
                    act_p, mem = self.policy.step(
                        torch.from_numpy(raw_p)[None], mem, u_binary=u_pre,
                        terrain_obs=(terr_z if terr_z.shape[1] > 0 else None),
                        optogenetic_clamp=True,
                    )
                self.world.step(act_p[0].cpu().numpy())
            self.mem_state = mem

        raw0 = raw_input(self.world)
        ch0, sh0 = pelvis_heading_cs(torch.from_numpy(raw0).float())
        self.origin_xy = self.d.xpos[self.pelvis_id, :2].astype(np.float64).copy()
        self.origin_ch = float(ch0)
        self.origin_sh = float(sh0)

        if self.scenario is not None:
            self.layout_world = transform_layout_to_world(
                self.scenario, self.origin_xy, self.origin_ch, self.origin_sh, floor_z=self.floor_z,
            )
            self.roller_bids = apply_arena_layout(self.m, self.d, self.layout_world, floor_z=self.floor_z)
            self.loose_bids = get_loose_rock_body_ids(self.m, len(self.layout_world.get('loose_rocks', ())))
            self.mine_ctrl = LandmineController(self.layout_world.get('landmines', []), floor_z=self.floor_z) if self.layout_world.get('landmines') else None
            self.sarlacc_ctrl = SarlaccController(self.layout_world.get('sarlaccs', []), floor_z=self.floor_z, seed=int(time.time()) & 0xFFFF) if self.layout_world.get('sarlaccs') else None
            self.surface_ctrl = SurfacePatchController(self.layout_world.get('surface_patches', []), floor_z=self.floor_z) if self.layout_world.get('surface_patches') else None
            self.world.refresh()
        else:
            self.layout_world = {}
            self.roller_bids = []
            self.loose_bids = []
            self.mine_ctrl = None
            self.sarlacc_ctrl = None
            self.surface_ctrl = None

        self.support_tr.reset(init_z=self.floor_z)
        self.cx_mem.reset()
        self.prev_yaw = None
        self.wp_idx = 0
        self.roll_state = {}
        self.roll_burst_ticks = 0
        self.active_swat = None
        self.swat_queue.clear()
        self.tick = 0
        self.dead = False
        self.dead_reason = ''
        return self.arena_init_message()

    def arena_init_message(self) -> dict[str, Any]:
        return dict(
            type='arena',
            arena_id=self.arena_id,
            arenas=[dict(id=a['id'], label=a['label']) for a in PLAY_ARENAS],
            control_mode=self.control_mode,
            pelvis=self.pelvis_id,
            obstacles=self.layout_world,
            n_bodies=self.n_human_bodies,
            n_rollers=len(self.roller_bids),
            n_loose=len(self.loose_bids),
        )

    def queue_swat(self, *, fx: float, fy: float, fz: float = 0.0, body: str = 'thoracic1', heavy: bool = False) -> None:
        mag = 330.0 if heavy else 210.0
        nrm = max(1e-4, math.hypot(fx, fy))
        ux, uy = fx / nrm, fy / nrm
        bid = self.head_id if body == 'head_neck' else self.thor_id
        self.swat_queue.append(dict(
            body_id=bid,
            force=np.array([mag * ux, mag * uy, float(fz)], dtype=np.float64),
            total_ticks=10 if heavy else 7,
            rem_ticks=10 if heavy else 7,
        ))

    def _human_cmd4(self) -> list[float]:
        k = self.keys
        w = bool(k.get('KeyW') or k.get('ArrowUp'))
        s = bool(k.get('KeyS') or k.get('ArrowDown'))
        a = bool(k.get('KeyA') or k.get('ArrowLeft'))
        d = bool(k.get('KeyD') or k.get('ArrowRight'))
        q = bool(k.get('KeyQ'))
        e = bool(k.get('KeyE'))
        shift = bool(k.get('ShiftLeft') or k.get('ShiftRight'))
        ctrl = bool(k.get('ControlLeft') or k.get('ControlRight') or k.get('KeyC'))
        step_hi = bool(k.get('KeyV'))

        if self.roll_burst_ticks > 0:
            self.roll_burst_ticks -= 1
            return [1.80, 0.0, 0.0, -0.23]

        vf = 0.0
        if w and not s:
            vf = 1.80 if shift else 1.05
        elif s and not w:
            vf = -0.25
        vl = (0.68 if q else 0.0) - (0.68 if e else 0.0)
        yr = (0.82 if a else 0.0) - (0.82 if d else 0.0)
        if abs(yr) > 0.1 and abs(vf) < 0.15 and abs(vl) < 0.15:
            vf = 0.60  # gentle forward pivot when turning in place
        hc = -0.16 if ctrl else (0.054 if step_hi else 0.0)
        if hc < -0.10:
            vf = min(vf, 0.72)
        return [vf, vl, yr, hc]

    def step_once(self) -> tuple[bytes, dict[str, Any]]:
        t0 = time.perf_counter()
        raw = raw_input(self.world)
        f_z4 = [float(self.d.xpos[b, 2]) for b in self.foot_bids]
        sup_z = self.support_tr.update(float(self.d.xpos[self.pelvis_id, 2]), f_z4, floor_z=self.floor_z)
        raw_adj = raw.copy()
        raw_adj[0] = raw_adj[0] - (sup_z - self.floor_z)

        pel_xy = self.d.xpos[self.pelvis_id, :2].astype(np.float64)
        ch_t, sh_t = pelvis_heading_cs(torch.from_numpy(raw).float())
        c_h, s_h = float(ch_t), float(sh_t)

        # Build 48-D egocentric terrain/gaze/tactile/CX-memory sensory vector
        live_rollers_xyz = [
            (
                float(self.d.xpos[bid, 0]),
                float(self.d.xpos[bid, 1]),
                float(self.d.xpos[bid, 2]) + ROLLER_RADIUS,
                math.atan2(
                    2.0 * (float(self.d.xquat[bid, 0]) * float(self.d.xquat[bid, 3]) + float(self.d.xquat[bid, 1]) * float(self.d.xquat[bid, 2])),
                    1.0 - 2.0 * (float(self.d.xquat[bid, 2]) ** 2 + float(self.d.xquat[bid, 3]) ** 2),
                ),
            )
            for bid in self.roller_bids
        ]
        live_loose_xyz = [(float(self.d.xpos[bid, 0]), float(self.d.xpos[bid, 1]), float(self.d.xpos[bid, 2]) + 0.04) for bid in self.loose_bids]
        t24 = sample_lookdown_heightmap_cpu(
            self.layout_world, pel_xy, c_h, s_h, sup_z,
            head_pitch_rad=float(self.d.qpos[self.neck_fe_qadr]),
            floor_z=self.floor_z,
            live_rollers_xy=live_rollers_xyz,
            live_loose_xy=live_loose_xyz,
        )
        tac16 = sample_tactile_and_golgi_cpu(
            self.m, self.d, c_h, s_h, self.foot_bids, self.hand_bids,
            leg_r_act_idx=self.leg_r_idx, leg_l_act_idx=self.leg_l_idx,
        )
        cur_yaw = math.atan2(s_h, c_h)
        dyaw = 0.0 if self.prev_yaw is None else math.atan2(math.sin(cur_yaw - self.prev_yaw), math.cos(cur_yaw - self.prev_yaw))
        self.prev_yaw = cur_yaw
        mem4 = self.cx_mem.step(t24, tac16, dyaw=dyaw)

        is_fallen_now = bool((float(self.d.xpos[self.pelvis_id, 2]) - sup_z) < 0.50 or float(self.d.xmat[self.pelvis_id, 7]) < 0.65)
        use_vision = (self.control_mode == 'vision' and self.scenario is not None)
        if use_vision:
            live_rollers_xy = [(r[0], r[1]) for r in live_rollers_xyz]
            vis_128, cmd4_oracle, info, self.wp_idx = eval_vision_scenario_step(
                self.scenario,
                pelvis_xy=pel_xy, c_h=c_h, s_h=s_h,
                origin_xy=self.origin_xy, origin_ch=self.origin_ch, origin_sh=self.origin_sh,
                wp_idx=self.wp_idx, support_z_rel=(sup_z - self.floor_z),
                live_rollers_xy=live_rollers_xy, sim_tick=self.tick,
                is_fallen=is_fallen_now, roll_state=self.roll_state,
            )
            gaze_cue = info['gaze_cue']
            self.last_cmd4 = [round(float(v), 2) for v in cmd4_oracle[0].tolist()]
            terr_in = torch.from_numpy(np.concatenate((t24, gaze_cue, tac16, mem4), axis=0))[None]
            with torch.inference_mode():
                act, self.mem_state = self.policy.step(
                    torch.from_numpy(raw_adj)[None], self.mem_state,
                    vision_obs=vis_128, terrain_obs=terr_in,
                    optogenetic_clamp=False, binary_ste=True,
                )
                u_bin = self.policy._last_u_act[0].cpu().numpy()
        else:
            cmd4 = self._human_cmd4()
            self.last_cmd4 = [round(v, 2) for v in cmd4]
            haz_alert = 1.0 if float(np.max(np.abs(t24))) > 0.03 else 0.0
            gaze_cue = compute_hazard_gaze_cue(
                target_dx=1.2, target_dy=0.0, target_z_rel=(-0.45 if haz_alert > 0.5 else -0.05),
                hazard_alert=haz_alert, is_roll_or_down=bool(is_fallen_now or cmd4[3] < -0.20),
            )
            terr_in = torch.from_numpy(np.concatenate((t24, gaze_cue, tac16, mem4), axis=0))[None]
            u_bin_t, _, _ = self.policy.codec.encode_cmd4(torch.tensor([cmd4], dtype=torch.float32))
            with torch.inference_mode():
                act, self.mem_state = self.policy.step(
                    torch.from_numpy(raw_adj)[None], self.mem_state,
                    u_binary=u_bin_t, terrain_obs=terr_in,
                    optogenetic_clamp=True,
                )
                u_bin = u_bin_t[0].cpu().numpy()

        self.last_u_bits = [int(round(float(v))) for v in u_bin.tolist()]

        # External physics forces: landmines, Sarlacc (incl. 2.5 s cinematic swallow!), and live user Flyswatter!
        t_s = round(self.tick * 0.02, 4)
        foot_xyz = self.d.xpos[self.foot_bids].copy()
        tot_pf = None
        extra_bf: list[tuple[int, np.ndarray]] = []

        if self.mine_ctrl is not None:
            wall_xyz = self.d.xpos[self.wall_mine_bids].copy()
            bp, bbid, bff = self.mine_ctrl.step_multibody(
                sim_time=t_s, foot_positions=foot_xyz, pelvis_xy=pel_xy,
                foot_body_ids=self.foot_bids, extra_body_positions=wall_xyz, extra_body_ids=self.wall_mine_bids,
            )
            if bp is not None:
                tot_pf = bp
            if bbid is not None and bff is not None:
                extra_bf.append((bbid, bff))

        if self.sarlacc_ctrl is not None:
            sp, sbid, sbf = self.sarlacc_ctrl.step(
                sim_time=t_s, pelvis_xyz=self.d.xpos[self.pelvis_id].copy(),
                foot_positions=foot_xyz, foot_body_ids=self.foot_bids,
            )
            if self.sarlacc_ctrl.swallowing:
                set_floor_collision_enabled(self.m, False)
            if sp is not None:
                tot_pf = sp if tot_pf is None else (tot_pf + sp)
            if sbid is not None and sbf is not None:
                extra_bf.append((sbid, sbf))

        if self.surface_ctrl is not None:
            spf, s_bfs, want_cut = self.surface_ctrl.step(
                sim_time=t_s,
                pelvis_xyz=self.d.xpos[self.pelvis_id].copy(),
                pelvis_vel=self.d.qvel[:3].copy(),
                foot_positions=foot_xyz,
                foot_body_ids=self.foot_bids,
            )
            if not self.layout_world.get('pits') and not (self.sarlacc_ctrl and self.sarlacc_ctrl.swallowing):
                set_floor_collision_enabled(self.m, not want_cut)
            if spf is not None:
                tot_pf = spf if tot_pf is None else (tot_pf + spf)
            if s_bfs:
                extra_bf.extend(s_bfs)

        swat_info = None
        if self.active_swat is None and self.swat_queue:
            self.active_swat = self.swat_queue.pop(0)
        if self.active_swat is not None:
            sw = self.active_swat
            extra_bf.append((sw['body_id'], sw['force']))
            bpos = self.d.xpos[sw['body_id']].tolist()
            swat_info = dict(
                pos=bpos,
                force=sw['force'].tolist(),
                u=1.0 - (sw['rem_ticks'] / max(1, sw['total_ticks'])),
            )
            sw['rem_ticks'] -= 1
            if sw['rem_ticks'] <= 0:
                self.active_swat = None

        self.world.step(act[0].cpu().numpy().copy(), extra_pelvis_force=tot_pf, extra_body_forces=(extra_bf or None))
        self.tick += 1

        pz_now = float(self.d.xpos[self.pelvis_id, 2])
        if self.layout_world.get('pits') and pz_now < self.floor_z - 2.6:
            self.dead = True
            self.dead_reason = 'Fell into the "300" Bottomless Well! Press R to respawn.'
        elif self.sarlacc_ctrl is not None and self.sarlacc_ctrl.swallow_done:
            self.dead = True
            self.dead_reason = 'Devoured by the Sarlacc! Press R to respawn.'
        elif self.surface_ctrl is not None and self.surface_ctrl.quicksand_swallowed:
            self.dead = True
            self.dead_reason = 'Swallowed by Quicksand! Press R to respawn.'

        # Pack compact binary body poses: [u32 magic, f32 time, u16 n_bodies, u16 n_rollers, u16 n_loose, u16 flags] + floats
        n_b = self.n_human_bodies
        n_r = len(self.roller_bids)
        n_l = len(self.loose_bids)
        b_arr = np.empty((n_b, 7), dtype=np.float32)
        b_arr[:, :3] = self.d.xpos[:n_b]
        b_arr[:, 3:] = self.d.xquat[:n_b]
        chunks = [struct.pack('<IfHHHH', 0x464C5931, float(self.tick * 0.02), n_b, n_r, n_l, 0), b_arr.tobytes()]
        if n_r:
            chunks.append(np.asarray(read_roller_poses(self.d, self.roller_bids), dtype=np.float32).tobytes())
        if n_l:
            chunks.append(np.asarray(read_loose_poses(self.d, self.loose_bids), dtype=np.float32).tobytes())

        vxy = float(math.hypot(float(self.d.qvel[0]), float(self.d.qvel[1])))
        tick_ms = (time.perf_counter() - t0) * 1000.0
        mines_t = [lm.get('triggered_time') for lm in self.layout_world.get('landmines', [])]
        sarlacc_hud = [
            dict(
                grab=sl['grab_events'][-1] if sl.get('grab_events') else None,
                swallow=sl.get('swallow_event'),
            )
            for sl in self.layout_world.get('sarlaccs', [])
        ]
        surface_hud = [
            dict(
                kind=sp.get('kind'),
                stress=round(float(sp.get('stress', 0.0)), 3),
                broken_time=sp.get('broken_time'),
                sink_depth=round(float(sp.get('sink_depth', 0.0)), 3),
            )
            for sp in self.layout_world.get('surface_patches', [])
        ]
        hud = dict(
            type='hud',
            tick=self.tick,
            time=round(self.tick * 0.02, 2),
            tick_ms=round(tick_ms, 1),
            speed=round(vxy, 2),
            pelvis_z=round(pz_now, 2),
            upright=round(float(self.d.xmat[self.pelvis_id, 7]), 2),
            cmd4=self.last_cmd4,
            u_bits=self.last_u_bits,
            control_mode=self.control_mode,
            dead=self.dead,
            dead_reason=self.dead_reason,
            swat=swat_info,
            mines_t=mines_t,
            sarlaccs=sarlacc_hud,
            surfaces=surface_hud,
            active_surface=(self.surface_ctrl.active_patch_kind if self.surface_ctrl else ''),
        )
        return b''.join(chunks), hud


async def run_server(ckpt_path: Path, http_port: int, ws_port: int, host: str) -> None:
    print(f'[Live Fly-Man] Loading real MS-Human-700 + FlyWire Binary-DAC from {ckpt_path}...', flush=True)
    session = LiveFlyManSession(ckpt_path)
    print(
        f'[Live Fly-Man] Ready! 81 bodies, 700 muscles, {len(PLAY_ARENAS)} arenas.\n'
        f'  Open in browser: http://localhost:{http_port}/\n'
        f'  WebSocket stream: ws://localhost:{ws_port}',
        flush=True,
    )

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

    handler = partial(QuietHandler, directory=str(WEB_PLAY_DIR))
    httpd = ThreadingHTTPServer((host, http_port), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    clients: set = set()
    sim_lock = asyncio.Lock()

    async def ws_handler(ws):
        clients.add(ws)
        try:
            await ws.send(json.dumps(dict(type='init', geometry=session.geometry_payload, arena=session.arena_init_message())))
            async for msg in ws:
                if not isinstance(msg, str):
                    continue
                ev = json.loads(msg)
                kind = ev.get('type')
                async with sim_lock:
                    if kind == 'keys':
                        session.keys = dict(ev.get('keys') or {})
                    elif kind == 'dive_roll':
                        session.roll_burst_ticks = 48
                    elif kind == 'swat':
                        session.queue_swat(
                            fx=float(ev.get('fx', -1.0)),
                            fy=float(ev.get('fy', 0.0)),
                            fz=float(ev.get('fz', 0.0)),
                            body=str(ev.get('body', 'thoracic1')),
                            heavy=bool(ev.get('heavy', False)),
                        )
                    elif kind == 'mode':
                        m_new = 'vision' if ev.get('mode') == 'vision' else 'human'
                        session.control_mode = m_new
                        if m_new == 'vision' and session.scenario is None:
                            arena_msg = session.reset_arena('vis-17-ultimate-kitchen-sink-gauntlet')
                            await ws.send(json.dumps(arena_msg))
                        else:
                            await ws.send(json.dumps(dict(type='mode', control_mode=session.control_mode)))
                    elif kind == 'arena':
                        arena_msg = session.reset_arena(str(ev.get('arena_id', 'flat')))
                        for c in list(clients):
                            try:
                                await c.send(json.dumps(arena_msg))
                            except Exception:
                                pass
                    elif kind == 'reset':
                        arena_msg = session.reset_arena(session.arena_id)
                        for c in list(clients):
                            try:
                                await c.send(json.dumps(arena_msg))
                            except Exception:
                                pass
                    elif kind == 'pause':
                        session.paused = bool(ev.get('paused', False))
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            clients.discard(ws)

    async def sim_loop():
        dt = 0.02
        while True:
            t_start = time.perf_counter()
            if clients and not session.paused and not session.dead:
                async with sim_lock:
                    bin_frame, hud = session.step_once()
                hud_txt = json.dumps(hud)
                dead_c = []
                for c in list(clients):
                    try:
                        await c.send(bin_frame)
                        await c.send(hud_txt)
                    except Exception:
                        dead_c.append(c)
                for c in dead_c:
                    clients.discard(c)
            elapsed = time.perf_counter() - t_start
            await asyncio.sleep(max(0.001, dt - elapsed))

    async with websockets.serve(ws_handler, host, ws_port, max_size=16 * 1024 * 1024):
        await sim_loop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', type=Path, default=DEFAULT_PLAY_CKPT)
    ap.add_argument('--http-port', type=int, default=8766)
    ap.add_argument('--ws-port', type=int, default=8767)
    ap.add_argument('--host', default='0.0.0.0')
    args = ap.parse_args()
    asyncio.run(run_server(args.ckpt, args.http_port, args.ws_port, args.host))


if __name__ == '__main__':
    main()
