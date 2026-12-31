"""Unit tests for Stage 6 terrain/debris arena MuJoCo model and physical helpers."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from human_fly.free_mocap import BODY, PREPARED, physical_state
from human_fly.measurements import AlignedBalanceSampler
from human_fly.terrain_arena import (
    ARENA_BODY,
    DEFAULT_MS_HUMAN_XML,
    EXTRA_SENSORY_DIM,
    TERRAIN_SCAN_DIM,
    LandmineController,
    StanceSupportTracker,
    apply_arena_layout,
    build_or_load_arena_model,
    compute_hazard_gaze_cue,
    get_loose_rock_body_ids,
    local_ground_z,
    lookdown_fovea_clarity,
    read_loose_poses,
    read_roller_poses,
    sample_lookdown_heightmap_cpu,
    transform_layout_to_world,
)
from human_fly.warp_observations import physical_batch
import torch


class TestTerrainArena(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base_model = mujoco.MjModel.from_binary_path(str(BODY))
        cls.arena_model = build_or_load_arena_model(
            source_xml=DEFAULT_MS_HUMAN_XML, out_mjb=ARENA_BODY, force=(not ARENA_BODY.exists()),
        )
        cls.key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])

    def test_human_body_indices_and_observations_preserved(self) -> None:
        self.assertEqual(self.arena_model.nq, 163)
        self.assertEqual(self.arena_model.nv, 151)
        self.assertEqual(self.arena_model.nu, 700)
        for gid_name in ('getup_humerus_r', 'getup_humerus_l', 'getup_ulna_r', 'getup_ulna_l', 'getup_hand_r', 'getup_hand_l', 'getup_thorax'):
            gid = mujoco.mj_name2id(self.arena_model, mujoco.mjtObj.mjOBJ_GEOM, gid_name)
            self.assertGreaterEqual(gid, 0)
            self.assertEqual(int(self.arena_model.geom_contype[gid]), 2)
            self.assertEqual(int(self.arena_model.geom_conaffinity[gid]), 4)
        for i in range(self.base_model.nbody):
            self.assertEqual(self.base_model.body(i).name, self.arena_model.body(i).name)

        d = mujoco.MjData(self.arena_model)
        d.qpos[:86] = self.base_model.qpos0[:86]
        d.act[:] = 0.05
        mujoco.mj_forward(self.arena_model, d)
        obs_cpu = physical_state(self.arena_model, d, self.key_ids)
        self.assertEqual(obs_cpu.shape, (2289,))
        self.assertTrue(np.isfinite(obs_cpu).all())

        vals = {
            k: torch.from_numpy(getattr(d, k)[None].copy()).float()
            for k in ('qpos', 'qvel', 'act', 'xpos', 'xmat', 'actuator_length', 'actuator_velocity')
        }
        obs_batch = physical_batch(vals, self.key_ids, self.arena_model.body('pelvis').id)
        self.assertEqual(tuple(obs_batch.shape), (1, 2289))
        self.assertTrue(torch.allclose(obs_batch[0], torch.from_numpy(obs_cpu), atol=1e-4))

    def test_upper_body_collides_with_floor_without_leg_self_collision(self) -> None:
        d = mujoco.MjData(self.arena_model)
        d.qpos[:86] = self.base_model.qpos0[:86]
        # Lower body on its side/back so hand/forearm geoms touch floor cleanly
        d.qpos[2] = 0.05
        d.qpos[3:7] = [0.7071, 0.7071, 0.0, 0.0]
        mujoco.mj_forward(self.arena_model, d)
        hand_floor_hits = 0
        self_hits = 0
        for ci in range(int(d.ncon)):
            g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
            b1 = self.arena_model.body(self.arena_model.geom_bodyid[g1]).name
            b2 = self.arena_model.body(self.arena_model.geom_bodyid[g2]).name
            names = {b1, b2}
            if 'world' in names and ('hand_r' in names or 'hand_l' in names or 'ulna_r' in names or 'ulna_l' in names or 'thoracic6' in names):
                hand_floor_hits += 1
            if 'world' not in names and not b1.startswith('arena_') and not b2.startswith('arena_'):
                if 'hand_r' in names or 'hand_l' in names or 'thoracic6' in names:
                    self_hits += 1
        self.assertGreater(hand_floor_hits, 0)
        self.assertEqual(self_hits, 0)

    def test_steps_banana_roller_and_landmine_physics(self) -> None:
        d = mujoco.MjData(self.arena_model)
        d.qpos[:86] = self.base_model.qpos0[:86]
        floor_z = float(self.arena_model.geom_pos[self.arena_model.geom('floor').id, 2])
        layout = transform_layout_to_world(
            {
                'steps': [{'x': 2.0, 'y': 0.0, 'z_top': 0.12}],
                'banana_peels': [{'x': 1.0, 'y': 0.0}],
                'landmines': [{'x': 3.5, 'y': 0.0}],
                'rollers': [{'x': 5.0, 'y': 0.0}],
            },
            origin_xy=np.array([0.0, 0.0]),
            origin_ch=1.0,
            origin_sh=0.0,
            floor_z=floor_z,
        )
        roller_ids = apply_arena_layout(self.arena_model, d, layout, floor_z=floor_z)
        self.assertEqual(len(roller_ids), 1)
        self.assertAlmostEqual(local_ground_z(layout, 2.0, 0.0, floor_z=floor_z), floor_z + 0.12, places=4)
        self.assertAlmostEqual(local_ground_z(layout, 0.0, 0.0, floor_z=floor_z), floor_z, places=4)

        # Banana peel has ultra-low sliding friction (< 0.05)
        ban_gid = mujoco.mj_name2id(self.arena_model, mujoco.mjtObj.mjOBJ_GEOM, 'arena_banana_0_g')
        self.assertLess(float(self.arena_model.geom_friction[ban_gid, 0]), 0.05)

        # Roller moves in X under applied horizontal force over 0.20 s (100 substeps)
        poses0 = read_roller_poses(d, roller_ids)
        d.xfrc_applied[roller_ids[0], 0] = 25.0
        for _ in range(100):
            mujoco.mj_step(self.arena_model, d)
        poses1 = read_roller_poses(d, roller_ids)
        self.assertGreater(poses1[0] - poses0[0], 0.05)

        # Landmine detonates with upward + lateral blast when a foot touches within radius
        lc = LandmineController(layout['landmines'], floor_z=floor_z)
        blast = lc.step(
            sim_time=1.24,
            foot_positions=np.array([[3.52, 0.02, floor_z + 0.02]]),
            pelvis_xy=np.array([3.45, 0.0]),
        )
        self.assertIsNotNone(blast)
        self.assertGreater(float(blast[2]), 500.0)
        self.assertAlmostEqual(layout['landmines'][0]['triggered_time'], 1.24)

    def test_solid_pillar_double_bar_and_loose_rock_contacts(self) -> None:
        d = mujoco.MjData(self.arena_model)
        d.qpos[:86] = self.base_model.qpos0[:86]
        floor_z = float(self.arena_model.geom_pos[self.arena_model.geom('floor').id, 2])
        layout = transform_layout_to_world(
            {
                'pillars': [{'x': 0.0, 'y': 0.0, 'radius': 0.42}],
                'low_bars': [{'x': 2.0, 'y': 0.0, 'bar_bottom_z': 1.25, 'lower_bar_top_z': 0.32}],
                'rocks': [{'x': 3.5, 'y': 0.0, 'z_top': 0.11, 'roll': 0.10, 'pitch': -0.08}],
                'loose_rocks': [{'x': 5.0, 'y': 0.0}],
            },
            origin_xy=np.array([0.0, 0.0]),
            origin_ch=1.0,
            origin_sh=0.0,
            floor_z=floor_z,
        )
        apply_arena_layout(self.arena_model, d, layout, floor_z=floor_z)
        # Pelvis overlapped with pillar at (0,0) generates real MuJoCo contact
        hit_bodies = set()
        for ci in range(int(d.ncon)):
            g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
            hit_bodies.add(self.arena_model.body(self.arena_model.geom_bodyid[g1]).name)
            hit_bodies.add(self.arena_model.body(self.arena_model.geom_bodyid[g2]).name)
        self.assertIn('arena_pillar_0', hit_bodies)
        self.assertGreater(local_ground_z(layout, 3.5, 0.0, floor_z=floor_z), floor_z + 0.08)

        # Dynamic loose rock moves under horizontal kick
        loose_ids = get_loose_rock_body_ids(self.arena_model, 1)
        self.assertEqual(len(loose_ids), 1)
        lp0 = read_loose_poses(d, loose_ids)
        d.xfrc_applied[loose_ids[0], 0] = 28.0
        for _ in range(80):
            mujoco.mj_step(self.arena_model, d)
        lp1 = read_loose_poses(d, loose_ids)
        self.assertGreater(lp1[0] - lp0[0], 0.04)

    def test_arena_sampler_emits_strict_json(self) -> None:
        d = mujoco.MjData(self.arena_model)
        d.qpos[:86] = self.base_model.qpos0[:86]
        floor_z = float(self.arena_model.geom_pos[self.arena_model.geom('floor').id, 2])
        layout = transform_layout_to_world(
            {
                'steps': [{'x': 2.0, 'y': 0.0, 'z_top': 0.12}],
                'banana_peels': [{'x': 1.0, 'y': 0.0}],
                'landmines': [{'x': 3.5, 'y': 0.0}],
                'rollers': [{'x': 5.0, 'y': 0.0}],
            },
            origin_xy=np.array([0.0, 0.0]),
            origin_ch=1.0,
            origin_sh=0.0,
            floor_z=floor_z,
        )
        apply_arena_layout(self.arena_model, d, layout, floor_z=floor_z)
        mujoco.mj_forward(self.arena_model, d)
        sampler = AlignedBalanceSampler(
            SimpleNamespace(model=self.arena_model, data=d, pelvis_id=self.arena_model.body('pelvis').id),
        )
        sample = sampler.sample(desired_velocity=(1.0, 0.0), include_contacts=True)
        serialized = json.dumps(sample, allow_nan=False)
        self.assertGreater(len(serialized), 100)

    def test_stance_support_tracker_flat_and_stairs(self) -> None:
        # Scalar CPU mode: flat ground stays identically floor_z
        tr_cpu = StanceSupportTracker(floor_z=0.0)
        for _ in range(10):
            sz = tr_cpu.update(pelvis_z=0.92, foot_z4=[0.014, 0.018, 0.10, 0.12], foot_vz4=[0.01, 0.01, 0.5, 0.5])
            self.assertEqual(sz, 0.0)
        # Stepping up onto an 8 cm and 16 cm stair converges smoothly
        for _ in range(15):
            sz8 = tr_cpu.update(pelvis_z=1.00, foot_z4=[0.10, 0.10, 0.02, 0.02], foot_vz4=[0.02, 0.02, 0.6, 0.6])
        self.assertAlmostEqual(sz8, 0.08, delta=0.005)
        for _ in range(15):
            sz16 = tr_cpu.update(pelvis_z=1.08, foot_z4=[0.18, 0.18, 0.10, 0.10], foot_vz4=[0.01, 0.01, 0.6, 0.6])
        self.assertAlmostEqual(sz16, 0.16, delta=0.005)
        for _ in range(15):
            sz38 = tr_cpu.update(pelvis_z=1.30, foot_z4=[0.40, 0.40, 0.30, 0.30], foot_vz4=[0.01, 0.01, 0.6, 0.6])
        self.assertAlmostEqual(sz38, 0.38, delta=0.005)
        # Stepping back down onto flat floor restores exact floor_z=0.0
        for _ in range(5):
            sz0 = tr_cpu.update(pelvis_z=0.92, foot_z4=[0.015, 0.019, 0.20, 0.22], foot_vz4=[0.0, 0.0, -0.5, -0.5])
        self.assertEqual(sz0, 0.0)

        # Batched PyTorch mode
        tr_gpu = StanceSupportTracker(nworld=2, floor_z=0.0, device=torch.device('cpu'))
        pz = torch.tensor([0.92, 1.00])
        fz4 = torch.tensor([[0.015, 0.020, 0.12, 0.15], [0.10, 0.10, 0.20, 0.22]])
        vz4 = torch.tensor([[0.0, 0.0, 0.4, 0.4], [0.0, 0.0, 0.4, 0.4]])
        for _ in range(15):
            out = tr_gpu.update(pz, fz4, vz4)
        self.assertEqual(float(out[0]), 0.0)
        self.assertAlmostEqual(float(out[1]), 0.08, delta=0.005)
        tr_gpu.reset(torch.tensor([1]))
        self.assertEqual(float(tr_gpu.support_z[1]), 0.0)

    def test_foveated_lookdown_heightmap_and_hazard_gaze_cue(self) -> None:
        # Pitching neck down (T1_head_neck_FE < 0) sharpens look-down fovea clarity to 1.0 vs ~0.26 level
        c_down = lookdown_fovea_clarity(-0.35)
        c_level = lookdown_fovea_clarity(0.0)
        self.assertAlmostEqual(c_down, 1.0, places=4)
        self.assertLess(c_level, 0.35)
        self.assertGreater(c_down, 2.5 * c_level)

        layout = transform_layout_to_world(
            {
                'steps': [{'x': 0.90, 'y': 0.0, 'z_top': 0.18, 'size_x': 0.80, 'size_y': 2.0}],
                'rocks': [{'x': 1.60, 'y': 0.30, 'z_top': 0.10}],
            },
            origin_xy=np.array([0.0, 0.0]), origin_ch=1.0, origin_sh=0.0, floor_z=0.0,
        )
        hm_down = sample_lookdown_heightmap_cpu(layout, (0.0, 0.0), 1.0, 0.0, 0.0, head_pitch_rad=-0.35)
        hm_level = sample_lookdown_heightmap_cpu(layout, (0.0, 0.0), 1.0, 0.0, 0.0, head_pitch_rad=0.0)
        self.assertEqual(hm_down.shape, (TERRAIN_SCAN_DIM,))
        self.assertAlmostEqual(float(hm_down.max()), 0.18, delta=0.01)
        self.assertLess(float(hm_level.max()), 0.07)

        g_haz = compute_hazard_gaze_cue(target_dx=1.2, target_dy=0.35, target_z_rel=-0.75, hazard_alert=1.0)
        self.assertEqual(g_haz.shape, (EXTRA_SENSORY_DIM - TERRAIN_SCAN_DIM,))
        self.assertLess(float(g_haz[0]), -0.35)  # pitches head down
        self.assertGreater(float(g_haz[1]), 0.15)  # turns head left toward +Y hazard
        g_roll = compute_hazard_gaze_cue(target_dx=1.2, target_dy=0.35, hazard_alert=1.0, is_roll_or_down=True)
        self.assertAlmostEqual(float(g_roll[0]), -0.40, places=4)
        self.assertEqual(float(g_roll[1]), 0.0)

    def test_stage12_walls_curved_ramps_and_foot_blasting_landmine(self) -> None:
        from human_fly.flywire_dac_vision import VISION_SCENARIO_SPECS, eval_vision_scenario_step

        d = mujoco.MjData(self.arena_model)
        d.qpos[:86] = self.base_model.qpos0[:86]
        floor_z = float(self.arena_model.geom_pos[self.arena_model.geom('floor').id, 2])
        # Curved hills ramp elevation & look-down heightmap
        sc_hills = VISION_SCENARIO_SPECS['vis-11-curved-hills']
        lw_hills = transform_layout_to_world(sc_hills, np.array([0.0, 0.0]), 1.0, 0.0, floor_z=floor_z)
        apply_arena_layout(self.arena_model, d, lw_hills, floor_z=floor_z)
        self.assertGreater(local_ground_z(lw_hills, 5.2, 0.0, floor_z=floor_z), floor_z + 0.25)
        hm_hill = sample_lookdown_heightmap_cpu(lw_hills, (3.8, 0.0), 1.0, 0.0, floor_z, head_pitch_rad=-0.35)
        self.assertGreater(float(hm_hill.max()), 0.20)

        # Solid-walled unavoidable hazard chute triggers high step-over without sideways strafe
        sc_b3 = VISION_SCENARIO_SPECS['vis-06b-corridor-debris']
        self.assertGreaterEqual(len(sc_b3['walls']), 4)
        _, cmd_b3, info_b3, _ = eval_vision_scenario_step(
            sc_b3, pelvis_xy=np.array([6.0, 0.0]), c_h=1.0, s_h=0.0,
            origin_xy=np.array([0.0, 0.0]), origin_ch=1.0, origin_sh=0.0, wp_idx=1,
        )
        self.assertGreater(float(cmd_b3[0, 3]), 0.03)
        self.assertLess(abs(float(cmd_b3[0, 1])), 0.05)

        # Rough rock field has 2 armed landmines and LandmineController blasts foot + pelvis
        sc_c1 = VISION_SCENARIO_SPECS['vis-08-rough-rock-field']
        self.assertEqual(len(sc_c1['landmines']), 2)
        lc = LandmineController([{'x': 5.2, 'y': 0.12, 'radius': 0.15, 'triggered_time': None}], floor_z=floor_z)
        pf, fbid, ff = lc.step_multibody(
            sim_time=2.5,
            foot_positions=np.array([[5.21, 0.11, floor_z + 0.02], [4.8, -0.2, floor_z + 0.02]]),
            pelvis_xy=np.array([5.0, 0.10]),
            foot_body_ids=[11, 12],
        )
        self.assertEqual(fbid, 11)
        self.assertGreater(float(ff[2]), 800.0)
        self.assertGreater(float(pf[2]), 450.0)

        # Non-linear gauntlets exist with short IDs
        self.assertEqual(VISION_SCENARIO_SPECS['vis-12-turn-gauntlet']['short_id'], 'G2')
        self.assertEqual(VISION_SCENARIO_SPECS['vis-13-scurve-marathon']['short_id'], 'G3')

    def test_stage13_yaw_invariance_tactile_wall_mines_pits_and_sarlacc(self) -> None:
        import math
        import torch
        from human_fly.flywire_dac_policy import to_yaw_invariant_raw
        from human_fly.flywire_dac_vision import VISION_SCENARIO_SPECS
        from human_fly.terrain_arena import (
            CentralComplexHazardMemory,
            SarlaccController,
            get_leg_actuator_indices,
            sample_tactile_and_golgi_cpu,
        )

        # 1. Exact 360-degree yaw invariance of proprioception transform
        raw0 = torch.randn((4, 2304), dtype=torch.float32)
        raw0[:, 1], raw0[:, 3], raw0[:, 2], raw0[:, 4] = 0.92, 0.18, -0.17, 0.94
        inv0 = to_yaw_invariant_raw(raw0)
        for theta in (0.7, 1.5708, -2.35, math.pi):
            c, s = math.cos(theta), math.sin(theta)
            rot = raw0.clone()
            rot[:, 1] = c * raw0[:, 1] - s * raw0[:, 3]
            rot[:, 3] = s * raw0[:, 1] + c * raw0[:, 3]
            rot[:, 2] = c * raw0[:, 2] - s * raw0[:, 4]
            rot[:, 4] = s * raw0[:, 2] + c * raw0[:, 4]
            for b in (86, 89, 2271, 2274, 2277, 2280, 2283, 2286):
                rot[:, b] = c * raw0[:, b] - s * raw0[:, b + 1]
                rot[:, b + 1] = s * raw0[:, b] + c * raw0[:, b + 1]
            inv_r = to_yaw_invariant_raw(rot)
            self.assertLess(float((inv_r - inv0).abs().max()), 1e-4)

        # 2. 16-D tactile/Golgi + 4-D Central-Complex hazard memory
        d = mujoco.MjData(self.arena_model)
        d.qpos[:86] = self.base_model.qpos0[:86]
        mujoco.mj_forward(self.arena_model, d)
        foot_bids = [int(self.arena_model.body(k).id) for k in ('calcn_r', 'toes_r', 'calcn_l', 'toes_l')]
        hand_bids = [int(self.arena_model.body(k).id) for k in ('hand_r', 'hand_l')]
        lr_idx, ll_idx = get_leg_actuator_indices(self.arena_model)
        tac = sample_tactile_and_golgi_cpu(self.arena_model, d, 1.0, 0.0, foot_bids, hand_bids, lr_idx, ll_idx)
        self.assertEqual(tac.shape, (16,))
        self.assertTrue(np.all(np.isfinite(tac)))
        cx = CentralComplexHazardMemory()
        t24 = np.zeros(24, dtype=np.float32); t24[5] = -0.60
        m4 = cx.step(t24, tac, dyaw=0.1)
        self.assertEqual(m4.shape, (4,))
        self.assertGreater(float(m4[1]), 0.9)

        # 3. Wall-mounted corner mines blast radially along wall_normal on upper-body contact
        lc = LandmineController([{'x': 7.0, 'y': 0.5, 'z': 0.92, 'wall_normal': [-1.0, 0.0, 0.0], 'radius': 0.16, 'triggered_time': None}])
        pf, bid, bf = lc.step_multibody(
            sim_time=3.0,
            foot_positions=np.array([[6.2, 0.5, 0.02]]),
            pelvis_xy=np.array([6.85, 0.5]),
            foot_body_ids=[11],
            extra_body_positions=np.array([[6.92, 0.52, 0.90]]),
            extra_body_ids=[1],
        )
        self.assertEqual(bid, 1)
        self.assertLess(float(bf[0]), -700.0)
        self.assertLess(float(pf[0]), -400.0)

        # 4. Bottomless pits drop floor & mark negative cliff in heightmap; Sarlacc grabs & logs events
        sc_p1 = VISION_SCENARIO_SPECS['vis-14-bottomless-pit-ledge']
        lw_p1 = transform_layout_to_world(sc_p1, np.zeros(2), 1.0, 0.0, floor_z=0.0)
        apply_arena_layout(self.arena_model, d, lw_p1, floor_z=0.0)
        hm_pit = sample_lookdown_heightmap_cpu(lw_p1, (3.2, -1.2), 1.0, 0.0, 0.0, head_pitch_rad=-0.40)
        self.assertLess(float(hm_pit.min()), -0.40)
        # Restore flat floor after pit test
        apply_arena_layout(self.arena_model, d, {}, floor_z=0.0)

        sl_list = [{'x': 5.0, 'y': 0.0, 'radius': 1.35, 'maw_radius': 0.50, 'grab_prob': 1.0, 'grab_events': []}]
        sc_ctrl = SarlaccController(sl_list, seed=1)
        # Tick 1 latches tentacle & logs event; Tick 2 applies sustained inward pull force
        sc_ctrl.step(
            sim_time=1.0, pelvis_xyz=np.array([5.75, 0.0, 0.90]),
            foot_positions=np.array([[5.65, 0.0, 0.05]]), foot_body_ids=[11],
        )
        pf_s, bid_s, bf_s = sc_ctrl.step(
            sim_time=1.02, pelvis_xyz=np.array([5.75, 0.0, 0.90]),
            foot_positions=np.array([[5.65, 0.0, 0.05]]), foot_body_ids=[11],
        )
        self.assertIsNotNone(pf_s)
        self.assertEqual(bid_s, 11)
        self.assertLess(float(bf_s[0]), -100.0)
        self.assertEqual(len(sl_list[0]['grab_events']), 1)


if __name__ == '__main__':
    unittest.main()
