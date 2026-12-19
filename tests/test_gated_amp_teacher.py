"""Unit tests for Gated 37-DOF Agile AMP Recovery Teacher."""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import unittest

import mujoco
import numpy as np
import torch

from human_fly.free_mocap import BODY, PREPARED
from human_fly.mocap_learning import rate_command
from human_fly.muscle_mapper import MuscleMapper, extract_cpu_moment, extract_skeleton_structure
from scripts.gpu_dapg import load_graph_student
from scripts.train_gated_amp_teacher import (
    AMP_FEAT_DIM,
    AMPDiscriminator,
    AMPReplayRing,
    GatedHierRecoveryController,
    compute_gate_signals,
    step_mixed_scale_curriculum,
    update_amp_discriminator,
)
from scripts.train_hier_omni_teacher import OBS_DIM, LatticeActor, RunningObsNorm
from scripts.train_standalone_teacher import StandaloneCaseSim

INIT_STATES_NPZ = Path('/home/mark/tmp/human-fly/agy/v2_selection_init_states.npz')
SKILL_V3_CKPT = Path('artifacts/claude/bc/graph-bal4-mocap-skill-v3/checkpoint.pt')
CASES_JSON = Path('artifacts/verification/common-native-review-v2-20261127/cases.json')


class TestGatedAmpTeacher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_binary_path(str(BODY))
        cls.struct = extract_skeleton_structure(cls.model)
        cls.mapper = MuscleMapper(cls.struct, reg=1e-3, n_iters=15, compensate_passive=True)
        cls.body_id = {cls.model.body(i).name: i for i in range(cls.model.nbody)}
        with np.load(INIT_STATES_NPZ) as z:
            cls.key_ids = z['key_body_ids'].tolist()
            cls.states = {k: z[k].copy() for k in z.files if k != 'key_body_ids'}
        all_cases = json.loads(CASES_JSON.read_text())['cases']
        cls.calm_case = next(c for c in all_cases if c['condition'] == 'calm')

    def test_gate_trigger_false_positive_and_crisis(self):
        sim = StandaloneCaseSim(
            self.model, self.key_ids, self.states,
            rate_command('walk_forward', (1.0, 0.0), 1.0), self.body_id, self.calm_case,
        )
        base_student = load_graph_student(SKILL_V3_CKPT, arithmetic='sparse').eval()
        state = None
        trig_hits = 0
        for _ in range(15):
            raw = torch.from_numpy(sim.priv_obs_2314()).unsqueeze(0)
            trig, clean = compute_gate_signals(raw)
            trig_hits += int(trig.sum().item())
            self.assertTrue(bool(clean[0]))
            with torch.inference_mode():
                act, state = base_student.step(raw[:, :2304], state)
            sim.step_one(act[0].clamp(-1.0, 1.0).numpy())
        self.assertEqual(trig_hits, 0)

        # Calm walk, 70 N thoracic push, and light 50 N arm touch (inside skill-v3 envelope) must NOT trigger
        obs_calm_envelope = torch.zeros((3, 2314), dtype=torch.float32)
        obs_calm_envelope[:, 0] = 0.91
        obs_calm_envelope[:, 1] = 1.0
        obs_calm_envelope[:, 6] = 0.99
        obs_calm_envelope[:, 86] = 1.0
        obs_calm_envelope[1, 2304] = 70.0
        obs_calm_envelope[2, 2312] = 1.0
        obs_calm_envelope[2, 2304] = 50.0
        trig_ok, _ = compute_gate_signals(obs_calm_envelope)
        self.assertEqual(int(trig_ok.sum().item()), 0)

        # Head strike, arm shove (120 N humerus_r), strong shove (150 N), low fwd speed, low up_r, high yaw (>30 deg), low pz, 180-deg yaw
        obs = torch.zeros((8, 2314), dtype=torch.float32)
        obs[:, 0] = 0.91
        obs[:, 1] = 1.0
        obs[:, 6] = 0.99
        obs[:, 86] = 1.0
        obs[0, 2313] = 1.0    # head_neck hit
        obs[1, 2312] = 1.0    # humerus_r hit
        obs[1, 2304] = 120.0  # >= 115 N arm hit
        obs[2, 2304] = 150.0  # >= 145 N shove
        obs[3, 86] = 0.15     # v_fwd < 0.25
        obs[4, 6] = 0.90      # up_r < 0.93
        ang = np.radians(30.0)
        obs[5, 1], obs[5, 3] = float(np.cos(ang)), float(np.sin(ang))  # |sin(yaw)| = 0.50 > 0.44
        obs[6, 0] = 0.78      # pz < 0.80
        obs[7, 1], obs[7, 3] = -1.0, 0.0  # 180-deg yaw lock-in (c_h = -1, s_h = 0)
        trig_c, clean_c = compute_gate_signals(obs)
        self.assertEqual(int(trig_c.sum().item()), 8)
        self.assertFalse(bool(clean_c[7]))

    def test_amp_discriminator_loss_and_reward(self):
        torch.manual_seed(7)
        disc = AMPDiscriminator(AMP_FEAT_DIM)
        real_c = torch.randn(128, AMP_FEAT_DIM)
        real_n = real_c + 0.05 * torch.randn(128, AMP_FEAT_DIM)
        disc.fit_normalizer(real_c)
        ring = AMPReplayRing(512, AMP_FEAT_DIM, torch.device('cpu'))
        fake_c = torch.randn(128, AMP_FEAT_DIM) * 1.5
        fake_n = fake_c + 0.3 * torch.randn(128, AMP_FEAT_DIM)
        ring.add_batch(fake_c, fake_n)
        opt = torch.optim.AdamW(disc.parameters(), lr=1e-4)
        stats = update_amp_discriminator(disc, opt, real_c, real_n, ring, steps=3, batch_size=64)
        self.assertTrue(np.isfinite(stats['amp_loss']))
        self.assertGreater(stats['amp_loss'], 0.0)
        rew = disc.style_reward(real_c[:16], real_n[:16])
        self.assertTrue(torch.all((rew >= 0.0) & (rew <= 1.0)))

    def test_gated_controller_identity_and_handback_ramp(self):
        base_student = load_graph_student(SKILL_V3_CKPT, arithmetic='sparse').eval()
        actor = LatticeActor().eval()
        obs_norm = RunningObsNorm(OBS_DIM).eval()
        ctrl = GatedHierRecoveryController(
            1, base_student, actor, obs_norm, self.mapper, self.struct,
            alpha_smooth=0.65, clean_exit_ticks=3, ramp_ticks=4, device=torch.device('cpu'),
        )

        sim = StandaloneCaseSim(
            self.model, self.key_ids, self.states,
            rate_command('walk_forward', (1.0, 0.0), 1.0), self.body_id, self.calm_case,
        )
        raw0 = torch.from_numpy(sim.priv_obs_2314()).unsqueeze(0)
        q0 = torch.from_numpy(sim.view.qpos.astype(np.float32)).unsqueeze(0)
        v0 = torch.from_numpy(sim.view.qvel.astype(np.float32)).unsqueeze(0)
        al0 = torch.from_numpy(sim.view.actuator_length.astype(np.float32)).unsqueeze(0)
        av0 = torch.from_numpy(sim.view.actuator_velocity.astype(np.float32)).unsqueeze(0)
        jm0 = torch.from_numpy(extract_cpu_moment(self.model, sim.view)).unsqueeze(0)
        fc4 = torch.full((1, 4), 0.02, dtype=torch.float32)

        with torch.inference_mode():
            direct_act, _ = base_student.step(raw0[:, :2304], None)
            out0 = ctrl.step_batch(raw0, q0, v0, al0, av0, jm0, fc4, sample_dist=False)
        self.assertFalse(bool(out0['in_rec'][0]))
        self.assertTrue(torch.allclose(out0['actions'], direct_act.clamp(-1.0, 1.0), atol=1e-6))

        # Also check force_trigger triggers recovery on calm obs and hands back via cosine ramp
        with torch.inference_mode():
            out_ft = ctrl.step_batch(
                raw0, q0, v0, al0, av0, jm0, fc4, sample_dist=False, force_trigger=torch.tensor([True]),
            )
        self.assertTrue(bool(out_ft['in_rec'][0]))
        self.assertIn('calm_streak', out_ft)

        with torch.inference_mode():
            ctrl.reset_worlds([0])
        # Trigger recovery via head strike then walk through 3 clean ticks + 4 cosine ramp ticks
        raw_hit = raw0.clone()
        raw_hit[0, 2313] = 1.0
        with torch.inference_mode():
            out_hit = ctrl.step_batch(raw_hit, q0, v0, al0, av0, jm0, fc4, sample_dist=False)
        self.assertTrue(bool(out_hit['in_rec'][0]))
        self.assertAlmostEqual(float(out_hit['w_rec'][0]), 1.0, places=5)

        weights = []
        handed = False
        raw_clean = raw0.clone()
        raw_clean[0, 0] = 0.91
        raw_clean[0, 6] = 0.99
        raw_clean[0, 86] = 1.0
        with torch.inference_mode():
            for _ in range(10):
                st = ctrl.step_batch(raw_clean, q0, v0, al0, av0, jm0, fc4, sample_dist=False)
                weights.append(float(st['w_rec'][0]))
                if bool(st['just_handed_back'][0]):
                    handed = True
                    break
        self.assertTrue(handed)
        self.assertLess(weights[-1], 0.5)
        self.assertTrue(all(weights[i] >= weights[i + 1] for i in range(len(weights) - 1)))

        # With yaw_compass=True, backward heading still feeds [2.0, 0.0] into obs163[151:153] while in_rec=True
        with torch.inference_mode():
            ctrl.reset_worlds([0])
        raw_back = raw0.clone()
        raw_back[0, 1], raw_back[0, 3] = -1.0, 0.0
        with torch.inference_mode():
            out_back = ctrl.step_batch(raw_back, q0, v0, al0, av0, jm0, fc4, sample_dist=False)
        self.assertTrue(bool(out_back['in_rec'][0]))
        self.assertTrue(torch.allclose(out_back['obs163'][0, 151:153], torch.tensor([2.0, 0.0]), atol=1e-5))

    def test_rolling_window_mixed_scale_curriculum(self):
        win: deque[int] = deque(maxlen=200)
        # Below min_episodes: holds scale
        for _ in range(119):
            win.append(1)
        sc, cd, it_sc = step_mixed_scale_curriculum(win, 0.60, 0, 5, scale_start=0.60, scale_end=1.00)
        self.assertAlmostEqual(sc, 0.60)
        self.assertEqual(cd, 0)
        self.assertEqual(it_sc, 6)

        # Recovering from early 0% failures: deque evicts old zeros so recent 200 reach >= 0.34
        win.clear()
        for _ in range(150):
            win.append(0)
        for _ in range(150):
            win.append(1)  # last 200 has 50 zeroes + 150 ones => 75% >= 34%
        sc, cd, it_sc = step_mixed_scale_curriculum(win, 0.60, 0, it_sc, scale_start=0.60, scale_end=1.00)
        self.assertAlmostEqual(sc, 0.70)
        self.assertEqual(cd, 2)
        self.assertEqual(it_sc, 0)
        self.assertEqual(len(win), 0)

        # Cooldown ticks down cleanly before next check
        for _ in range(200):
            win.append(1)
        sc, cd, it_sc = step_mixed_scale_curriculum(win, sc, cd, it_sc, scale_start=0.60, scale_end=1.00)
        self.assertAlmostEqual(sc, 0.70)
        self.assertEqual(cd, 1)
        self.assertEqual(it_sc, 1)

        # Horizon-lag guard: retreat < 0.12 is blocked while iters_at_scale < 18, then allowed at >= 18
        win.clear()
        for _ in range(150):
            win.append(0)
        sc_hold, cd_hold, it_hold = step_mixed_scale_curriculum(win, 0.70, 0, 16, scale_start=0.60, scale_end=1.00)
        self.assertAlmostEqual(sc_hold, 0.70)
        self.assertEqual(cd_hold, 0)
        self.assertEqual(it_hold, 17)
        sc_back, cd_back, it_back = step_mixed_scale_curriculum(win, sc_hold, cd_hold, it_hold, scale_start=0.60, scale_end=1.00)
        self.assertAlmostEqual(sc_back, 0.65)
        self.assertEqual(cd_back, 2)
        self.assertEqual(it_back, 0)

        for _ in range(150):
            win.append(0)
        sc_floor, _, _ = step_mixed_scale_curriculum(win, 0.60, 0, 20, scale_start=0.60, scale_end=1.00)
        self.assertAlmostEqual(sc_floor, 0.60)

    def test_composite_recovery_controller_modes_and_calm_parity(self):
        from scripts.train_bridge_walk_teacher import CompositeRecoveryController

        base_student = load_graph_student(SKILL_V3_CKPT, arithmetic='sparse').eval()
        r5_actor = LatticeActor().eval()
        r5_norm = RunningObsNorm(OBS_DIM).eval()
        br_actor = LatticeActor().eval()
        br_norm = RunningObsNorm(OBS_DIM).eval()

        ctrl = CompositeRecoveryController(
            1, base_student, r5_actor, r5_norm, br_actor, br_norm, self.mapper, self.struct,
            alpha_smooth=0.65, bridge_entry_ticks=2, bridge_blend_ticks=2, min_r5_ticks=2,
            clean_exit_ticks=2, ramp_ticks=2, allow_skill_v3_handback=True, device=torch.device('cpu'),
        )
        sim = StandaloneCaseSim(
            self.model, self.key_ids, self.states,
            rate_command('walk_forward', (1.0, 0.0), 1.0), self.body_id, self.calm_case,
        )
        raw0 = torch.from_numpy(sim.priv_obs_2314()).unsqueeze(0)
        q0 = torch.from_numpy(sim.view.qpos.astype(np.float32)).unsqueeze(0)
        v0 = torch.from_numpy(sim.view.qvel.astype(np.float32)).unsqueeze(0)
        al0 = torch.from_numpy(sim.view.actuator_length.astype(np.float32)).unsqueeze(0)
        av0 = torch.from_numpy(sim.view.actuator_velocity.astype(np.float32)).unsqueeze(0)
        jm0 = torch.from_numpy(extract_cpu_moment(self.model, sim.view)).unsqueeze(0)
        fc4 = torch.full((1, 4), 0.02, dtype=torch.float32)

        with torch.inference_mode():
            direct_act, _ = base_student.step(raw0[:, :2304], None)
            out0 = ctrl.step_batch(raw0, q0, v0, al0, av0, jm0, fc4, sample_dist=False)
            self.assertEqual(int(out0['mode'][0]), 0)
            self.assertFalse(bool(out0['in_rec'][0]))
            self.assertTrue(torch.allclose(out0['actions'], direct_act.clamp(-1.0, 1.0), atol=1e-6))

            raw_hit = raw0.clone()
            raw_hit[0, 2313] = 1.0
            out1 = ctrl.step_batch(raw_hit, q0, v0, al0, av0, jm0, fc4, sample_dist=False)
            self.assertEqual(int(out1['mode'][0]), 1)

            raw_calm = raw0.clone()
            raw_calm[0, 0] = 0.91
            raw_calm[0, 6] = 0.99
            raw_calm[0, 86] = 1.0
            # min_r5_ticks=2 + bridge_entry_ticks=2 -> transitions 1 -> 2 on tick 3 after entry
            for _ in range(3):
                out_step = ctrl.step_batch(raw_calm, q0, v0, al0, av0, jm0, fc4, sample_dist=False)
            self.assertEqual(int(out_step['mode'][0]), 2)

            # High-force second shock transitions 2 -> 1 immediately
            raw_hit2 = raw_calm.clone()
            raw_hit2[0, 2304] = 120.0
            out2 = ctrl.step_batch(raw_hit2, q0, v0, al0, av0, jm0, fc4, sample_dist=False)
            self.assertEqual(int(out2['mode'][0]), 1)

            # Calm ticks -> 1 -> 2 -> finish blend -> handback 2 -> 0
            modes = []
            handed = False
            for _ in range(15):
                o = ctrl.step_batch(raw_calm, q0, v0, al0, av0, jm0, fc4, sample_dist=False)
                modes.append(int(o['mode'][0]))
                if bool(o['just_handed_back'][0]):
                    handed = True
                    break
            self.assertTrue(handed)
            self.assertIn(2, modes)
            self.assertEqual(modes[-1], 0)


if __name__ == '__main__':
    unittest.main()
