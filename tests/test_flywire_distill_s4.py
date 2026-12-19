"""Unit tests for Stage 4 Pure Proprioceptive FlyWire Connectome Distillation."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np
import torch

from human_fly.common_students import causal_delta_step, compute_proprio_gate_signals, step_proprio_3mode_gate, step_proprio_hysteresis
from human_fly.free_mocap import BODY
from human_fly.mocap_learning import rate_command
from scripts.gpu_dapg import load_graph_student
from scripts.train_flywire_bridge_s4d import upgrade_s11_to_s13
from scripts.train_flywire_distill_s4 import build_stage4_flywire_student, save_stage4_checkpoint, upgrade_s11_to_s12
from scripts.train_standalone_teacher import StandaloneCaseSim

INIT_STATES_NPZ = Path('/home/mark/tmp/human-fly/agy/v2_selection_init_states.npz')
SKILL_V3_CKPT = Path('artifacts/claude/bc/graph-bal4-mocap-skill-v3/checkpoint.pt')
CASES_JSON = Path('artifacts/verification/common-native-review-v2-20261127/cases.json')
SELECTION_REPORT = Path('artifacts/claude/eval/l4-v3-i090-v2-selection/report.json')


class TestFlywireDistillS4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_binary_path(str(BODY))
        cls.body_id = {cls.model.body(i).name: i for i in range(cls.model.nbody)}
        with np.load(INIT_STATES_NPZ) as z:
            cls.key_ids = z['key_body_ids'].tolist()
            cls.states = {k: z[k].copy() for k in z.files if k != 'key_body_ids'}
        sel_ids = {r['id'] for r in json.loads(SELECTION_REPORT.read_text())['rows']}
        all_cases = json.loads(CASES_JSON.read_text())['cases']
        cls.calm_cases = [c for c in all_cases if c['id'] in sel_ids and c['condition'] == 'calm']
        cls.calm_case = cls.calm_cases[0]

    def test_identity_on_calm_walk(self):
        base = load_graph_student(str(SKILL_V3_CKPT), arithmetic='sparse').eval()
        s4 = build_stage4_flywire_student(SKILL_V3_CKPT, arithmetic='sparse').eval()
        target_ids = {'calm-000', 'calm-001', 'calm-010'}
        check_cases = [c for c in self.calm_cases if c['id'] in target_ids]
        self.assertEqual(len(check_cases), 3)
        cmd = rate_command('walk_forward', (1.0, 0.0), 1.0)
        for case in check_cases:
            sim = StandaloneCaseSim(self.model, self.key_ids, self.states, cmd, self.body_id, case)
            st_b = None
            st_4 = None
            with torch.inference_mode():
                for _ in range(50):
                    raw = torch.from_numpy(sim.priv_obs_2314()[:2304]).unsqueeze(0)
                    ab, st_b = base.step(raw, st_b)
                    a4, st_4 = s4.step(raw, st_4)
                    self.assertEqual(float(s4.core._last_rec_gate.max()), 0.0, msg=case['id'])
                    self.assertEqual(float((a4 - ab).abs().max()), 0.0, msg=case['id'])
                    sim.step_one(ab[0].clamp(-1.0, 1.0).numpy())

    def test_proprioceptive_gate_opens_on_backward_yaw_and_impact(self):
        s4 = build_stage4_flywire_student(SKILL_V3_CKPT, arithmetic='sparse').eval()
        sim = StandaloneCaseSim(
            self.model, self.key_ids, self.states,
            rate_command('walk_forward', (1.0, 0.0), 1.0), self.body_id, self.calm_case,
        )
        raw_base = torch.from_numpy(sim.priv_obs_2314()[:2304]).unsqueeze(0)

        # 180-deg yaw in pure proprioceptive raw[:2304] -> smooth 2-tick entry reaching 1.00
        raw_back = raw_base.clone()
        raw_back[0, 1], raw_back[0, 3] = -1.0, 0.0
        with torch.inference_mode():
            st_b = None
            entry_gates = []
            for _ in range(2):
                _, st_b = s4.step(raw_back, st_b)
                entry_gates.append(float(s4.core._last_rec_gate[0, 0]))
            self.assertGreater(entry_gates[0], 0.65)
            self.assertLess(entry_gates[0], 0.75)
            self.assertEqual(entry_gates[1], 1.0)

            # Fast upper-body head lateral lean (hd_l > 0.062) opens gate immediately without pelvis tilt
            raw_hd = raw_base.clone()
            raw_hd[0, 2274] = 0.0
            raw_hd[0, 2275] = 0.085
            _, _ = s4.step(raw_hd, None)
            self.assertGreater(float(s4.core._last_rec_gate[0, 0]), 0.65)

            # High upper-body velocity shock ramps cleanly over 2 ticks, holds for clean_exit_ticks=12, then ramps to 0.0
            raw_hit = raw_base.clone()
            raw_hit[0, 122:171] = 3.5
            st_hit = None
            for _ in range(2):
                _, st_hit = s4.step(raw_hit, st_hit)
            self.assertEqual(float(s4.core._last_rec_gate[0, 0]), 1.0)

            st = st_hit
            gates = []
            for _ in range(28):
                _, st = s4.step(raw_base, st)
                gates.append(float(s4.core._last_rec_gate[0, 0]))
            self.assertEqual(gates[0], 1.0)
            self.assertEqual(gates[10], 1.0)
            self.assertGreater(gates[11], 0.95)
            self.assertLess(gates[11], 1.0)
            self.assertEqual(gates[-1], 0.0)

    def test_synthetic_neuron_stimulation_skill_override(self):
        s4 = build_stage4_flywire_student(SKILL_V3_CKPT, arithmetic='sparse').eval()
        sim = StandaloneCaseSim(
            self.model, self.key_ids, self.states,
            rate_command('walk_forward', (1.0, 0.0), 1.0), self.body_id, self.calm_case,
        )
        raw = torch.from_numpy(sim.priv_obs_2314()[:2304]).unsqueeze(0)
        x = s4.normalize(raw)
        d_feat, _ = causal_delta_step(x, None)

        with torch.inference_mode():
            r_calm = s4.core.graph_features(x, temporal=d_feat)
            a_calm = s4.core.commands_700(x, r_calm, s4.group_index)

            z_cmd = torch.ones((1, 64), dtype=torch.float32) * 1.5
            r_stim = s4.core.graph_features(x, temporal=d_feat, skill_override=z_cmd, force_open_gate=True)
            a_stim = s4.core.commands_700(x, r_stim, s4.group_index)
        diff = float((a_stim - a_calm).abs().max())
        self.assertGreater(diff, 0.05)

    def test_checkpoint_save_and_sparse_dense_load_roundtrip(self):
        s4 = build_stage4_flywire_student(SKILL_V3_CKPT, arithmetic='sparse').eval()
        raw = torch.randn(2, 2304) * 0.05
        raw[:, 0] = 0.72  # low pelvis triggers Stage 4b proprioceptive gate -> exercises 700-muscle decoder
        raw[:, 1] = 1.0
        raw[:, 6] = 0.99
        raw[:, 86] = 0.25
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 's4_test.pt'
            save_stage4_checkpoint(s4, p, phase='dagger', iteration=3, steps=1024)
            s_sparse = load_graph_student(str(p), arithmetic='sparse').eval()
            s_dense = load_graph_student(str(p), arithmetic='dense').eval()
            with torch.inference_mode():
                a1, _ = s4.step(raw, None)
                a2, _ = s_sparse.step(raw, None)
                a3, _ = s_dense.step(raw, None)
            self.assertTrue(torch.allclose(a1, a2, atol=1e-5))
            self.assertTrue(torch.allclose(a1, a3, atol=1e-4))

    def test_skill_version_12_upgrade_alpha_and_roundtrip(self):
        base = load_graph_student(str(SKILL_V3_CKPT), arithmetic='sparse').eval()
        s11 = build_stage4_flywire_student(SKILL_V3_CKPT, arithmetic='sparse').eval()
        cmd = rate_command('walk_forward', (1.0, 0.0), 1.0)
        sim_calm = StandaloneCaseSim(self.model, self.key_ids, self.states, cmd, self.body_id, self.calm_case)
        raw_calm = torch.from_numpy(sim_calm.priv_obs_2314()[:2304]).unsqueeze(0)

        raw_back = raw_calm.clone()
        raw_back[0, 1], raw_back[0, 3] = -1.0, 0.0

        with tempfile.TemporaryDirectory() as td:
            p11 = Path(td) / 's11.pt'
            p12 = Path(td) / 's12.pt'
            save_stage4_checkpoint(s11, p11, phase='rl', iteration=10, steps=5120)
            s12 = upgrade_s11_to_s12(p11, arithmetic='sparse', alpha_init_bias=3.0).eval()
            self.assertEqual(s12.core.skill_version, 12)
            self.assertEqual(s12.config['skill_version'], 12)

            with torch.inference_mode():
                ab, _ = base.step(raw_calm, None)
                a12, _ = s12.step(raw_calm, None)
                self.assertEqual(float(s12.core._last_rec_gate.max()), 0.0)
                self.assertEqual(float((a12 - ab).abs().max()), 0.0)

                x_b = s12.normalize(raw_back)
                d_b, _ = causal_delta_step(x_b, None)
                al_init = float(s12.core.s4_alpha_logit(x_b, d_b).item())
                self.assertGreater(al_init, 2.4)
                self.assertLess(al_init, 2.7)

                _, st_b = s12.step(raw_back, None)
                _, _ = s12.step(raw_back, st_b)
                self.assertGreater(float(s12.core._last_rec_gate[0, 0]), 0.90)

                s12.core.s4_alpha_head[-1].bias.fill_(-5.0)
                _, _ = s12.step(raw_back, st_b)
                self.assertLess(float(s12.core._last_rec_gate[0, 0]), 0.04)

                save_stage4_checkpoint(s12, p12, phase='rl', iteration=11, steps=6144)
                s12_sp = load_graph_student(str(p12), arithmetic='sparse').eval()
                s12_dn = load_graph_student(str(p12), arithmetic='dense').eval()
                self.assertEqual(s12_sp.core.skill_version, 12)
                self.assertEqual(s12_dn.core.skill_version, 12)
                y0, _ = s12.step(raw_back, None)
                y_sp, _ = s12_sp.step(raw_back, None)
                y_dn, _ = s12_dn.step(raw_back, None)
                self.assertTrue(torch.allclose(y0, y_sp, atol=1e-5))
                self.assertTrue(torch.allclose(y0, y_dn, atol=1e-4))

    def test_latch_recovery_hysteresis_and_checkpoint_roundtrip(self):
        trig_f = torch.tensor([False, False])
        trig_t = torch.tensor([True, False])
        clean_t = torch.tensor([True, True])
        rst_0 = torch.tensor([True, False])

        # Stays 0.0 on calm ticks
        g, st = step_proprio_hysteresis(None, trig_f, clean_t, latch=True)
        self.assertEqual(float(g.max()), 0.0)

        # Trigger latches to 1.0 even under clean_now=True for 30 ticks
        g, st = step_proprio_hysteresis(st, trig_t, clean_t, latch=True)
        self.assertGreater(float(g[0, 0]), 0.65)
        self.assertEqual(float(g[1, 0]), 0.0)
        for _ in range(30):
            g, st = step_proprio_hysteresis(st, trig_f, clean_t, latch=True)
            self.assertEqual(float(g[0, 0]), 1.0)
            self.assertEqual(float(g[1, 0]), 0.0)

        # Reset clears latched state cleanly
        g, st = step_proprio_hysteresis(st, trig_f, clean_t, reset=rst_0, latch=True)
        self.assertEqual(float(g.max()), 0.0)

        # CommonStudent(..., latch_recovery=True) roundtrip preserves config & calm parity
        base = load_graph_student(str(SKILL_V3_CKPT), arithmetic='sparse').eval()
        s_latch = build_stage4_flywire_student(SKILL_V3_CKPT, arithmetic='sparse').eval()
        s_latch.latch_recovery = True
        s_latch.config['latch_recovery'] = True

        cmd = rate_command('walk_forward', (1.0, 0.0), 1.0)
        sim_calm = StandaloneCaseSim(self.model, self.key_ids, self.states, cmd, self.body_id, self.calm_case)
        raw_calm = torch.from_numpy(sim_calm.priv_obs_2314()[:2304]).unsqueeze(0)
        raw_back = raw_calm.clone()
        raw_back[0, 1], raw_back[0, 3] = -1.0, 0.0

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 's11_latch.pt'
            save_stage4_checkpoint(s_latch, p, phase='rl', iteration=5, steps=2048)
            s_sp = load_graph_student(str(p), arithmetic='sparse').eval()
            s_dn = load_graph_student(str(p), arithmetic='dense').eval()
            self.assertTrue(s_sp.latch_recovery)
            self.assertTrue(s_dn.latch_recovery)
            self.assertTrue(s_sp.config.get('latch_recovery', False))

            with torch.inference_mode():
                ab, _ = base.step(raw_calm, None)
                a_calm, _ = s_sp.step(raw_calm, None)
                self.assertEqual(float(s_sp.core._last_rec_gate.max()), 0.0)
                self.assertEqual(float((a_calm - ab).abs().max()), 0.0)

                _, st_r = s_sp.step(raw_back, None)
                _, st_r = s_sp.step(raw_back, st_r)
                for _ in range(30):
                    y_sp, st_r = s_sp.step(raw_calm, st_r)
                self.assertEqual(float(s_sp.core._last_rec_gate[0, 0]), 1.0)
                y_dn, _ = s_dn.step(raw_back, None)
                y_sp0, _ = s_sp.step(raw_back, None)
                self.assertTrue(torch.allclose(y_sp0, y_dn, atol=1e-4))

    def test_skill_version_13_3mode_parity_and_roundtrip(self):
        """skill_version=13 preserves exact calm & s4c crisis parity, blends smoothly to bridge, re-triggers fast, and roundtrips sparse/dense."""
        base = load_graph_student(str(SKILL_V3_CKPT), arithmetic='sparse').eval()
        s11 = build_stage4_flywire_student(SKILL_V3_CKPT, arithmetic='sparse').eval()
        # Give s11 non-zero decoder weights so mode=1 crisis differs from mode=0 and mode=2
        with torch.no_grad():
            s11.core.s4_proposer[-1].bias.fill_(0.25)
            s11.core.recovery_decoder_700[-1].bias.fill_(0.40)

        cmd = rate_command('walk_forward', (1.0, 0.0), 1.0)
        sim_calm = StandaloneCaseSim(self.model, self.key_ids, self.states, cmd, self.body_id, self.calm_case)
        raw_calm = torch.from_numpy(sim_calm.priv_obs_2314()[:2304]).unsqueeze(0)
        raw_back = raw_calm.clone()
        raw_back[0, 1], raw_back[0, 3] = -1.0, 0.0

        with tempfile.TemporaryDirectory() as td:
            p11 = Path(td) / 's11_src.pt'
            p13 = Path(td) / 's13_v2.pt'
            save_stage4_checkpoint(s11, p11, phase='rl', iteration=10, steps=4096)
            s13 = upgrade_s11_to_s13(p11, arithmetic='sparse').eval()
            with torch.no_grad():
                s13.core.s4_bridge_proposer[-1].bias.fill_(-0.30)
                s13.core.bridge_decoder_700[-1].bias.fill_(-0.50)

            save_stage4_checkpoint(s13, p13, phase='bridge_dagger', iteration=5, steps=8192)
            s_sp = load_graph_student(str(p13), arithmetic='sparse').eval()
            s_dn = load_graph_student(str(p13), arithmetic='dense').eval()
            self.assertEqual(s_sp.core.skill_version, 13)
            self.assertEqual(s_dn.core.skill_version, 13)

            with torch.inference_mode():
                # 1. Mode 0: bit-for-bit 0.0 calm parity vs frozen skill-v3
                a_base, _ = base.step(raw_calm, None)
                a_v13_calm, _ = s_sp.step(raw_calm, None)
                self.assertEqual(float(s_sp.core._last_rec_gate.max()), 0.0)
                self.assertEqual(float((a_v13_calm - a_base).abs().max()), 0.0)

                # 2. Mode 1: bit-for-bit 0.0 crisis parity vs frozen s11 across entry & min_crisis ticks
                st11 = st13_sp = st13_dn = None
                for _ in range(2):
                    y11, st11 = s11.step(raw_back, st11)
                    y13, st13_sp = s_sp.step(raw_back, st13_sp)
                    ydn, st13_dn = s_dn.step(raw_back, st13_dn)
                    self.assertEqual(float((y13 - y11).abs().max()), 0.0)
                    self.assertLess(float((y13 - ydn).abs().max()), 1e-5)

                # Clean ticks before bridge_entry: still mode=1 and bit-for-bit equal to latched s11
                for _ in range(22):
                    _, st13_sp = s_sp.step(raw_calm, st13_sp)
                    _, st13_dn = s_dn.step(raw_calm, st13_dn)
                mode_m1 = int(round(float(st13_sp[0, 379])))
                self.assertEqual(mode_m1, 1)

                # 3. Continue clean ticks past min_crisis_ticks=25 + bridge_entry_ticks=12 + bridge_blend_ticks=10 -> mode=2
                br_weights = []
                for _ in range(30):
                    y_sp_b, st13_sp = s_sp.step(raw_calm, st13_sp)
                    y_dn_b, st13_dn = s_dn.step(raw_calm, st13_dn)
                    mode_v, _, w_br_v, _, _ = step_proprio_3mode_gate(
                        st13_sp[:, 379:], raw_calm, s_sp.normalize(raw_calm),
                        causal_delta_step(s_sp.normalize(raw_calm), st13_sp[:, :379])[0],
                    )
                    if int(round(float(st13_sp[0, 379]))) == 2:
                        br_weights.append(float(st13_sp[0, 382]))
                self.assertGreater(len(br_weights), 5)
                self.assertEqual(int(round(float(st13_sp[0, 379]))), 2)
                self.assertLess(float((y_sp_b - y_dn_b).abs().max()), 1e-5)
                self.assertGreater(float((y_sp_b - a_base).abs().max()), 0.05)

                # 4. Second impact (2 -> 1 re-crisis): instant switch back to mode=1
                y_re, st13_sp = s_sp.step(raw_back, st13_sp)
                y_re_dn, st13_dn = s_dn.step(raw_back, st13_dn)
                self.assertEqual(int(round(float(st13_sp[0, 379]))), 1)
                self.assertEqual(float(s_sp.core._last_rec_gate[0, 0]), 1.0)
                self.assertLess(float((y_re - y_re_dn).abs().max()), 1e-5)
                self.assertGreater(float((y_re - y_sp_b).abs().max()), 0.05)

                # 5. Stage 4e allow_handback (latch_recovery=False): mode=2 -> mode=0 -> re-trigger 0->1
                s_hb = load_graph_student(str(p13), arithmetic='sparse').eval()
                s_hb.latch_recovery = False
                s_hb.core.bridge_decoder_700[-1].weight.zero_()
                s_hb.core.bridge_decoder_700[-1].bias.copy_(torch.atanh((a_base[0] * 0.99).clamp(-0.98, 0.98)))
                st_hb = None
                _, st_hb = s_hb.step(raw_back, st_hb)
                _, st_hb = s_hb.step(raw_back, st_hb)
                modes_hb = []
                for _ in range(70):
                    y_hb, st_hb = s_hb.step(raw_calm, st_hb)
                    modes_hb.append(int(round(float(st_hb[0, 379]))))
                self.assertIn(2, modes_hb)
                self.assertEqual(modes_hb[-1], 0)
                self.assertEqual(float(s_hb.core._last_rec_gate[0, 0]), 0.0)
                self.assertEqual(float((y_hb - a_base).abs().max()), 0.0)
                _, st_hb = s_hb.step(raw_back, st_hb)
                self.assertEqual(int(round(float(st_hb[0, 379]))), 1)


if __name__ == '__main__':
    unittest.main()