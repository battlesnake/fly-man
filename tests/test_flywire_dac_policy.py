"""Unit tests for Stage 5 Interior-Trigger FlyWire Binary-DAC Policy."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from human_fly.flywire_dac_policy import (
    DEFAULT_DAC_CONFIG,
    build_flywire_dac_policy,
    load_flywire_dac_policy,
    save_flywire_dac_checkpoint,
)
from human_fly.flywire_dac_vision import (
    VISION_DIM,
    VISION_SCENARIO_SPECS,
    encode_egocentric_scene_128,
    eval_vision_scenario_step,
)

SKILL_V3_CKPT = Path('artifacts/claude/bc/graph-bal4-mocap-skill-v3/checkpoint.pt')


class TestFlyWireDACPolicy(unittest.TestCase):
    def test_sparse_dense_parity_binary_codec_ablation_and_roundtrip(self):
        pol_sp = build_flywire_dac_policy(
            ref_ckpt=SKILL_V3_CKPT, dac_config_path=DEFAULT_DAC_CONFIG, arithmetic='sparse', seed=1234,
        ).eval()
        pol_dn = build_flywire_dac_policy(
            ref_ckpt=SKILL_V3_CKPT, dac_config_path=DEFAULT_DAC_CONFIG, arithmetic='dense', seed=1234,
        ).eval()

        # Verify unmodified W_uh has zero cross-axis terms and binary neutral=0
        cmd4 = torch.tensor([
            [0.0, 0.0, 0.0, 0.0],
            [1.05, 0.0, 0.0, 0.0],
            [0.9, 0.4, -0.8, -0.14],
        ], dtype=torch.float32)
        u_bin, h_q, _ = pol_sp.codec.encode_cmd4(cmd4)
        self.assertEqual(float(u_bin[0].abs().sum()), 0.0)
        self.assertTrue(torch.all((u_bin == 0.0) | (u_bin == 1.0)))

        raw = torch.randn((3, 2304), dtype=torch.float32) * 0.1
        with torch.inference_mode():
            y_sp, _ = pol_sp.step(raw, u_binary=u_bin, optogenetic_clamp=True)
            y_dn, _ = pol_dn.step(raw, u_binary=u_bin, optogenetic_clamp=True)
            self.assertEqual(y_sp.shape, (3, 700))
            self.assertLess(float((y_sp - y_dn).abs().max()), 1e-4)
            # Check exact DAC hub values match lookup table
            self.assertLess(float((pol_sp._last_h_act - h_q).abs().max()), 1e-5)

            # Causal ablation: silencing H collapses command-dependent motor differentiation
            y_sil, _ = pol_sp.step(raw[:1].expand(3, -1), u_binary=u_bin, optogenetic_clamp=True, silence_hubs=True)
            self.assertLess(float((y_sil[1] - y_sil[0]).abs().max()), 1e-6)
            y_diff, _ = pol_sp.step(raw[:1].expand(3, -1), u_binary=u_bin, optogenetic_clamp=True, silence_hubs=False)
            self.assertGreater(float((y_diff[2] - y_diff[0]).abs().max()), 1e-3)

            # Phase 2 vision/sensory path S -> L_pre -> U reaches U smoothly
            vis = torch.randn((3, pol_sp.vision_dim), dtype=torch.float32)
            y_vis, _ = pol_sp.step(raw, vision_obs=vis, optogenetic_clamp=False)
            self.assertEqual(y_vis.shape, (3, 700))
            self.assertGreater(float(pol_sp._last_u_act.std()), 1e-3)

        # Checkpoint save/load roundtrip preserves exact outputs across sparse & dense
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'dac_test.pt'
            save_flywire_dac_checkpoint(pol_sp, p, phase='dagger', iteration=3, steps=1024)
            pol_ld = load_flywire_dac_policy(p, arithmetic='dense')
            with torch.inference_mode():
                y_ld, _ = pol_ld.step(raw, u_binary=u_bin, optogenetic_clamp=True)
                self.assertLess(float((y_ld - y_dn).abs().max()), 1e-5)

    def test_vision_ste_binary_spikes_gradients_and_scene_encoder(self):
        pol = build_flywire_dac_policy(
            ref_ckpt=SKILL_V3_CKPT, dac_config_path=DEFAULT_DAC_CONFIG, arithmetic='dense', seed=42,
        )
        vis_in, oracle_cmd, info, wp_idx = eval_vision_scenario_step(
            VISION_SCENARIO_SPECS['vis-04-full-obstacle-course'],
            pelvis_xy=np.array([0.0, 0.0]),
            c_h=1.0,
            s_h=0.0,
            origin_xy=np.array([0.0, 0.0]),
            origin_ch=1.0,
            origin_sh=0.0,
            wp_idx=0,
        )
        self.assertEqual(vis_in.shape, (1, VISION_DIM))
        self.assertEqual(oracle_cmd.shape, (1, 4))
        self.assertTrue(torch.isfinite(vis_in).all())
        self.assertEqual(wp_idx, 0)
        self.assertGreater(info['goal_dist'], 1.0)

        # Verify binary_ste produces exact {0.0, 1.0} triggers AND backpropagates through STE to S -> L_pre -> U
        pol.train()
        raw = torch.zeros((4, 2304), dtype=torch.float32)
        vis_b = encode_egocentric_scene_128(
            goal_dx=torch.tensor([3.0, 1.0, 4.0, 2.0]),
            goal_dy=torch.tensor([0.0, 2.0, -2.5, 0.2]),
            pace_mode=torch.tensor([1.0, 1.0, 1.5, 0.0]),
            bar_active=torch.tensor([0.0, 1.0, 0.0, 0.0]),
            bar_dx=torch.tensor([12.0, 0.6, 12.0, 12.0]),
            bar_dy=torch.zeros(4),
            bar_h=torch.tensor([2.0, 0.78, 2.0, 2.0]),
            obs_active=torch.tensor([0.0, 0.0, 1.0, 0.0]),
            obs_dx=torch.tensor([12.0, 12.0, 1.2, 12.0]),
            obs_dy=torch.tensor([0.0, 0.0, -0.1, 0.0]),
            obs_r=torch.tensor([0.0, 0.0, 0.45, 0.0]),
        )
        self.assertEqual(vis_b.shape, (4, VISION_DIM))
        self.assertTrue(torch.isfinite(vis_b).all())

        _, _, h_ste = pol.forward_pre_tanh(raw, vision_obs=vis_b, optogenetic_clamp=False, binary_ste=True)
        u_trig = pol._last_u_act
        self.assertTrue(torch.all((u_trig == 0.0) | (u_trig == 1.0)))
        loss = h_ste.square().sum()
        loss.backward()
        self.assertIsNotNone(pol.vision_encoder.weight.grad)
        self.assertGreater(float(pol.vision_encoder.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(pol.raw_gain_lpre.grad)
        self.assertIsNotNone(pol.raw_gain_u.grad)

    def test_terrain_dim28_parity_ablation_roundtrip_and_stage11_vision_fixes(self):
        # 1. FlyWireDACPolicy(terrain_dim=28) sparse/dense parity, silence_hubs, and checkpoint roundtrip
        pol_sp = build_flywire_dac_policy(
            ref_ckpt=SKILL_V3_CKPT, dac_config_path=DEFAULT_DAC_CONFIG, arithmetic='sparse',
            prop_hidden=64, decoder_hidden=64, decoder_layers=2, terrain_dim=28, seed=77, norm_mode='soft_tail',
        ).eval()
        pol_dn = build_flywire_dac_policy(
            ref_ckpt=SKILL_V3_CKPT, dac_config_path=DEFAULT_DAC_CONFIG, arithmetic='dense',
            prop_hidden=64, decoder_hidden=64, decoder_layers=2, terrain_dim=28, seed=77, norm_mode='soft_tail',
        ).eval()
        cmd4 = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        u_bin, _, _ = pol_sp.codec.encode_cmd4(cmd4)
        raw = torch.randn((2, 2304), dtype=torch.float32) * 0.1
        terr = torch.randn((2, 28), dtype=torch.float32) * 0.2
        with torch.inference_mode():
            y_sp, _ = pol_sp.step(raw, u_binary=u_bin, terrain_obs=terr, optogenetic_clamp=True)
            y_dn, _ = pol_dn.step(raw, u_binary=u_bin, terrain_obs=terr, optogenetic_clamp=True)
            self.assertLess(float((y_sp - y_dn).abs().max()), 1e-4)
            y_t0, _ = pol_sp.step(raw, u_binary=u_bin, terrain_obs=torch.zeros_like(terr), optogenetic_clamp=True)
            self.assertGreater(float((y_sp - y_t0).abs().max()), 1e-4)
            y_sil, _ = pol_sp.step(raw[:1].expand(2, -1), u_binary=u_bin, terrain_obs=terr[:1].expand(2, -1), optogenetic_clamp=True, silence_hubs=True)
            self.assertLess(float((y_sil[1] - y_sil[0]).abs().max()), 1e-6)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'dac_t28.pt'
            save_flywire_dac_checkpoint(pol_sp, p, phase='dagger', iteration=1, steps=64)
            pol_ld = load_flywire_dac_policy(p, arithmetic='dense')
            self.assertEqual(pol_ld.terrain_dim, 28)
            with torch.inference_mode():
                y_ld, _ = pol_ld.step(raw, u_binary=u_bin, terrain_obs=terr, optogenetic_clamp=True)
                self.assertLess(float((y_ld - y_dn).abs().max()), 1e-5)

        # 2. Corridor wall pillars in vis-06b must NOT trigger panic sideways strafe (v_lat ~ 0)
        _, cmd_6b, info_6b, _ = eval_vision_scenario_step(
            VISION_SCENARIO_SPECS['vis-06b-corridor-debris'],
            pelvis_xy=np.array([4.0, 0.35]), c_h=1.0, s_h=0.0,
            origin_xy=np.array([0.0, 0.0]), origin_ch=1.0, origin_sh=0.0, wp_idx=0,
        )
        self.assertLess(abs(float(cmd_6b[0, 1])), 0.05)
        self.assertFalse(info_6b['at_finish'])

        # 3. vis-06 landmines are ALL marked avoid=True and trigger lateral avoidance + Stage 15 downward gaze when directly ahead
        sc6 = VISION_SCENARIO_SPECS['vis-06-debris-gauntlet']
        self.assertTrue(all(lm.get('avoid', False) for lm in sc6['landmines']))
        _, cmd_6m, info_6m, _ = eval_vision_scenario_step(
            sc6, pelvis_xy=np.array([4.4, 0.0]), c_h=1.0, s_h=0.0,
            origin_xy=np.array([0.0, 0.0]), origin_ch=1.0, origin_sh=0.0, wp_idx=0,
        )
        self.assertGreater(abs(float(cmd_6m[0, 1])), 0.35)
        self.assertEqual(float(info_6m['gaze_cue'][2]), 1.0)
        self.assertLess(float(info_6m['gaze_cue'][0]), -0.15)
        # Solid vertical pillars (vis-03) still keep flat-ground gaze_cue[2] == 0.0
        _, _, info_pil, _ = eval_vision_scenario_step(
            VISION_SCENARIO_SPECS['vis-03-obstacle-sidestep-hit'],
            pelvis_xy=np.array([4.5, 0.0]), c_h=1.0, s_h=0.0,
            origin_xy=np.array([0.0, 0.0]), origin_ch=1.0, origin_sh=0.0, wp_idx=0,
        )
        self.assertEqual(float(info_pil['gaze_cue'][2]), 0.0)

        # 4. vis-05 distinguishes ascending (height_cmd > 0) vs descending (height_cmd < 0) steps and activates elevated-terrain gaze
        sc5 = VISION_SCENARIO_SPECS['vis-05-stairs-up-down']
        _, cmd_asc, info_asc, _ = eval_vision_scenario_step(
            sc5, pelvis_xy=np.array([1.7, 0.0]), c_h=1.0, s_h=0.0,
            origin_xy=np.array([0.0, 0.0]), origin_ch=1.0, origin_sh=0.0, wp_idx=0, support_z_rel=0.0,
        )
        self.assertEqual(float(info_asc['gaze_cue'][2]), 1.0)
        self.assertLess(float(info_asc['gaze_cue'][0]), -0.15)
        _, cmd_desc, _, _ = eval_vision_scenario_step(
            sc5, pelvis_xy=np.array([6.0, 0.0]), c_h=1.0, s_h=0.0,
            origin_xy=np.array([0.0, 0.0]), origin_ch=1.0, origin_sh=0.0, wp_idx=1, support_z_rel=0.38,
        )
        self.assertGreater(float(cmd_asc[0, 3]), 0.02)
        self.assertLess(float(cmd_desc[0, 3]), -0.05)

        # 5. Swatter windup gaze activates in front FOV & at_finish triggers at final waypoint
        _, _, info_sw, _ = eval_vision_scenario_step(
            VISION_SCENARIO_SPECS['vis-07-knockdown-getup'],
            pelvis_xy=np.array([3.0, 0.0]), c_h=1.0, s_h=0.0,
            origin_xy=np.array([0.0, 0.0]), origin_ch=1.0, origin_sh=0.0, wp_idx=0, sim_tick=150,
        )
        self.assertEqual(float(info_sw['gaze_cue'][3]), 1.0)
        _, _, info_fin, _ = eval_vision_scenario_step(
            VISION_SCENARIO_SPECS['vis-07-knockdown-getup'],
            pelvis_xy=np.array([15.0, 0.0]), c_h=1.0, s_h=0.0,
            origin_xy=np.array([0.0, 0.0]), origin_ch=1.0, origin_sh=0.0, wp_idx=1,
        )
        self.assertTrue(info_fin['at_finish'])

    def test_stage14_so3_yaw_continuity_zero_linvel_postural_shunt_and_vision_hidden(self):
        import math
        from human_fly.axis_symmetry import pelvis_heading_cs
        from human_fly.flywire_dac_policy import to_yaw_invariant_raw

        # 1. Singularity-free 360-deg pitch x 360-deg yaw continuity of pelvis_heading_cs & to_yaw_invariant_raw!
        raw_base = torch.randn((1, 2304), dtype=torch.float32) * 0.1
        for pitch_deg in range(0, 360, 15):
            p = math.radians(pitch_deg)
            cp, sp = math.cos(p), math.sin(p)
            # Ry(pitch): col0=(cp, 0, -sp), col1=(0, 1, 0)
            r0 = raw_base.clone()
            r0[0, 1], r0[0, 3], r0[0, 5] = cp, 0.0, -sp
            r0[0, 2], r0[0, 4], r0[0, 6] = 0.0, 1.0, 0.0
            inv0 = to_yaw_invariant_raw(r0)
            for yaw_deg in (45, 90, 135, 180, -110):
                y = math.radians(yaw_deg)
                cy, sy = math.cos(y), math.sin(y)
                ry = r0.clone()
                ry[0, 1] = cy * r0[0, 1] - sy * r0[0, 3]
                ry[0, 3] = sy * r0[0, 1] + cy * r0[0, 3]
                ry[0, 2] = cy * r0[0, 2] - sy * r0[0, 4]
                ry[0, 4] = sy * r0[0, 2] + cy * r0[0, 4]
                for b in (86, 89, 2271, 2274, 2277, 2280, 2283, 2286):
                    ry[0, b] = cy * r0[0, b] - sy * r0[0, b + 1]
                    ry[0, b + 1] = sy * r0[0, b] + cy * r0[0, b + 1]
                inv_y = to_yaw_invariant_raw(ry)
                self.assertLess(float((inv_y - inv0).abs().max()), 1e-4)
                ch, sh = pelvis_heading_cs(ry)
                self.assertAlmostEqual(float(torch.hypot(ch, sh)), 1.0, places=5)

        # 2. zero_oracle_linvel=True gives BIT-EXACT 0.0 diff when raw[..., 86:89] = +/-999.0
        pol_z = build_flywire_dac_policy(
            ref_ckpt=SKILL_V3_CKPT, dac_config_path=DEFAULT_DAC_CONFIG, arithmetic='dense',
            terrain_dim=48, yaw_invariant_prop=True, zero_oracle_linvel=True,
            postural_shunt=True, vision_hidden=256, seed=99,
        ).eval()
        pol_zs = build_flywire_dac_policy(
            ref_ckpt=SKILL_V3_CKPT, dac_config_path=DEFAULT_DAC_CONFIG, arithmetic='sparse',
            terrain_dim=48, yaw_invariant_prop=True, zero_oracle_linvel=True,
            postural_shunt=True, vision_hidden=256, seed=99,
        ).eval()
        u_bin, _, _ = pol_z.codec.encode_cmd4(torch.tensor([[1.05, 0.0, 0.0, 0.0]], dtype=torch.float32))
        raw_a = torch.randn((1, 2304), dtype=torch.float32) * 0.1
        raw_a[0, 1], raw_a[0, 2], raw_a[0, 3], raw_a[0, 4] = 1.0, 0.0, 0.0, 1.0
        raw_b = raw_a.clone()
        raw_b[0, 86:89] = torch.tensor([999.0, -999.0, 999.0])
        terr = torch.randn((1, 48), dtype=torch.float32) * 0.1
        vis = torch.randn((1, VISION_DIM), dtype=torch.float32) * 0.2
        with torch.inference_mode():
            ya, _ = pol_z.step(raw_a, u_binary=u_bin, terrain_obs=terr, optogenetic_clamp=True)
            yb, _ = pol_z.step(raw_b, u_binary=u_bin, terrain_obs=terr, optogenetic_clamp=True)
            ys, _ = pol_zs.step(raw_a, u_binary=u_bin, terrain_obs=terr, optogenetic_clamp=True)
            yv_d, _ = pol_z.step(raw_a, vision_obs=vis, terrain_obs=terr, optogenetic_clamp=False, binary_ste=True)
            yv_s, _ = pol_zs.step(raw_a, vision_obs=vis, terrain_obs=terr, optogenetic_clamp=False, binary_ste=True)
        self.assertEqual(float((ya - yb).abs().max()), 0.0)
        self.assertLess(float((ya - ys).abs().max()), 1e-4)
        self.assertLess(float((yv_d - yv_s).abs().max()), 1e-4)

        # 3. Checkpoint save/load roundtrip preserves zero_oracle_linvel, postural_shunt & vision_hidden=256!
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'dac_s14.pt'
            save_flywire_dac_checkpoint(pol_z, p, phase='vision_s5p2', iteration=5, steps=512)
            pol_ld = load_flywire_dac_policy(p, arithmetic='sparse').eval()
            self.assertTrue(pol_ld.zero_oracle_linvel)
            self.assertTrue(pol_ld.postural_shunt)
            self.assertEqual(pol_ld.vision_hidden, 256)
            with torch.inference_mode():
                y_ld, _ = pol_ld.step(raw_b, vision_obs=vis, terrain_obs=terr, optogenetic_clamp=False, binary_ste=True)
            self.assertLess(float((y_ld - yv_d).abs().max()), 1e-4)


if __name__ == '__main__':
    unittest.main()
