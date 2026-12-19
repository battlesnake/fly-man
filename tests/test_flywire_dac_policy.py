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


if __name__ == '__main__':
    unittest.main()
