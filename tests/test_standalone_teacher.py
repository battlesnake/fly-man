"""Unit tests for scripts/train_standalone_teacher.py (CPU checks for v3 features, KL, PPO, and aux)."""
import unittest
import numpy as np
import torch

from scripts.train_standalone_teacher import (
    CALM_LOG_STD,
    PRIV_FEAT_DIM,
    PRIV_OBS_RAW_DIM,
    StandalonePrivTeacher,
    _schedule_aux_v3,
    compute_priv_features_v3,
    diag_kl,
    diag_log_prob,
    standalone_ppo_update,
)


def _calm_obs_v3(batch: int = 4) -> torch.Tensor:
    obs = torch.zeros((batch, PRIV_OBS_RAW_DIM), dtype=torch.float32)
    obs[:, 1] = 1.0
    obs[:, 6] = 1.0
    obs[:, 86] = 1.0
    obs[:, 2301] = 1.0
    return obs


class StandaloneTeacherTests(unittest.TestCase):
    def test_priv_features_v3_head_onehot_and_yaw_rotation(self):
        obs = _calm_obs_v3(3)
        obs[1, 1] = 0.0
        obs[1, 3] = 1.0
        obs[1, 2304:2306] = torch.tensor([0.0, 200.0])
        obs[1, 2307:2309] = torch.tensor([0.0, 25.0])
        obs[1, 2310:2314] = torch.tensor([0.0, 0.0, 0.0, 1.0])  # head_neck

        feat = compute_priv_features_v3(obs, torch.zeros(2289), torch.ones(2289))
        self.assertEqual(feat.shape, (3, PRIV_FEAT_DIM))
        self.assertTrue(torch.isfinite(feat).all())
        self.assertAlmostEqual(float(feat[1, -4]), 2.0, places=5)
        self.assertAlmostEqual(float(feat[1, -3]), 0.0, places=5)
        self.assertAlmostEqual(float(feat[1, -2]), 0.5, places=5)
        self.assertAlmostEqual(float(feat[1, -1]), 0.0, places=5)
        self.assertEqual(feat[1, 2310:2314].tolist(), [0.0, 0.0, 0.0, 1.0])

    def test_diag_log_prob_and_kl_match_pytorch_normal(self):
        torch.manual_seed(5)
        m0 = torch.randn((8, 138))
        ls0 = -1.5 + 0.5 * torch.rand(138)
        m1 = m0 + 0.08 * torch.randn((8, 138))
        ls1 = ls0 + 0.04 * torch.randn(138)
        u = m0 + torch.exp(ls0) * torch.randn_like(m0)

        lp = diag_log_prob(m0, ls0, u)
        lp_ref = torch.distributions.Normal(m0, torch.exp(ls0)).log_prob(u).sum(dim=-1)
        self.assertLess(float((lp - lp_ref).abs().max()), 1e-4)

        kl = diag_kl(m0, ls0, m1, ls1)
        kl_ref = torch.distributions.kl_divergence(
            torch.distributions.Normal(m0, torch.exp(ls0)),
            torch.distributions.Normal(m1, torch.exp(ls1)),
        ).sum(dim=-1)
        self.assertLess(float((kl - kl_ref).abs().max()), 1e-5)

    def test_standalone_ppo_update_updates_weights_and_log_std(self):
        torch.manual_seed(17)
        teacher = StandalonePrivTeacher(torch.zeros(2289), torch.ones(2289))
        popt = torch.optim.Adam(teacher.parameters(), lr=2e-5)
        B = 64
        obs = torch.randn((B, PRIV_OBS_RAW_DIM))
        with torch.no_grad():
            m, ls = teacher.dist_params(obs)
            u = m + torch.exp(ls) * torch.randn_like(m)
            old_lp = diag_log_prob(m, ls, u)
        adv = torch.randn(B)

        w_before = teacher.net[-1].weight.detach().clone()
        ls_before = teacher.log_std.detach().clone()
        st = standalone_ppo_update(
            teacher, popt, obs, u, old_lp, adv,
            epochs=2, minibatch=64, clip=0.20, target_kl=0.50, lr_mult=1.0, base_lr=2e-5,
        )
        self.assertGreater(st['actor_steps'], 0)
        self.assertGreater(st['kl'], 0.0)
        self.assertTrue(torch.isfinite(teacher.net[-1].weight).all())
        self.assertGreater(float((teacher.net[-1].weight.detach() - w_before).abs().max()), 0.0)
        self.assertGreater(float((teacher.log_std.detach() - ls_before).abs().max()), 0.0)

    def test_schedule_aux_v3_marks_all_four_bodies_and_impulse(self):
        force = np.zeros((40, 3), dtype=np.float64)
        bodies = ['thoracic1'] * 40
        force[5:10, 0] = -250.0
        bodies[5:10] = ['head_neck'] * 5
        force[15:20, 1] = 180.0
        bodies[15:20] = ['humerus_l'] * 5
        force[25:28, 0] = 200.0
        bodies[25:28] = ['humerus_r'] * 3
        rimp, conv, boh = _schedule_aux_v3(force, bodies, dt=0.02)
        self.assertEqual(boh[7].tolist(), [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(boh[17].tolist(), [0.0, 1.0, 0.0, 0.0])
        self.assertEqual(boh[26].tolist(), [0.0, 0.0, 1.0, 0.0])
        self.assertEqual(boh[0].tolist(), [0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(float(rimp[9, 0]), -250.0 * 5 * 0.02, places=3)
        self.assertGreater(float(conv[8]), 0.5)

    def test_dist_params_state_dependent_calm_vs_recovery_std(self):
        teacher = StandalonePrivTeacher(torch.zeros(2289), torch.ones(2289))
        obs = _calm_obs_v3(2)
        obs[1, 2304] = 80.0  # recovery trigger via horizontal push force
        _, ls = teacher.dist_params(obs)
        self.assertEqual(ls.shape, (2, 138))
        self.assertTrue(torch.allclose(ls[0], torch.full((138,), CALM_LOG_STD)))
        expected_rec = teacher.log_std.detach().clamp(-2.5, -0.35)
        self.assertTrue(torch.allclose(ls[1], expected_rec))

    def test_standalone_ppo_update_with_calm_anchor(self):
        torch.manual_seed(23)
        teacher = StandalonePrivTeacher(torch.zeros(2289), torch.ones(2289))
        popt = torch.optim.Adam(teacher.parameters(), lr=1e-5)
        obs = torch.cat([torch.randn((32, PRIV_OBS_RAW_DIM)), _calm_obs_v3(32)], dim=0)
        with torch.no_grad():
            m, ls = teacher.dist_params(obs)
            u = m + torch.exp(ls) * torch.randn_like(m)
            old_lp = diag_log_prob(m, ls, u)
        adv = torch.randn(64)
        calm_obs = _calm_obs_v3(16).half()
        calm_u = torch.zeros((16, 138), dtype=torch.float32)

        w_before = teacher.net[-1].weight.detach().clone()
        st = standalone_ppo_update(
            teacher, popt, obs, u, old_lp, adv,
            epochs=2, minibatch=32, clip=0.20, target_kl=0.50, lr_mult=1.0, base_lr=1e-5,
            calm_obs=calm_obs, calm_u=calm_u, calm_anchor=0.10, calm_batch=8,
        )
        self.assertEqual(st['reverted'], 0)
        self.assertGreater(st['actor_steps'], 0)
        self.assertTrue(torch.isfinite(teacher.net[-1].weight).all())
        self.assertGreater(float((teacher.net[-1].weight.detach() - w_before).abs().max()), 0.0)


if __name__ == '__main__':
    unittest.main()
