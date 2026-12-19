"""Unit tests for scripts/train_hybrid_teacher.py."""
import unittest
import torch

from scripts.train_hybrid_teacher import (
    GatedTakeoverPrivTeacher,
    PRIV_OBS_RAW_DIM,
    diag_log_prob,
    hybrid_ppo_update,
    is_recovery_state_v3,
)


def _calm_obs(batch: int = 8) -> torch.Tensor:
    obs = torch.zeros((batch, PRIV_OBS_RAW_DIM), dtype=torch.float32)
    obs[:, 1] = 1.0
    obs[:, 6] = 1.0
    obs[:, 86] = 1.0
    obs[:, 2301] = 1.0
    return obs


class HybridTeacherTests(unittest.TestCase):
    def test_zero_init_calm_bit_exact_and_recovery_zero_cocontraction(self):
        teacher = GatedTakeoverPrivTeacher(torch.zeros(2289), torch.ones(2289)).eval()
        obs_calm = _calm_obs(6)
        self.assertFalse(bool(is_recovery_state_v3(obs_calm).any()))

        u_base = torch.randn((6, 138))
        u_base[:, 44:90] = 0.0  # relaxed arms
        out_calm = teacher(obs_calm, u_base)
        self.assertTrue(torch.equal(out_calm, u_base))

        # Recovery state via head_neck hit and slow forward speed
        obs_rec = _calm_obs(4)
        obs_rec[:, 2304:2306] = torch.tensor([-120.0, 40.0])
        obs_rec[:, 2313] = 1.0
        obs_rec[:, 86] = 0.30
        is_rec = is_recovery_state_v3(obs_rec)
        self.assertTrue(bool(is_rec.all()))

        u_base_rec = torch.randn((4, 138))
        u_base_rec[:, 10:20] = 0.0
        u_rec, _, alpha, u_res = teacher.recovery_params(obs_rec, u_base_rec)
        self.assertAlmostEqual(float(alpha.mean()), float(torch.sigmoid(torch.tensor(-4.0))), places=4)
        self.assertEqual(float(u_res.abs().max()), 0.0)
        # Zero base excitation channels stay exactly zero (zero cocontraction at init)
        self.assertEqual(float(u_rec[:, 10:20].abs().max()), 0.0)
        out_rec = teacher(obs_rec, u_base_rec)
        self.assertTrue(torch.allclose(out_rec, 0.9820138 * u_base_rec, atol=1e-4))

    def test_full_takeover_override_from_negative_u_base(self):
        teacher = GatedTakeoverPrivTeacher(torch.zeros(2289), torch.ones(2289)).eval()
        obs_rec = _calm_obs(4)
        obs_rec[:, 2304] = -180.0
        u_base = torch.full((4, 138), -2.4)

        with torch.no_grad():
            teacher.alpha_head.bias.fill_(8.0)   # alpha ~ 0.9997
            teacher.res_head.bias.fill_(1.8)     # u_res ~ +1.64

        out = teacher(obs_rec, u_base)
        self.assertGreater(float(out.min()), 1.4)

        # Still bit-exact u_base on calm states despite active heads
        obs_calm = _calm_obs(4)
        self.assertTrue(torch.equal(teacher(obs_calm, u_base), u_base))

    def test_hybrid_ppo_update_active_only_finite_and_safe(self):
        torch.manual_seed(23)
        teacher = GatedTakeoverPrivTeacher(torch.zeros(2289), torch.ones(2289))
        popt = torch.optim.Adam(teacher.parameters(), lr=5e-5)

        B = 2048
        obs = _calm_obs(B)
        is_rec = torch.zeros(B, dtype=torch.bool)
        is_rec[:B // 2] = True
        obs[:B // 2, 2304] = -80.0
        obs[:B // 2, 86] = 0.40
        obs[:B // 2, :2289] = 0.25 * torch.randn((B // 2, 2289))
        self.assertTrue(torch.equal(is_recovery_state_v3(obs), is_rec))

        u_base = torch.randn((B, 138))
        with torch.no_grad():
            u_rec, ls, _, _ = teacher.recovery_params(obs, u_base)
            u_samp = u_rec + torch.exp(ls) * torch.randn_like(u_rec)
            u = torch.where(is_rec.unsqueeze(-1), u_samp, u_base)
            old_lp = torch.where(is_rec, diag_log_prob(u_rec, ls, u_samp), torch.zeros(B))
        adv = torch.randn(B)

        st = hybrid_ppo_update(
            teacher, popt, obs, u_base, u, old_lp, adv, is_rec,
            epochs=4, minibatch=1024, clip=0.20, target_kl=0.025, lr_mult=1.0, base_lr=5e-5,
        )
        self.assertGreater(st['actor_steps'], 0)
        self.assertEqual(st['reverted'], 0)
        self.assertLess(st['clipfrac'], 0.35)
        self.assertGreater(st['alpha_mean'], 0.0)
        self.assertTrue(all(torch.isfinite(p).all() for p in teacher.parameters()))
        self.assertTrue(torch.equal(teacher(obs[B // 2:], u_base[B // 2:]), u_base[B // 2:]))


if __name__ == '__main__':
    unittest.main()
