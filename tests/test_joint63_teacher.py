"""Unit tests for scripts/train_joint63_teacher.py."""
import math
import unittest
import torch

from scripts.train_joint63_teacher import (
    BRAKE_BIAS,
    COMPACT_TEMP_DIM,
    JOINT_DIM,
    REC_DIM,
    SKEL_DIM,
    Joint63Critic,
    Joint63Teacher,
    build_joint63_basis,
    build_unit_synergy_basis,
    compute_skeletal_ema_step,
    initial_joint63_rec_std,
    joint63_ppo_update,
    step_joint63_hold,
)
from scripts.train_standalone_teacher import PRIV_OBS_RAW_DIM, diag_log_prob


def _calm_obs(batch: int = 8) -> torch.Tensor:
    obs = torch.zeros((batch, PRIV_OBS_RAW_DIM), dtype=torch.float32)
    obs[:, 1] = 1.0
    obs[:, 6] = 1.0
    obs[:, 86] = 1.0
    obs[:, 2301] = 1.0
    return obs


class Joint63TeacherTests(unittest.TestCase):
    def test_build_joint63_and_unit_synergy_basis(self):
        torch.manual_seed(5)
        w_true = torch.randn((256, 32)) * 0.2
        modes = torch.linalg.qr(torch.randn((138, 32)), mode='reduced')[0]
        u_mean_gt = torch.randn(138) * 0.2
        u_samples = u_mean_gt.unsqueeze(0) + w_true @ modes.T
        assert float(u_samples.min()) > -1.6 and float(u_samples.max()) < 1.8
        basis31 = torch.randn((31, 138)) * 0.3

        u_mean, q = build_joint63_basis(u_samples, basis31)
        self.assertEqual(u_mean.shape, (138,))
        self.assertEqual(q.shape, (138, JOINT_DIM))
        ortho_err = float((q.T @ q - torch.eye(JOINT_DIM)).abs().max())
        self.assertLess(ortho_err, 1e-4)

        z = (u_samples - u_mean.unsqueeze(0)) @ q
        recon = u_mean.unsqueeze(0) + z @ q.T
        self.assertLess(float((recon - u_samples).abs().max()), 1e-2)

        # Unit-norm synergy basis preserves exact zero leg norm on pure-arm rows (21:31)
        b31_dec = torch.zeros((31, 138))
        b31_dec[:12, :44] = torch.randn((12, 44)) * 2.0
        b31_dec[12:21, 44:90] = torch.randn((9, 46)) * 2.0
        b31_dec[21:31, 90:138] = torch.randn((10, 48)) * 2.0
        b_syn = build_unit_synergy_basis(b31_dec)
        self.assertEqual(b_syn.shape, (31, 138))
        self.assertAlmostEqual(float(b_syn.norm(dim=1).mean()), 1.0, places=5)
        self.assertEqual(float(b_syn[21:31, :44].norm()), 0.0)
        std = initial_joint63_rec_std()
        self.assertEqual(std.shape, (REC_DIM,))
        self.assertAlmostEqual(float(std[21:31].mean()), 0.80, places=5)
        self.assertAlmostEqual(float(std[31:33].mean()), 0.45, places=5)

    def test_compute_skeletal_ema_step_reset_invariance_and_step(self):
        torch.manual_seed(11)
        mean = torch.zeros(2289)
        scale = torch.ones(2289)
        obs_a = _calm_obs(4)
        obs_a[:, :SKEL_DIM] = torch.randn((4, SKEL_DIM)) * 0.5
        obs_a[:, 2271:2314] = torch.randn((4, 43)) * 0.2
        obs_b = obs_a.clone()
        obs_b[:, 171:2271] = torch.randn((4, 2100)) * 6.0  # pure tendon noise

        ema0 = torch.randn((4, SKEL_DIM))
        valid0 = torch.zeros(4)  # reset tick -> d_skel must be 0 regardless of stale ema0
        f_a, next_ema_a, next_val_a = compute_skeletal_ema_step(obs_a, mean, scale, ema0, valid0)
        f_b, _, _ = compute_skeletal_ema_step(obs_b, mean, scale, ema0, valid0)
        self.assertEqual(f_a.shape, (4, COMPACT_TEMP_DIM))
        self.assertTrue(torch.equal(f_a, f_b))
        self.assertEqual(float(f_a[:, -SKEL_DIM:].abs().max()), 0.0)
        self.assertTrue(torch.equal(next_val_a, torch.ones(4)))

        obs1 = obs_a.clone()
        obs1[:, :SKEL_DIM] += 0.4
        f1, _, _ = compute_skeletal_ema_step(obs1, mean, scale, next_ema_a, next_val_a)
        self.assertGreater(float(f1[:, -SKEL_DIM:].abs().min()), 0.3)

    def test_res33_compose_hold_and_legacy_load(self):
        torch.manual_seed(17)
        q = torch.linalg.qr(torch.randn((138, JOINT_DIM)), mode='reduced')[0]
        b31 = torch.zeros((31, 138))
        b31[:12, :44] = torch.randn((12, 44))
        b31[12:31, 44:138] = torch.randn((19, 94))
        b_syn = build_unit_synergy_basis(b31)
        u_mean = torch.zeros(138)
        teacher = Joint63Teacher(torch.zeros(2289), torch.ones(2289), u_mean, q, b_syn).eval()

        # Verify compose_u calm exact match, default z=0 brake=sigmoid(-2.4), and split leg brake +6
        u_walk = torch.ones((2, 138))
        is_rec = torch.tensor([False, True])
        z0 = torch.zeros((2, REC_DIM))
        u0 = teacher.compose_u(u_walk, z0, is_rec)
        self.assertTrue(torch.equal(u0[0], u_walk[0]))
        a0 = 1.0 / (1.0 + math.exp(-BRAKE_BIAS))
        self.assertLess(float((u0[1] - (1.0 - a0) * u_walk[1]).abs().max()), 1e-5)

        z_brk = torch.zeros((2, REC_DIM))
        z_brk[:, 31] = 6.0  # leg brake ON (>97% toward u_mean=0), upper brake stays at default (~8.3%)
        u_brk = teacher.compose_u(u_walk, z_brk, torch.tensor([True, True]))
        self.assertLess(float(u_brk[0, :44].max()), 0.05)
        self.assertGreater(float(u_brk[0, 44:].min()), 0.90)

        # Verify step_joint63_hold: zero residual on calm (~is_rec), held 33-D residual on recovery
        feat = torch.randn((2, COMPACT_TEMP_DIM))
        mz_r, ls_r = teacher.rec_dist_params_from_feat(feat)
        self.assertEqual(mz_r.shape, (2, REC_DIM))
        self.assertEqual(float(mz_r.abs().max()), 0.0)
        hold_rem = torch.zeros(2)
        held_z = torch.zeros((2, REC_DIM))
        mz1 = torch.ones((2, REC_DIM))
        z1, dec1, lp1, hold_rem, held_z = step_joint63_hold(
            torch.tensor([False, True]), hold_rem, held_z, mz1, ls_r, hold_ticks=2, deterministic=False,
        )
        self.assertEqual(float(z1[0].abs().max()), 0.0)
        self.assertFalse(torch.equal(z1[1], mz1[1]))
        self.assertEqual(dec1.tolist(), [False, True])
        self.assertEqual(hold_rem.tolist(), [0.0, 1.0])
        self.assertEqual(float(lp1[0]), 0.0)
        self.assertNotEqual(float(lp1[1]), 0.0)

        mz2 = torch.full((2, REC_DIM), 5.0)
        z2, dec2, _, hold_rem, held_z = step_joint63_hold(
            torch.tensor([False, True]), hold_rem, held_z, mz2, ls_r, hold_ticks=2, deterministic=True,
        )
        self.assertEqual(dec2.tolist(), [False, False])
        self.assertEqual(hold_rem.tolist(), [0.0, 0.0])
        self.assertTrue(torch.equal(z2[1], z1[1]))
        self.assertEqual(float(z2[0].abs().max()), 0.0)

        # Verify legacy single-head 63-D teacher-dagger.pt state_dict loading
        legacy_sd = {
            k: v for k, v in teacher.state_dict().items()
            if k in ('mean', 'scale', 'u_mean', 'basis_q') or k.startswith('trunk.') or k.startswith('z_head.')
        }
        legacy_sd['rec_log_std'] = torch.zeros(JOINT_DIM)
        t2 = Joint63Teacher(torch.zeros(2289), torch.ones(2289), u_mean, q, b_syn).eval()
        sd_walk = {
            k: v for k, v in legacy_sd.items()
            if k in ('mean', 'scale', 'u_mean', 'basis_q') or k.startswith('trunk.') or k.startswith('z_head.')
        }
        t2.load_state_dict(sd_walk, strict=False)
        self.assertEqual(t2.rec_log_std.shape, (REC_DIM,))

    def test_res33_ppo_kl_stability_16_minibatches(self):
        torch.manual_seed(29)
        q = torch.linalg.qr(torch.randn((138, JOINT_DIM)), mode='reduced')[0]
        b31 = torch.zeros((31, 138))
        b31[:12, :44] = torch.randn((12, 44))
        b31[12:31, 44:138] = torch.randn((19, 94))
        b_syn = build_unit_synergy_basis(b31)
        mean = torch.zeros(2289)
        scale = torch.ones(2289)

        teacher = Joint63Teacher(mean, scale, torch.zeros(138), q, b_syn)
        critic = Joint63Critic(mean, scale)
        for p in teacher.trunk.parameters():
            p.requires_grad_(False)
        for p in teacher.z_head.parameters():
            p.requires_grad_(False)
        popt = torch.optim.Adam(teacher.rec_parameters(), lr=3.0e-4)

        obs = _calm_obs(16)
        v = critic(obs)
        self.assertEqual(v.shape, (16,))

        # Realistic 16-minibatch batch (n_dec = 8192, minibatch = 512) matching first L4 actor iter
        n_dec = 8192
        feat = torch.randn((n_dec, COMPACT_TEMP_DIM)) * 0.5
        is_dec_rec = torch.ones(n_dec, dtype=torch.bool)
        with torch.no_grad():
            mz, ls = teacher.rec_dist_params_from_feat(feat)
            z = mz + torch.exp(ls) * torch.randn_like(mz)
            old_lp = diag_log_prob(mz, ls, z)
        adv = torch.randn(n_dec)

        walk_trunk_before = [p.detach().clone() for p in teacher.trunk.parameters()]
        walk_head_before = [p.detach().clone() for p in teacher.z_head.parameters()]
        rec_head_before = teacher.rec_z_head.weight.detach().clone()

        st = joint63_ppo_update(
            teacher, popt, feat, z, old_lp, adv, is_dec_rec,
            calm_anchor_w=0.0, epochs=4, minibatch=512, clip=0.20, target_kl=0.06, lr_mult=1.0, base_lr=3.0e-4,
        )
        self.assertEqual(st['reverted'], 0)
        self.assertGreaterEqual(st['actor_steps'], 2)
        self.assertLess(st['kl'], 0.12)
        self.assertGreater(st['kl'], 0.0)
        for p_now, p_prev in zip(teacher.trunk.parameters(), walk_trunk_before):
            self.assertTrue(torch.equal(p_now.detach(), p_prev))
        for p_now, p_prev in zip(teacher.z_head.parameters(), walk_head_before):
            self.assertTrue(torch.equal(p_now.detach(), p_prev))
        self.assertGreater(float((teacher.rec_z_head.weight.detach() - rec_head_before).abs().max()), 0.0)
        self.assertTrue(all(torch.isfinite(p).all() for p in teacher.parameters()))


if __name__ == '__main__':
    unittest.main()
