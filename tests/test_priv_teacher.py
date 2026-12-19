"""Unit tests for scripts/train_priv_teacher.py (CPU checks for features, gate, desat, and active block PPO)."""
import unittest
import torch

from scripts.gpu_synergy_dapg import BlockSynergyDistribution
from scripts.train_priv_teacher import (
    PRIV_FEAT_DIM,
    PRIV_OBS_RAW_DIM,
    RIB_IDX,
    PrivilegedRecoveryTeacher,
    active_ppo_update,
    build_anatomical_synergies,
    build_group_iso_std,
    compute_priv_features,
    is_recovery_state,
    soft_desaturate_base,
)


def _calm_obs(batch: int = 4, dtype=torch.float32) -> torch.Tensor:
    obs = torch.zeros((batch, PRIV_OBS_RAW_DIM), dtype=dtype)
    # Heading forward (+x): c = r00 = 1.0, s = r10 = 0.0, upright r21 = 1.0
    obs[:, 1] = 1.0
    obs[:, 3] = 0.0
    obs[:, 6] = 1.0
    # Forward walking velocity matching command (1.0, 0.0)
    obs[:, 86] = 1.0
    obs[:, 87] = 0.0
    obs[:, 2301] = 1.0
    obs[:, 2302] = 0.0
    return obs


class PrivTeacherTests(unittest.TestCase):
    def test_compute_priv_features_shape_finite_and_heading_rotation(self):
        obs = _calm_obs(3)
        # World 1 turned 90 deg left (c=0, s=1); world force +Fy = 100 N should map to +f_fwd = +1.0
        obs[1, 1] = 0.0
        obs[1, 3] = 1.0
        obs[1, 2304:2306] = torch.tensor([0.0, 100.0])
        obs[1, 2307:2309] = torch.tensor([0.0, 50.0])
        obs[1, 2310:2313] = torch.tensor([1.0, 0.0, 0.0])

        mean = torch.zeros(2289)
        scale = torch.ones(2289)
        feat = compute_priv_features(obs, mean, scale)
        self.assertEqual(feat.shape, (3, PRIV_FEAT_DIM))
        self.assertTrue(torch.isfinite(feat).all())
        # Last 4 entries of biomech: (f_fwd, f_lat, i_fwd, i_lat)
        self.assertAlmostEqual(float(feat[1, -4]), 1.0, places=5)
        self.assertAlmostEqual(float(feat[1, -3]), 0.0, places=5)
        self.assertAlmostEqual(float(feat[1, -2]), 1.0, places=5)
        self.assertAlmostEqual(float(feat[1, -1]), 0.0, places=5)

    def test_is_recovery_state_zero_lag_triggers(self):
        obs = _calm_obs(4)
        obs[0, 87] = -0.52  # normal calm lateral sway should NOT trigger
        self.assertFalse(bool(is_recovery_state(obs).any()))

        obs_f = _calm_obs(1)
        obs_f[0, 2304] = -15.0  # live shove force fx = -15 N
        self.assertTrue(bool(is_recovery_state(obs_f)[0]))

        obs_imp = _calm_obs(1)
        obs_imp[0, 2307] = -4.0  # impulse = 4.0 N*s
        self.assertTrue(bool(is_recovery_state(obs_imp)[0]))

        obs_vx = _calm_obs(1)
        obs_vx[0, 86] = 0.50  # forward speed drop < 0.56
        self.assertTrue(bool(is_recovery_state(obs_vx)[0]))

        obs_vy = _calm_obs(1)
        obs_vy[0, 87] = -0.75  # severe lateral velocity |vy| > 0.68
        self.assertTrue(bool(is_recovery_state(obs_vy)[0]))

    def test_zero_init_calm_identity_and_desaturation(self):
        torch.manual_seed(0)
        mean = torch.zeros(2289)
        scale = torch.ones(2289)
        teacher = PrivilegedRecoveryTeacher(mean, scale)

        obs = _calm_obs(2)
        obs[1, 2304] = -80.0  # world 1 is pushed -> recovery active

        u_base = torch.randn((2, 138))
        u_base[:, 46:50] = -2.5  # relaxed shoulder muscles
        u_base[:, list(RIB_IDX)] = -2.8

        # At zero-init, BOTH ~is_rec and is_rec equal u_base bit-for-bit (no cocontraction clamping)
        with torch.no_grad():
            out = teacher(obs, u_base)
        self.assertEqual(float((out[0] - u_base[0]).abs().max()), 0.0)
        self.assertEqual(float((out[1] - u_base[1]).abs().max()), 0.0)

        # With non-zero final weights, is_rec moves while ~is_rec stays bit-exact u_base
        teacher.net[-1].bias.data.fill_(0.5)
        with torch.no_grad():
            out2 = teacher(obs, u_base)
        self.assertEqual(float((out2[0] - u_base[0]).abs().max()), 0.0)
        self.assertGreater(float((out2[1] - u_base[1]).abs().min()), 0.1)

    def test_filtered_active_block_synergy_ppo_and_kl(self):
        torch.manual_seed(11)
        mean = torch.zeros(2289)
        scale = torch.ones(2289)
        teacher = PrivilegedRecoveryTeacher(mean, scale)
        popt = torch.optim.Adam(teacher.parameters(), lr=2e-4)

        iso_std = build_group_iso_std(sigma_scale=1.0)
        syn_basis = build_anatomical_synergies()
        self.assertEqual(syn_basis.shape, (14, 138))
        dist = BlockSynergyDistribution(iso_std, syn_basis, syn_std=0.60, calm_syn_std=0.0, block_len=4, calm_iso_scale=1.0)
        dist.start_rollout(3, torch.device('cpu'), torch.float32)

        t_steps, n_worlds = 8, 3
        obs_seq, u_seq, soft_seq, rec_seq, uid_seq = [], [], [], [], []
        u_base = torch.full((n_worlds, 138), -2.3)
        u_soft = soft_desaturate_base(u_base)

        with torch.no_grad():
            for t in range(t_steps):
                obs_t = _calm_obs(n_worlds) + 0.1 * torch.randn((n_worlds, PRIV_OBS_RAW_DIM))
                obs_t[:, 1], obs_t[:, 3], obs_t[:, 6] = 1.0, 0.0, 1.0
                obs_t[:, 86], obs_t[:, 87], obs_t[:, 91] = 1.0, 0.0, 0.0
                obs_t[:, 2301], obs_t[:, 2302] = 1.0, 0.0
                obs_t[:, 2304:2310] = 0.0
                # Alternating calm and pushed frames per world
                is_rec_pattern = torch.tensor([t in (1, 2, 3, 6, 7), t in (0, 1, 4, 5), t >= 3], dtype=torch.bool)
                obs_t[is_rec_pattern, 2304] = -60.0
                is_rec = is_recovery_state(obs_t)
                u_mean = torch.where(is_rec[:, None], u_soft + teacher.delta(obs_t), u_base)
                u_samp, uid = dist.sample_step(u_mean, raw=obs_t, force_active=torch.ones_like(is_rec))
                calm_idx = torch.nonzero(~is_rec).flatten()
                if len(calm_idx):
                    dist.reset_worlds(calm_idx)
                u_exec = torch.where(is_rec[:, None], u_samp, u_base)
                uid_exec = torch.where(is_rec, uid, torch.full_like(uid, -1))
                if t == 4:
                    dist.reset_worlds(torch.tensor([2]))

                obs_seq.append(obs_t)
                u_seq.append(u_exec)
                soft_seq.append(u_soft)
                rec_seq.append(is_rec)
                uid_seq.append(uid_exec)

        obs_f = torch.stack(obs_seq, dim=0).reshape(-1, PRIV_OBS_RAW_DIM)
        u_f = torch.stack(u_seq, dim=0).reshape(-1, 138)
        soft_f = torch.stack(soft_seq, dim=0).reshape(-1, 138)
        rec_f = torch.stack(rec_seq, dim=0).reshape(-1)
        uid_f = torch.stack(uid_seq, dim=0).reshape(-1)
        adv_f = torch.randn(len(obs_f))

        # Exact block_kl identity & strict positivity check
        with torch.no_grad():
            active_idx = torch.nonzero(uid_f >= 0).flatten()
            b_loc, b_val, _ = BlockSynergyDistribution.pack_blocks(uid_f[active_idx], dist.block_len)
            b_fidx = active_idx[b_loc]
            cm_b = torch.zeros_like(b_val)
            vf = b_fidx[b_val]
            m_b = torch.zeros((len(b_fidx), dist.block_len, 138))
            m_b[b_val] = soft_f[vf] + teacher.delta(obs_f[vf])
            kl_zero = dist.block_kl(m_b, m_b, cm_b, b_val)
            self.assertLess(float(kl_zero.abs().max()), 1e-6)
            kl_pos = dist.block_kl(m_b, m_b + 0.05, cm_b, b_val)
            self.assertTrue(bool((kl_pos > 0.0).all()))

        w_before = teacher.net[-1].weight.detach().clone()
        stats = active_ppo_update(
            teacher, popt, dist, obs_f, u_f, soft_f, rec_f, uid_f, adv_f,
            epochs=2, minibatch=16, clip=0.20, target_kl=0.50, lr_mult=1.0, base_lr=2e-4,
        )
        self.assertGreater(stats['actor_steps'], 0)
        self.assertGreater(stats['kl'], 0.0)
        self.assertGreater(float((teacher.net[-1].weight.detach() - w_before).abs().max()), 0.0)


if __name__ == '__main__':
    unittest.main()
