"""Unit tests for SynergyDistribution Woodbury log-likelihoods and CriticV2."""
import unittest
import torch

from scripts.gpu_mixed_cem_harvest import build_knot_weights
from scripts.gpu_synergy_dapg import BlockSynergyDistribution, StateGatedSynergyDistribution, SynergyDistribution, _is_calm_obs


class SynergyDapgTests(unittest.TestCase):
    def test_woodbury_synergy_log_prob_matches_exact_multivariate_normal(self):
        torch.manual_seed(42)
        d, k, b = 138, 16, 32
        iso_std = 0.12 + 0.08 * torch.rand(d, dtype=torch.float64)
        raw_v = torch.randn((k, d), dtype=torch.float64)
        _, _, vh = torch.linalg.svd(raw_v, full_matrices=False)
        syn_std = 0.24

        synergy = SynergyDistribution(iso_std, vh, syn_std=syn_std)
        mean = torch.randn((b, d), dtype=torch.float64)
        samples = synergy.sample(mean)
        lp_woodbury = synergy.log_prob(mean, samples)

        full_cov = torch.diag(iso_std.square()) + (syn_std ** 2) * (vh.T @ vh)
        mvn = torch.distributions.MultivariateNormal(mean, covariance_matrix=full_cov)
        lp_exact = mvn.log_prob(samples)

        self.assertLess(float((lp_woodbury - lp_exact).abs().max()), 1e-9)

        # Also check empirical sample covariance matches theoretical covariance
        big_mean = torch.zeros((40000, d), dtype=torch.float64)
        draws = synergy.sample(big_mean)
        emp_cov = (draws.T @ draws) / len(draws)
        self.assertLess(float((emp_cov - full_cov).abs().max()), 5e-3)

    def test_isotropic_fallback_matches_independent_normal(self):
        torch.manual_seed(9)
        d, b = 138, 16
        iso_std = 0.15 * torch.ones(d)
        dist = SynergyDistribution(iso_std, None, syn_std=0.0)
        mean = torch.randn((b, d))
        u = dist.sample(mean)
        lp1 = dist.log_prob(mean, u)
        lp2 = torch.distributions.Normal(mean, iso_std).log_prob(u).sum(-1)
        self.assertLess(float((lp1 - lp2).abs().max()), 1e-4)

    def test_state_gated_synergy_distribution_exact_log_prob(self):
        torch.manual_seed(77)
        d, k, b = 138, 12, 24
        iso_std = 0.14 + 0.04 * torch.rand(d, dtype=torch.float64)
        _, _, vh = torch.linalg.svd(torch.randn((k, d), dtype=torch.float64), full_matrices=False)
        gated = StateGatedSynergyDistribution(iso_std, vh, syn_std=0.50, calm_syn_std=0.14, calm_iso_scale=0.78)
        raw = torch.zeros((b, 2304), dtype=torch.float64)
        # First half calm, second half disturbed
        raw[:12, 86] = 0.95
        raw[:12, 87] = 0.05
        raw[:12, 6] = 0.98
        raw[:12, 91] = 0.10
        raw[12:, 86] = -0.20  # backward push!
        raw[12:, 6] = 0.85

        mean = torch.randn((b, d), dtype=torch.float64)
        u = gated.sample(mean, raw=raw)
        lp = gated.log_prob(mean, u, raw=raw)
        lp_calm_ref = gated.calm.log_prob(mean[:12], u[:12])
        lp_act_ref = gated.active.log_prob(mean[12:], u[12:])
        self.assertLess(float((lp[:12] - lp_calm_ref).abs().max()), 1e-11)
        self.assertLess(float((lp[12:] - lp_act_ref).abs().max()), 1e-11)

    def test_cem_knot_weights_smooth_and_unassisted_tail(self):
        import numpy as np
        w = build_knot_weights(horizon=120, t_start=21, knots=(24, 36, 50, 66), t_end=76)
        self.assertEqual(w.shape, (120, 4))
        self.assertEqual(float(np.abs(w[:22]).max()), 0.0)
        self.assertEqual(float(np.abs(w[76:]).max()), 0.0)
        # Inside [24, 66], weights sum to 1.0 (convex combination of knots)
        self.assertLess(float(np.abs(w[24:67].sum(axis=1) - 1.0).max()), 1e-6)

    def test_block_synergy_exact_log_prob_and_grad(self):
        torch.manual_seed(123)
        d, k, h = 16, 4, 6
        iso_std = 0.12 + 0.06 * torch.rand(d, dtype=torch.float64)
        _, _, vh = torch.linalg.svd(torch.randn((k, d), dtype=torch.float64), full_matrices=False)
        syn_std, calm_syn_std, calm_iso_scale = 0.85, 0.11, 0.78
        bdist = BlockSynergyDistribution(
            iso_std, vh, syn_std=syn_std, calm_syn_std=calm_syn_std,
            block_len=h, calm_iso_scale=calm_iso_scale,
        )

        # Synthetic 3 worlds x 10 ticks with distinct episode/block uids giving lengths L=6, 3, 1
        uids = torch.tensor([
            [10, 20, 30],
            [10, 20, 31],
            [10, 20, 32],
            [10, 21, 33],
            [10, 21, 34],
            [10, 21, 35],
            [11, 22, 36],
            [11, 22, 37],
            [11, 22, 38],
            [11, 22, 39],
        ], dtype=torch.int64)
        fidx, valid, counts = BlockSynergyDistribution.pack_blocks(uids, h)
        self.assertEqual(int(valid.sum()), uids.numel())
        self.assertTrue((counts >= 1).all() and (counts <= h).all())
        self.assertIn(1, counts.tolist())
        self.assertIn(3, counts.tolist())
        self.assertIn(6, counts.tolist())

        n_ticks = uids.numel()
        m_flat = torch.randn((n_ticks, d), dtype=torch.float64, requires_grad=True)
        u_flat = torch.randn((n_ticks, d), dtype=torch.float64)
        cm_flat = (torch.rand(n_ticks) > 0.45)

        m_b = torch.where(valid[:, :, None], m_flat[fidx], 0.0)
        u_b = u_flat[fidx]
        cm_b = cm_flat[fidx]
        lp_wb = bdist.block_log_prob(m_b, u_b, cm_b, valid)
        grad_wb = torch.autograd.grad(lp_wb.sum(), m_flat)[0]

        # Explicit dense (L*d, L*d) block MVN reference for every packed block
        m_flat_ref = m_flat.detach().clone().requires_grad_(True)
        lp_refs = []
        bt = vh.T  # (d, k)
        for bi in range(len(counts)):
            L = int(counts[bi])
            idx_l = fidx[bi, :L]
            c_l = cm_flat[idx_l]
            d_diag = torch.cat([iso_std * (calm_iso_scale if bool(ci) else 1.0) for ci in c_l])
            g_col = torch.cat([
                bt * (calm_syn_std if bool(ci) else syn_std) for ci in c_l
            ], dim=0)  # (L*d, k)
            cov = torch.diag(d_diag.square()) + g_col @ g_col.T
            mvn = torch.distributions.MultivariateNormal(m_flat_ref[idx_l].reshape(-1), covariance_matrix=cov)
            lp_refs.append(mvn.log_prob(u_flat[idx_l].reshape(-1)))
        lp_exact = torch.stack(lp_refs)
        grad_exact = torch.autograd.grad(lp_exact.sum(), m_flat_ref)[0]

        self.assertLess(float((lp_wb - lp_exact).abs().max()), 1e-4)
        self.assertLess(float((grad_wb - grad_exact).abs().max()), 1e-4)

    def test_block_synergy_reset_never_crosses_episode(self):
        torch.manual_seed(7)
        d, k, n = 16, 4, 4
        iso_std = torch.full((d,), 0.14)
        _, _, vh = torch.linalg.svd(torch.randn((k, d)), full_matrices=False)
        bdist = BlockSynergyDistribution(iso_std, vh, syn_std=0.90, calm_syn_std=0.08, block_len=5)
        bdist.start_rollout(n, iso_std.device, iso_std.dtype)
        raw = torch.zeros((n, 2304))
        mean = torch.zeros((n, d))

        tick_uids = []
        for t in range(12):
            _, uid = bdist.sample_step(mean, raw)
            tick_uids.append(uid.clone())
            if t == 2:
                bdist.reset_worlds(torch.tensor([1]))
            if t == 6:
                bdist.reset_worlds(torch.tensor([0, 3]))
        uids = torch.stack(tick_uids, dim=0)  # (12, 4)

        # World 1 reset after t=2 -> uid[0..2] must be equal and disjoint from uid[3..7]
        self.assertEqual(len(set(uids[:3, 1].tolist())), 1)
        self.assertNotEqual(int(uids[2, 1]), int(uids[3, 1]))
        # World 0 reset after t=6 (during its second block t=5..9) -> uid[5..6] disjoint from uid[7..11]
        self.assertNotEqual(int(uids[6, 0]), int(uids[7, 0]))
        # World 2 never reset -> blocks [0..4], [5..9], [10..11] each have unique uniform ids
        self.assertEqual(len(set(uids[0:5, 2].tolist())), 1)
        self.assertEqual(len(set(uids[5:10, 2].tolist())), 1)
        self.assertNotEqual(int(uids[4, 2]), int(uids[5, 2]))
        self.assertNotEqual(int(uids[9, 2]), int(uids[10, 2]))

        # Starting a new rollout chunk cleanly breaks previous blocks
        bdist.start_rollout(n, iso_std.device, iso_std.dtype)
        _, uid_next = bdist.sample_step(mean, raw)
        self.assertEqual(int(uid_next.min()), 0)

    def test_is_calm_obs_matches_walking_envelope_and_shoves(self):
        def make_obs(vx=0.95, vy=0.48, wz=1.60, hx=1.0, hy=0.05, up_z=0.99, fx=0.0, impx=0.0):
            x = torch.zeros((1, 2310), dtype=torch.float32)
            x[0, 1], x[0, 3], x[0, 6] = hx, hy, up_z
            x[0, 86], x[0, 87], x[0, 91] = vx, vy, wz
            x[0, 2304] = fx
            x[0, 2307] = impx
            return x

        self.assertTrue(bool(_is_calm_obs(make_obs()).item()))
        self.assertTrue(bool(_is_calm_obs(make_obs()[:, :2304]).item()))
        self.assertTrue(bool(_is_calm_obs(make_obs(fx=14.0, impx=6.0)).item()))
        self.assertFalse(bool(_is_calm_obs(make_obs(fx=-25.0)).item()))
        self.assertFalse(bool(_is_calm_obs(make_obs(impx=-10.0)).item()))
        self.assertFalse(bool(_is_calm_obs(make_obs(vx=0.45)).item()))
        self.assertFalse(bool(_is_calm_obs(make_obs(hy=0.35)).item()))

    def test_sver9_sparse_dense_parity_calm_identity_and_pre_tanh(self):
        import numpy as np
        from scipy import sparse
        from human_fly.common_students import CommonStudent, TEMPORAL_MEM_DIM
        from scripts.ppo_finetune import pre_tanh

        torch.manual_seed(314)
        rng = np.random.default_rng(314)
        mat = sparse.csr_matrix(rng.standard_normal((64, 64)).astype(np.float32) * 0.25)
        groups = [[i] for i in range(137)] + [list(range(137, 700))]
        mean = np.zeros(2289, dtype=np.float32)
        var = np.ones(2289, dtype=np.float32)
        common_kw = dict(
            kind='graph', groups=groups, mean=mean, variance=var, matrix=mat,
            seed=17, graph_inputs=16, graph_outputs=16, graph_interface_seed=19,
            temporal_mode='causal_delta_v1', skill_dim=8, skill_hidden=32, skill_version=9,
        )
        sparse_actor = CommonStudent(graph_arithmetic='sparse', **common_kw).eval()
        dense_actor = CommonStudent(graph_arithmetic='dense', **common_kw).eval()
        with torch.no_grad():
            sparse_actor.core.skill_gate_thresh.fill_(1.35)
            sparse_actor.core.skill_gate_scale.fill_(0.45)
            sparse_actor.core.skill_basis.weight.normal_(0.0, 0.2)
            sparse_actor.core.skill_proposer[-1].weight.normal_(0.0, 0.2)
            sparse_actor.core.recovery_decoder.weight.normal_(0.0, 0.4)
        dense_actor.load_state_dict(sparse_actor.state_dict())

        # Calm input (instab < 1.35) and disturbed backward-shoved input (vx=0.2 -> slow_instab > 5)
        raw = torch.zeros((2, 2304), dtype=torch.float32)
        raw[:, 1], raw[:, 3], raw[:, 6] = 1.0, 0.02, 0.99
        raw[:, 86] = torch.tensor([0.95, 0.20])
        raw[:, 2301] = 1.0
        mem = torch.zeros((2, TEMPORAL_MEM_DIM), dtype=torch.float32)

        with torch.no_grad():
            a_sp, m_sp = sparse_actor.step(raw, mem)
            a_dn, m_dn = dense_actor.step(raw, mem)
            self.assertLess(float((a_sp - a_dn).abs().max()), 1e-5)
            self.assertLess(float((m_sp - m_dn).abs().max()), 1e-6)
            self.assertEqual(float(sparse_actor.core._last_sk_gate[0, 0]), 0.0)
            self.assertEqual(float(sparse_actor.core._last_sk_gate[1, 0]), 1.0)

            # pre_tanh matches actor.step on both calm and active ticks
            pt_sp = pre_tanh(sparse_actor, raw, memory=mem)
            act_from_pt = torch.tanh(pt_sp)[:, sparse_actor.group_index]
            self.assertLess(float((act_from_pt - a_sp).abs().max()), 1e-5)

            # Calm identity: zeroing recovery_decoder produces bit-exact output when gate == 0
            a_calm_ref, _ = sparse_actor.step(raw[:1], mem[:1])
            rec_saved = sparse_actor.core.recovery_decoder.weight.clone()
            sparse_actor.core.recovery_decoder.weight.zero_()
            a_calm_zero, _ = sparse_actor.step(raw[:1], mem[:1])
            self.assertEqual(float((a_calm_zero - a_calm_ref).abs().max()), 0.0)
            sparse_actor.core.recovery_decoder.weight.copy_(rec_saved)

            # Zero bypass when FlyWire readout is silenced (even with gate == 1.0)
            a_sil_with_rec, _ = sparse_actor.step(raw[1:2], mem[1:2], silence_graph=True)
            sparse_actor.core.recovery_decoder.weight.zero_()
            a_sil_no_rec, _ = sparse_actor.step(raw[1:2], mem[1:2], silence_graph=True)
            self.assertEqual(float((a_sil_with_rec - a_sil_no_rec).abs().max()), 0.0)

    def test_block_synergy_exact_kl_and_force_active(self):
        torch.manual_seed(77)
        B, H, D, K = 3, 4, 10, 3
        iso_std = torch.linspace(0.18, 0.30, D)
        basis, _ = torch.linalg.qr(torch.randn(D, K))
        basis = basis.T.contiguous()
        bdist = BlockSynergyDistribution(
            iso_std, basis, syn_std=0.55, calm_syn_std=0.0, block_len=H, calm_iso_scale=0.25,
        )

        # Mixed calm/active block and partial valid mask
        cm_b = torch.tensor([
            [True, False, False, True],
            [False, False, False, False],
            [True, True, False, False],
        ])
        valid_b = torch.tensor([
            [True, True, True, False],
            [True, True, True, True],
            [True, True, False, False],
        ])
        m_old = torch.randn(B, H, D) * 0.4
        m_new = m_old + torch.randn(B, H, D) * 0.25

        kl_zero = bdist.block_kl(m_old, m_old, cm_b, valid_b)
        self.assertLess(float(kl_zero.abs().max()), 1e-6)

        kl_fast = bdist.block_kl(m_old, m_new, cm_b, valid_b)
        for bi in range(B):
            n_val = int(valid_b[bi].sum())
            dim_tot = n_val * D
            sigma = torch.zeros((dim_tot, dim_tot), dtype=torch.float64)
            u_vecs = []
            for t in range(n_val):
                is_c = bool(cm_b[bi, t])
                std_t = (bdist.calm_iso_std if is_c else bdist.active_iso_std).to(torch.float64)
                sigma[t * D:(t + 1) * D, t * D:(t + 1) * D] = torch.diag(std_t.square())
                g_t = bdist.calm_syn_std if is_c else bdist.syn_std
                u_vecs.append(g_t * basis.to(torch.float64))
            u_cat = torch.cat(u_vecs, dim=1)  # (K, n_val * D)
            sigma = sigma + u_cat.T @ u_cat
            dm = (m_new[bi, :n_val] - m_old[bi, :n_val]).reshape(-1).to(torch.float64)
            kl_dense = 0.5 * float(dm @ torch.linalg.solve(sigma, dm))
            self.assertAlmostEqual(float(kl_fast[bi]), kl_dense, places=4)

        # Verify force_active overrides calm regime during sample_step
        obs_calm = torch.zeros((2, 2310), dtype=torch.float32)
        obs_calm[:, 1], obs_calm[:, 6], obs_calm[:, 86] = 1.0, 0.99, 0.95
        self.assertTrue(bool(bdist.is_calm(obs_calm).all()))
        bdist.start_rollout(2, torch.device('cpu'), torch.float32)
        mean = torch.zeros((2, D), dtype=torch.float32)
        bdist._z = torch.ones((2, K), dtype=torch.float32) * 10.0
        bdist._rem.fill_(H)
        u_step, _ = bdist.sample_step(mean, obs_calm, force_active=torch.tensor([False, True]))
        # World 0 uses calm_syn_std=0 (residual std ~0.25*iso), world 1 uses syn_std=0.55 with z=10
        syn_dir = (torch.ones((1, K)) * 10.0 @ basis).squeeze(0) * 0.55
        self.assertLess(float(u_step[0].norm()), 2.0)
        self.assertLess(float((u_step[1] - syn_dir).norm()), 3.0)
        self.assertGreater(float(u_step[1].norm()), 8.0)

    def test_sver10_zero_bypass_sparse_dense_parity_and_calm_identity(self):
        import numpy as np
        from scipy import sparse
        from human_fly.common_students import CommonStudent, TEMPORAL_MEM_DIM
        from scripts.ppo_finetune import pre_tanh

        torch.manual_seed(404)
        rng = np.random.default_rng(404)
        mat = sparse.csr_matrix(rng.standard_normal((64, 64)).astype(np.float32) * 0.25)
        groups = [[i] for i in range(137)] + [list(range(137, 700))]
        mean = np.zeros(2289, dtype=np.float32)
        var = np.ones(2289, dtype=np.float32)
        kw8 = dict(
            kind='graph', groups=groups, mean=mean, variance=var, matrix=mat,
            seed=17, graph_inputs=16, graph_outputs=16, graph_interface_seed=19,
            temporal_mode='causal_delta_v1', skill_dim=8, skill_hidden=32, skill_version=8,
        )
        kw10 = dict(kw8, skill_version=10)
        s8 = CommonStudent(graph_arithmetic='sparse', **kw8).eval()
        sp10 = CommonStudent(graph_arithmetic='sparse', **kw10).eval()
        dn10 = CommonStudent(graph_arithmetic='dense', **kw10).eval()
        with torch.no_grad():
            for st in (s8, sp10):
                st.core.skill_gate_thresh.fill_(1.25)
                st.core.skill_gate_scale.fill_(0.35)
                st.core.skill_basis.weight.normal_(0.0, 0.2)
                st.core.skill_proposer[-1].weight.normal_(0.0, 0.2)
            # Copy shared weights from s8 into sp10 while keeping zero-init last recovery layer
            sp10.load_state_dict(s8.state_dict(), strict=False)
            sp10.core.recovery_decoder[0].weight.normal_(0.0, 0.3)
            sp10.core.recovery_decoder[-1].weight.zero_()
        dn10.load_state_dict(sp10.state_dict())

        raw = torch.zeros((2, 2304), dtype=torch.float32)
        raw[:, 1], raw[:, 3], raw[:, 6] = 1.0, 0.02, 0.99
        raw[:, 86] = torch.tensor([0.95, 0.15])
        raw[:, 2301] = 1.0
        mem = torch.zeros((2, TEMPORAL_MEM_DIM), dtype=torch.float32)

        with torch.no_grad():
            # Zero-init recovery_decoder[-1] gives exact match with sver=8 on both calm & disturbed ticks
            a8, _ = s8.step(raw, mem)
            a10_zero, _ = sp10.step(raw, mem)
            self.assertEqual(float((a10_zero - a8).abs().max()), 0.0)
            self.assertEqual(float(sp10.core._last_sk_gate[0, 0]), 0.0)
            self.assertEqual(float(sp10.core._last_sk_gate[1, 0]), 1.0)

            # Random recovery_decoder weights: sparse/dense parity, calm identity, zero FlyWire bypass
            sp10.core.recovery_decoder[-1].weight.normal_(0.0, 0.4)
            dn10.load_state_dict(sp10.state_dict())
            a_sp, m_sp = sp10.step(raw, mem)
            a_dn, m_dn = dn10.step(raw, mem)
            self.assertLess(float((a_sp - a_dn).abs().max()), 1e-5)
            self.assertLess(float((m_sp - m_dn).abs().max()), 1e-6)
            pt_sp = pre_tanh(sp10, raw, memory=mem)
            self.assertLess(float((torch.tanh(pt_sp)[:, sp10.group_index] - a_sp).abs().max()), 1e-5)
            # Calm tick unaffected
            self.assertEqual(float((a_sp[0] - a8[0]).abs().max()), 0.0)
            # Disturbed tick strictly driven through readout (silence_graph removes recovery_decoder effect)
            a_sil_1, _ = sp10.step(raw[1:2], mem[1:2], silence_graph=True)
            sp10.core.recovery_decoder[-1].weight.zero_()
            a_sil_0, _ = sp10.step(raw[1:2], mem[1:2], silence_graph=True)
            self.assertEqual(float((a_sil_1 - a_sil_0).abs().max()), 0.0)


if __name__ == '__main__':
    unittest.main()
