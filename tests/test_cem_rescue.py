"""Unit tests for pure-additive 31-D scripts/gpu_cem_rescue.py."""
import math
import unittest
import torch

from scripts.gpu_cem_rescue import (
    MomentArmSynergyTeacher,
    NUM_SYNERGIES,
    PRIV_OBS_RAW_DIM,
    compute_bc_loss,
    interp_cem_knots,
    is_recovery_state_v3,
    project_u_tensor,
    synergy_ppo_update,
)
from scripts.train_standalone_teacher import diag_log_prob


def _calm_obs(batch: int = 8) -> torch.Tensor:
    obs = torch.zeros((batch, PRIV_OBS_RAW_DIM), dtype=torch.float32)
    obs[:, 1] = 1.0
    obs[:, 6] = 1.0
    obs[:, 86] = 1.0
    obs[:, 2301] = 1.0
    return obs


class CemRescueTests(unittest.TestCase):
    def test_interp_cem_knots_shape_smooth_and_zero_terminal(self):
        torch.manual_seed(3)
        knots = torch.randn((4, 8, NUM_SYNERGIES))
        seq = interp_cem_knots(knots, 120)
        self.assertEqual(seq.shape, (4, 120, NUM_SYNERGIES))
        self.assertTrue(torch.isfinite(seq).all())
        max_step_diff = float((seq[:, 1:] - seq[:, :-1]).abs().max())
        self.assertLess(max_step_diff, 0.45)
        self.assertLess(float(seq[:, -1].abs().max()), 0.05)

    def test_bc_loss_decreases_and_preserves_calm_identity(self):
        torch.manual_seed(9)
        basis = torch.randn((NUM_SYNERGIES, 138)) * 0.25
        teacher = MomentArmSynergyTeacher(torch.zeros(2289), torch.ones(2289), basis)
        opt = torch.optim.AdamW(teacher.parameters(), lr=2e-3)

        obs = _calm_obs(32)
        obs[:, :2289] = 0.2 * torch.randn((32, 2289))
        obs[:, 2304] = -90.0
        ub = torch.randn((32, 138))
        z_t = torch.randn((32, NUM_SYNERGIES)).clamp(-3.0, 3.0)

        teacher.eval()
        loss_0, _ = compute_bc_loss(teacher, obs, ub, z_t)
        teacher.train()
        for _ in range(15):
            loss, _ = compute_bc_loss(teacher, obs, ub, z_t)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt.step()
        teacher.eval()
        loss_1, _ = compute_bc_loss(teacher, obs, ub, z_t)
        self.assertLess(float(loss_1.detach()), float(loss_0.detach()))
        self.assertTrue(all(torch.isfinite(p).all() for p in teacher.parameters()))
        self.assertTrue(torch.equal(teacher(_calm_obs(4), ub[:4]), ub[:4]))

    def test_synergy_ppo_update_active_only_31d(self):
        torch.manual_seed(14)
        basis = torch.randn((NUM_SYNERGIES, 138)) * 0.25
        teacher = MomentArmSynergyTeacher(torch.zeros(2289), torch.ones(2289), basis)
        popt = torch.optim.Adam(teacher.parameters(), lr=8e-5)

        B = 1024
        obs = _calm_obs(B)
        is_dec = torch.zeros(B, dtype=torch.bool)
        is_dec[:B // 2] = True
        obs[:B // 2, 2304] = -110.0
        obs[:B // 2, :2289] = 0.25 * torch.randn((B // 2, 2289))
        self.assertTrue(torch.equal(is_recovery_state_v3(obs), is_dec))

        with torch.no_grad():
            mz, ls = teacher.dist_params(obs)
            z_act = mz + torch.exp(ls) * torch.randn_like(mz)
            old_lp = torch.where(is_dec, diag_log_prob(mz, ls, z_act), torch.zeros(B))
        adv = torch.randn(B)

        st = synergy_ppo_update(
            teacher, popt, obs, z_act, old_lp, adv, is_dec,
            epochs=4, minibatch=512, clip=0.20, target_kl=0.035, lr_mult=1.0, base_lr=8e-5,
        )
        self.assertGreater(st['actor_steps'], 0)
        self.assertEqual(st['reverted'], 0)
        self.assertLess(st['clipfrac'], 0.35)
        self.assertTrue(all(torch.isfinite(p).all() for p in teacher.parameters()))

    def test_bc_loss_with_zero_anchor_suppresses_anchor_z(self):
        torch.manual_seed(29)
        basis = torch.randn((NUM_SYNERGIES, 138)) * 0.25
        teacher = MomentArmSynergyTeacher(torch.zeros(2289), torch.ones(2289), basis)
        opt = torch.optim.AdamW(teacher.parameters(), lr=1e-3, weight_decay=1e-3)

        obs_rec = _calm_obs(24)
        obs_rec[:, :2289] = 0.25 * torch.randn((24, 2289))
        obs_rec[:, 2304] = -105.0
        ub_rec = torch.randn((24, 138))
        z_rec = torch.full((24, NUM_SYNERGIES), 2.0)

        anc_obs = _calm_obs(24)
        anc_obs[:, :2289] = 0.05 * torch.randn((24, 2289))
        anc_ub = torch.zeros((24, 138))

        teacher.train()
        last_st = None
        for _ in range(30):
            loss, last_st = compute_bc_loss(
                teacher, obs_rec, ub_rec, z_rec,
                anc_obs_b=anc_obs, anc_ub_b=anc_ub, anc_weight=1.2,
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt.step()
        self.assertTrue(math.isfinite(last_st['anc_mse']))
        teacher.eval()
        with torch.no_grad():
            mz_rec, _ = teacher.dist_params(obs_rec)
            mz_anc, _ = teacher.dist_params(anc_obs)
        self.assertGreater(float(mz_rec.abs().mean()), float(mz_anc.abs().mean()) * 2.0)

    def test_synergy_ppo_update_with_z_anchor_and_cem_bc(self):
        torch.manual_seed(31)
        basis = torch.randn((NUM_SYNERGIES, 138)) * 0.25
        teacher = MomentArmSynergyTeacher(torch.zeros(2289), torch.ones(2289), basis)
        popt = torch.optim.Adam(teacher.parameters(), lr=8e-5)

        B = 512
        obs = _calm_obs(B)
        is_dec = torch.zeros(B, dtype=torch.bool)
        is_dec[:B // 2] = True
        obs[:B // 2, 2304] = -110.0
        obs[:B // 2, :2289] = 0.25 * torch.randn((B // 2, 2289))

        with torch.no_grad():
            mz, ls = teacher.dist_params(obs)
            z_act = mz + torch.exp(ls) * torch.randn_like(mz)
            old_lp = torch.where(is_dec, diag_log_prob(mz, ls, z_act), torch.zeros(B))
        adv = torch.randn(B)

        anc_obs = _calm_obs(32).half()
        cem_obs = obs[:32].half()
        cem_z = torch.randn((32, NUM_SYNERGIES))

        st = synergy_ppo_update(
            teacher, popt, obs, z_act, old_lp, adv, is_dec,
            epochs=4, minibatch=256, clip=0.20, target_kl=0.035, lr_mult=1.0, base_lr=8e-5,
            anchor_obs=anc_obs, z_anchor=0.12, cem_obs=cem_obs, cem_z=cem_z, cem_bc_weight=0.04, aux_batch=16,
        )
        self.assertEqual(st['reverted'], 0)
        self.assertGreater(st['actor_steps'], 0)
        self.assertTrue(all(torch.isfinite(p).all() for p in teacher.parameters()))

    def test_project_u_tensor_u_clip_matches_teacher_and_breaks_deadzone(self):
        basis = torch.zeros((NUM_SYNERGIES, 138), dtype=torch.float32)
        basis[22, 47] = 1.0
        teacher = MomentArmSynergyTeacher(
            torch.zeros(2289), torch.ones(2289), basis, control_space='u_clip', obs_mode='compact238',
        ).eval()

        u_base = torch.full((4, 138), -2.8, dtype=torch.float32)
        z_zero = torch.zeros((4, NUM_SYNERGIES), dtype=torch.float32)
        self.assertTrue(torch.equal(project_u_tensor(u_base, z_zero, basis, 'u_clip'), u_base))

        z_push = torch.zeros((4, NUM_SYNERGIES), dtype=torch.float32)
        z_push[:, 22] = 2.8
        u_fn = project_u_tensor(u_base, z_push, basis, 'u_clip')
        u_cls = teacher.project_u(u_base, z_push)
        self.assertTrue(torch.equal(u_fn, u_cls))
        c_out = torch.sigmoid(5.0 * (torch.tanh(u_fn[:, 47]) - 0.5))
        self.assertGreater(float(c_out.min()), 0.70)

    def test_bc_loss_u_clip_compact238_decreases_and_preserves_calm(self):
        torch.manual_seed(41)
        basis = torch.randn((NUM_SYNERGIES, 138)) * 0.25
        teacher = MomentArmSynergyTeacher(
            torch.zeros(2289), torch.ones(2289), basis, control_space='u_clip', obs_mode='compact238',
        )
        opt = torch.optim.AdamW(teacher.parameters(), lr=2e-3)

        obs = _calm_obs(32)
        obs[:, :171] = 0.2 * torch.randn((32, 171))
        obs[:, 2304] = -115.0
        ub = torch.full((32, 138), -2.2)
        z_t = torch.randn((32, NUM_SYNERGIES)).clamp(-3.0, 3.0)

        teacher.eval()
        loss_0, _ = compute_bc_loss(teacher, obs, ub, z_t)
        teacher.train()
        for _ in range(15):
            loss, _ = compute_bc_loss(teacher, obs, ub, z_t)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt.step()
        teacher.eval()
        loss_1, _ = compute_bc_loss(teacher, obs, ub, z_t)
        self.assertLess(float(loss_1.detach()), float(loss_0.detach()))
        self.assertTrue(all(torch.isfinite(p).all() for p in teacher.parameters()))
        self.assertTrue(torch.equal(teacher(_calm_obs(4), ub[:4]), ub[:4]))


if __name__ == '__main__':
    unittest.main()
