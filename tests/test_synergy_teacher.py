"""Unit tests for scripts/train_synergy_teacher.py."""
from pathlib import Path
import unittest
import mujoco
import torch

from human_fly.free_mocap import BODY
from scripts.train_synergy_teacher import (
    COMPACT_PRIV_FEAT_DIM,
    MomentArmSynergyTeacher,
    NUM_SYNERGIES,
    PRIV_OBS_RAW_DIM,
    advance_act_shadow,
    build_moment_arm_basis,
    compute_compact_priv_features_v4,
    diag_log_prob,
    is_recovery_state_v3,
    shield_base_obs,
    step_macro_hold,
    synergy_ppo_update,
)


def _calm_obs(batch: int = 8) -> torch.Tensor:
    obs = torch.zeros((batch, PRIV_OBS_RAW_DIM), dtype=torch.float32)
    obs[:, 1] = 1.0
    obs[:, 6] = 1.0
    obs[:, 86] = 1.0
    obs[:, 2301] = 1.0
    return obs


class SynergyTeacherTests(unittest.TestCase):
    def test_build_moment_arm_basis_shape_and_bounds(self):
        model = mujoco.MjModel.from_binary_path(str(BODY))
        ckpt = Path('artifacts/claude/bc/graph-bal4-mocap-skill-v3/checkpoint.pt')
        if ckpt.exists():
            sd = torch.load(ckpt, map_location='cpu', weights_only=False)
            gi = sd.get('learner', sd)['state_dict']['group_index']
        else:
            gi = torch.arange(model.nu) % 138
        basis = build_moment_arm_basis(model, gi)
        self.assertEqual(basis.shape, (NUM_SYNERGIES, 138))
        self.assertTrue(torch.isfinite(basis).all())
        self.assertEqual(int((basis.abs().max(dim=1).values > 0).sum()), NUM_SYNERGIES)
        self.assertGreaterEqual(float(basis.min()), -1.0001)
        self.assertLessEqual(float(basis.max()), 1.0001)
        self.assertLessEqual(float(torch.linalg.vector_norm(basis, dim=0).max()), 1.0001)

    def test_zero_init_identity_and_active_override(self):
        basis = torch.zeros((NUM_SYNERGIES, 138), dtype=torch.float32)
        basis[0, 5] = 1.0
        basis[22, 46] = -1.0
        teacher = MomentArmSynergyTeacher(torch.zeros(2289), torch.ones(2289), basis).eval()

        obs_calm = _calm_obs(4)
        obs_rec = _calm_obs(4)
        obs_rec[:, 2304] = -150.0
        u_base = torch.randn((4, 138))

        self.assertTrue(torch.equal(teacher(obs_calm, u_base), u_base))
        self.assertTrue(torch.equal(teacher(obs_rec, u_base), u_base))

        with torch.no_grad():
            teacher.z_head.bias[0] = 3.5
            teacher.z_head.bias[22] = -3.5
        out_rec = teacher(obs_rec, u_base)
        du = (out_rec - u_base).detach()
        self.assertGreater(float(du[:, 5].min()), 2.5)
        self.assertGreater(float(du[:, 46].min()), 2.5)
        self.assertTrue(torch.equal(teacher(obs_calm, u_base), u_base))

    def test_step_macro_hold_zero_latency_and_reset(self):
        mz = torch.tensor([[1.0] * NUM_SYNERGIES, [2.0] * NUM_SYNERGIES])
        ls = torch.zeros(NUM_SYNERGIES)
        hold_rem = torch.zeros(2)
        held_z = torch.zeros((2, NUM_SYNERGIES))

        # Tick 0: world 0 enters recovery with 0 lag; world 1 stays calm
        z0, dec0, lp0, hold_rem, held_z = step_macro_hold(
            torch.tensor([True, False]), hold_rem, held_z, mz, ls, hold_ticks=3, deterministic=True,
        )
        self.assertEqual(dec0.tolist(), [True, False])
        self.assertEqual(hold_rem.tolist(), [2.0, 0.0])
        self.assertEqual(float(z0[0, 0]), 1.0)
        self.assertEqual(float(z0[1, 0]), 0.0)
        self.assertEqual(float(lp0[0]), 0.0)

        # Tick 1 & 2: holds z0 even if mz changes
        mz_new = torch.full((2, NUM_SYNERGIES), 9.0)
        z1, dec1, _, hold_rem, held_z = step_macro_hold(
            torch.tensor([True, False]), hold_rem, held_z, mz_new, ls, hold_ticks=3, deterministic=True,
        )
        self.assertEqual(dec1.tolist(), [False, False])
        self.assertEqual(hold_rem.tolist(), [1.0, 0.0])
        self.assertEqual(float(z1[0, 0]), 1.0)

        z2, dec2, _, hold_rem, held_z = step_macro_hold(
            torch.tensor([True, False]), hold_rem, held_z, mz_new, ls, hold_ticks=3, deterministic=True,
        )
        self.assertEqual(dec2.tolist(), [False, False])
        self.assertEqual(hold_rem.tolist(), [0.0, 0.0])
        self.assertEqual(float(z2[0, 0]), 1.0)

        # Tick 3: next decision fires cleanly on world 0
        z3, dec3, _, hold_rem, held_z = step_macro_hold(
            torch.tensor([True, False]), hold_rem, held_z, mz_new, ls, hold_ticks=3, deterministic=True,
        )
        self.assertEqual(dec3.tolist(), [True, False])
        self.assertEqual(hold_rem.tolist(), [2.0, 0.0])
        self.assertEqual(float(z3[0, 0]), 9.0)

        # Calm exit clears hold_rem and held_z immediately
        z4, dec4, _, hold_rem, held_z = step_macro_hold(
            torch.tensor([False, False]), hold_rem, held_z, mz_new, ls, hold_ticks=3, deterministic=True,
        )
        self.assertEqual(dec4.tolist(), [False, False])
        self.assertEqual(hold_rem.tolist(), [0.0, 0.0])
        self.assertEqual(float(held_z.abs().max()), 0.0)

    def test_synergy_ppo_update_active_only_and_updates(self):
        torch.manual_seed(11)
        basis = torch.randn((NUM_SYNERGIES, 138))
        teacher = MomentArmSynergyTeacher(torch.zeros(2289), torch.ones(2289), basis)
        popt = torch.optim.Adam(teacher.parameters(), lr=1.5e-4)

        B = 1024
        obs = _calm_obs(B)
        is_dec = torch.zeros(B, dtype=torch.bool)
        is_dec[:B // 2] = True
        obs[:B // 2, 2304] = -120.0
        obs[:B // 2, :2289] = 0.25 * torch.randn((B // 2, 2289))
        self.assertTrue(torch.equal(is_recovery_state_v3(obs), is_dec))

        with torch.no_grad():
            mz, ls = teacher.dist_params(obs)
            z = mz + torch.exp(ls) * torch.randn_like(mz)
            old_lp = torch.where(is_dec, diag_log_prob(mz, ls, z), torch.zeros(B))
        adv = torch.randn(B)
        ls_before = teacher.log_std.detach().clone()

        st = synergy_ppo_update(
            teacher, popt, obs, z, old_lp, adv, is_dec,
            epochs=4, minibatch=512, clip=0.20, target_kl=0.04, lr_mult=1.0, base_lr=1.5e-4,
        )
        self.assertGreater(st['actor_steps'], 0)
        self.assertEqual(st['reverted'], 0)
        self.assertLess(st['clipfrac'], 0.35)
        self.assertGreater(st['z_maxabs'], 0.0)
        self.assertGreater(float((teacher.log_std.detach() - ls_before).abs().max()), 0.0)
        self.assertTrue(all(torch.isfinite(p).all() for p in teacher.parameters()))

    def test_exc_space_identity_and_deadzone_breakout(self):
        basis = torch.zeros((NUM_SYNERGIES, 138), dtype=torch.float32)
        basis[22, 47] = 1.0
        teacher = MomentArmSynergyTeacher(
            torch.zeros(2289), torch.ones(2289), basis, control_space='exc', obs_mode='compact238',
        ).eval()

        u_base = torch.full((4, 138), -2.8, dtype=torch.float32)
        z_zero = torch.zeros((4, NUM_SYNERGIES), dtype=torch.float32)
        act_id = teacher.project_action(u_base, z_zero)
        self.assertLess(float((act_id - torch.tanh(u_base)).abs().max()), 1e-5)

        z_push = torch.zeros((4, NUM_SYNERGIES), dtype=torch.float32)
        z_push[:, 22] = 0.5
        act_push = teacher.project_action(u_base, z_push)
        c_base_47 = torch.sigmoid(5.0 * (torch.tanh(u_base[:, 47]) - 0.5))
        c_push_47 = torch.sigmoid(5.0 * (act_push[:, 47] - 0.5))
        self.assertLess(float(c_base_47.max()), 0.001)
        self.assertGreater(float(c_push_47.min()), 0.35)

    def test_compact238_features_invariant_to_tendon_noise_and_ppo_step(self):
        torch.manual_seed(19)
        mean = torch.zeros(2289)
        scale = torch.ones(2289)
        obs_a = _calm_obs(16)
        obs_a[:, :171] = 0.2 * torch.randn((16, 171))
        obs_a[:, 2271:2314] = 0.2 * torch.randn((16, 43))
        obs_b = obs_a.clone()
        obs_b[:, 171:2271] = 5.0 * torch.randn((16, 2100))

        feat_a = compute_compact_priv_features_v4(obs_a, mean, scale)
        feat_b = compute_compact_priv_features_v4(obs_b, mean, scale)
        self.assertEqual(feat_a.shape, (16, COMPACT_PRIV_FEAT_DIM))
        self.assertTrue(torch.equal(feat_a, feat_b))

        basis = torch.randn((NUM_SYNERGIES, 138)) * 0.25
        teacher = MomentArmSynergyTeacher(
            mean, scale, basis, control_space='exc', obs_mode='compact238',
        )
        popt = torch.optim.Adam(teacher.parameters(), lr=1.8e-4)
        B = 512
        obs = _calm_obs(B)
        is_dec = torch.zeros(B, dtype=torch.bool)
        is_dec[:B // 2] = True
        obs[:B // 2, 2304] = -120.0
        obs[:B // 2, :2289] = 0.25 * torch.randn((B // 2, 2289))
        with torch.no_grad():
            mz, ls = teacher.dist_params(obs)
            z = mz + torch.exp(ls) * torch.randn_like(mz)
            old_lp = torch.where(is_dec, diag_log_prob(mz, ls, z), torch.zeros(B))
        adv = torch.randn(B)
        st = synergy_ppo_update(
            teacher, popt, obs, z, old_lp, adv, is_dec,
            epochs=4, minibatch=256, clip=0.20, target_kl=0.045, lr_mult=1.0, base_lr=1.8e-4, z_reg=5e-4,
        )
        self.assertEqual(st['reverted'], 0)
        self.assertGreater(st['actor_steps'], 0)
        self.assertTrue(all(torch.isfinite(p).all() for p in teacher.parameters()))

    def test_u_clip_identity_breakthrough_and_ppo_step(self):
        torch.manual_seed(23)
        basis = torch.zeros((NUM_SYNERGIES, 138), dtype=torch.float32)
        basis[22, 47] = 1.0
        mean = torch.zeros(2289)
        scale = torch.ones(2289)
        t_u = MomentArmSynergyTeacher(mean, scale, basis, control_space='u', obs_mode='compact238').eval()
        t_clip = MomentArmSynergyTeacher(mean, scale, basis, control_space='u_clip', obs_mode='compact238').eval()

        u_sat = torch.full((4, 138), -3.0, dtype=torch.float32)
        u_sat[:, :44] = 3.0
        z_zero = torch.zeros((4, NUM_SYNERGIES), dtype=torch.float32)
        self.assertTrue(torch.equal(t_clip.project_u(u_sat, z_zero), u_sat))

        u_arm = torch.full((4, 138), -2.8, dtype=torch.float32)
        z_push = torch.zeros((4, NUM_SYNERGIES), dtype=torch.float32)
        z_push[:, 22] = 2.8  # 5*tanh(2.8/5) ~ +2.54
        c_u = torch.sigmoid(5.0 * (t_u.project_action(u_arm, z_push)[:, 47] - 0.5))
        c_clip = torch.sigmoid(5.0 * (t_clip.project_action(u_arm, z_push)[:, 47] - 0.5))
        self.assertLess(float(c_u.max()), 0.05)
        self.assertGreater(float(c_clip.min()), 0.70)

        t_ppo = MomentArmSynergyTeacher(
            mean, scale, torch.randn((NUM_SYNERGIES, 138)) * 0.25, control_space='u_clip', obs_mode='compact238',
        )
        popt = torch.optim.Adam(t_ppo.parameters(), lr=1.5e-4)
        B = 512
        obs = _calm_obs(B)
        is_dec = torch.zeros(B, dtype=torch.bool)
        is_dec[:B // 2] = True
        obs[:B // 2, 2304] = -120.0
        obs[:B // 2, :2289] = 0.25 * torch.randn((B // 2, 2289))
        with torch.no_grad():
            mz, ls = t_ppo.dist_params(obs)
            z = mz + torch.exp(ls) * torch.randn_like(mz)
            old_lp = torch.where(is_dec, diag_log_prob(mz, ls, z), torch.zeros(B))
        adv = torch.randn(B)
        w_before = t_ppo.z_head.weight.detach().clone()
        st = synergy_ppo_update(
            t_ppo, popt, obs, z, old_lp, adv, is_dec,
            epochs=4, minibatch=256, clip=0.20, target_kl=0.04, lr_mult=1.0, base_lr=1.5e-4, z_reg=5e-4,
        )
        self.assertEqual(st['reverted'], 0)
        self.assertGreater(st['actor_steps'], 0)
        self.assertGreater(float((t_ppo.z_head.weight.detach() - w_before).abs().max()), 0.0)

    def test_shield_base_obs_and_advance_act_shadow(self):
        class _NormStub:
            def __init__(self):
                self.mean = torch.zeros(2289)
                self.scale = torch.ones(2289)

            def normalize(self, raw):
                return torch.cat(((raw[:, :2289] - self.mean) / self.scale, raw[:, 2289:]), dim=-1)

        stub = _NormStub()
        raw = torch.randn((4, 2304))
        raw[:, 871:2271] = 8.0 * torch.sign(torch.randn((4, 1400)))
        act_shadow = torch.full((4, 700), 0.25)
        is_rec = torch.tensor([True, True, False, False])
        act_valid = torch.tensor([1.0, 0.0, 1.0, 0.0])

        raw_j, cur_shadow = shield_base_obs(raw, is_rec, act_shadow, act_valid, stub)
        # World 0 (is_rec & act_valid==1): shielded 171:871 and clamped 871:2271, preserved 0:171 and 2271:2304
        self.assertTrue(torch.equal(raw_j[0, :171], raw[0, :171]))
        self.assertTrue(torch.equal(raw_j[0, 2271:2304], raw[0, 2271:2304]))
        self.assertTrue(torch.equal(raw_j[0, 171:871], act_shadow[0]))
        self.assertLessEqual(float(raw_j[0, 871:2271].abs().max()), 3.0001)
        self.assertTrue(torch.equal(cur_shadow[0], act_shadow[0]))
        # Worlds 1, 2, 3 (~(is_rec & act_valid==1)): exact no-op and cur_shadow tracks raw[:, 171:871]
        for wi in (1, 2, 3):
            self.assertTrue(torch.equal(raw_j[wi], raw[wi]))
            self.assertTrue(torch.equal(cur_shadow[wi], raw[wi, 171:871]))

        gi = torch.arange(700) % 138
        u_base = torch.zeros((4, 138))
        nxt = advance_act_shadow(cur_shadow, u_base, gi)
        self.assertEqual(nxt.shape, (4, 700))
        self.assertTrue(torch.isfinite(nxt).all())


if __name__ == '__main__':
    unittest.main()
