"""Unit tests for `scripts.train_omni_unfrozen_teacher`."""
import math
import unittest

import mujoco
import torch

from human_fly.free_mocap import BODY
from scripts.train_omni_unfrozen_teacher import (
    C_MAX,
    C_MIN,
    OMNI_DIM,
    OMNI_FEAT_DIM,
    S_MAX,
    S_MIN,
    OmniUnfrozenTeacher,
    build_clean_synergy_basis,
    build_omni63_basis,
    canonicalize_yaw_obs,
    get_arm_obs_indices,
    omni_ppo_update,
    s_to_act,
    step_omni_hold,
    u_to_s,
    update_recovery_hysteresis,
)
from scripts.train_standalone_teacher import PRIV_OBS_RAW_DIM
from scripts.train_synergy_teacher import NUM_SYNERGIES


class TestOmniUnfrozenTeacher(unittest.TestCase):
    def test_s_ctrl_round_trip(self):
        u = torch.linspace(-1.4, 1.4, 100)
        s = u_to_s(u)
        self.assertTrue(((s >= S_MIN - 1e-6) & (s <= S_MAX + 1e-6)).all())
        act = s_to_act(s)
        c_from_u = torch.sigmoid(5.0 * (torch.tanh(u) - 0.5)).clamp(C_MIN, C_MAX)
        c_from_act = torch.sigmoid(5.0 * (act - 0.5))
        max_c_err = float((c_from_act - c_from_u).abs().max())
        self.assertLess(max_c_err, 1e-5)
        u_back = torch.atanh(act.clamp(-0.999999, 0.999999))
        self.assertLess(float((u_back - u).abs().max()), 1e-5)

    def test_yaw_canonicalization_invariance(self):
        torch.manual_seed(7)
        obs0 = torch.randn(4, PRIV_OBS_RAW_DIM)
        # Ensure non-degenerate initial heading along +x
        obs0[:, 1] = 1.0
        obs0[:, 2] = 0.05
        obs0[:, 3] = 0.0
        obs0[:, 4] = 0.99
        can0, c0, s0 = canonicalize_yaw_obs(obs0)
        self.assertLess(float((c0 - 1.0).abs().max()), 1e-6)
        self.assertLess(float(s0.abs().max()), 1e-6)

        def rot_obs(obs: torch.Tensor, deg: float) -> torch.Tensor:
            out = obs.clone()
            th = math.radians(deg)
            c, s = math.cos(th), math.sin(th)
            for ix, iy in (
                (1, 3), (2, 4), (86, 87), (89, 90),
                *[(2271 + 3 * k, 2272 + 3 * k) for k in range(6)],
                (2304, 2305), (2307, 2308),
            ):
                x = obs[:, ix]
                y = obs[:, iy]
                out[:, ix] = c * x - s * y
                out[:, iy] = s * x + c * y
            return out

        for deg in (-150.0, -90.0, 45.0, 120.0):
            o_rot = rot_obs(obs0, deg)
            can_rot, _, _ = canonicalize_yaw_obs(o_rot)
            diff = float((can_rot - can0).abs().max())
            self.assertLess(diff, 1e-5, f'Failed yaw invariance at {deg} deg: diff={diff}')

    def test_clean_synergy_basis_isolation(self):
        import json
        from pathlib import Path
        from human_fly.sequence_bank import group_mapping

        model = mujoco.MjModel.from_binary_path(str(BODY))
        groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        _, gi_np = group_mapping(groups)
        gi = torch.from_numpy(gi_np).long()

        b31 = build_clean_synergy_basis(model, gi, states_list=None)
        self.assertEqual(b31.shape, (NUM_SYNERGIES, 138))
        # Unit L2 norm per row
        self.assertLess(float((b31.norm(dim=1) - 1.0).abs().max()), 1e-5)

        # Arm rows (21..30) must have ZERO leakage to legs (0:44), LD (44,45,67,68), PECM (53,54,76,77), or trunk/neck (90:138)
        self.assertEqual(float(b31[21:31, :44].abs().max()), 0.0)
        self.assertEqual(float(b31[21:31, [44, 45, 53, 54, 67, 68, 76, 77]].abs().max()), 0.0)
        self.assertEqual(float(b31[21:31, 90:].abs().max()), 0.0)
        # Leg rows (0..11) must have ZERO leakage to upper body (44..137)
        self.assertEqual(float(b31[0:12, 44:].abs().max()), 0.0)
        # Arm obs indices check
        arm_q, arm_v = get_arm_obs_indices(model)
        self.assertEqual(len(arm_q), 40)
        self.assertEqual(len(arm_v), 40)
        self.assertTrue(all(7 <= q < 86 for q in arm_q))
        self.assertTrue(all(92 <= v < 171 for v in arm_v))

    def test_hysteresis_hold_and_ppo_kl_stability(self):
        torch.manual_seed(11)
        b31 = torch.randn(NUM_SYNERGIES, 138)
        b31 = b31 / b31.norm(dim=1, keepdim=True)
        s_samples = torch.rand(64, 138) * 0.6 + 0.1
        s_mean, v_walk32, basis_m63 = build_omni63_basis(s_samples, b31)

        teacher = OmniUnfrozenTeacher(
            mean=torch.zeros(2289),
            scale=torch.ones(2289),
            s_mean=s_mean,
            v_walk32=v_walk32,
            basis_m63=basis_m63,
            walk_u_mean=torch.zeros(138),
            walk_basis_q=torch.randn(138, 63),
        )
        teacher.freeze_walk()

        # Test hysteresis: enter -> min 75 ticks -> 25 calm ticks -> exit
        n = 2
        in_rec = torch.zeros(n, dtype=torch.bool)
        rt = torch.zeros(n)
        cs = torch.zeros(n)
        hold_rem = torch.zeros(n)
        held_z = torch.zeros(n, OMNI_DIM)
        z_cur = torch.zeros(n, OMNI_DIM)

        # World 0 triggers instability on tick 0, then calm for ticks 1..100
        for tk in range(105):
            trig = torch.tensor([tk == 0, False])
            c_y = torch.ones(n)
            s_y = torch.zeros(n)
            in_rec, entered, rt, cs = update_recovery_hysteresis(trig, c_y, s_y, in_rec, rt, cs)
            mz = torch.full((n, OMNI_DIM), 1.5)
            ls = torch.zeros(n, OMNI_DIM)
            z_cur, held_z, is_dec, lp, hold_rem, _ = step_omni_hold(
                in_rec, entered, hold_rem, held_z, z_cur, mz, ls,
                hold_ticks=3, alpha_smooth=0.45, deterministic=True,
            )
            if tk == 0:
                self.assertTrue(bool(in_rec[0]) and bool(entered[0]) and bool(is_dec[0]))
                self.assertFalse(bool(in_rec[1]))
                # Bumpless transfer: z_cur == mz at entry when deterministic
                self.assertLess(float((z_cur[0] - 1.5).abs().max()), 1e-6)
            if tk == 73:
                # 74 ticks elapsed (< 75) -> still in_rec
                self.assertTrue(bool(in_rec[0]))
            if tk == 74:
                # tick 0..74 = 75 ticks with calm_streak=74 >= 25 -> exits on tick 74!
                self.assertFalse(bool(in_rec[0]))

        # Realistic 16-minibatch (n_dec=8192, minibatch=512) PPO stability check
        popt = torch.optim.Adam(teacher.rec_parameters(), lr=3.0e-4)
        n_dec = 8192
        f474 = torch.randn(n_dec, OMNI_FEAT_DIM) * 0.5
        with torch.no_grad():
            mz0, ls0 = teacher.rec_dist_params(f474)
            z_cmd = mz0 + torch.exp(ls0) * torch.randn_like(mz0)
            from scripts.train_standalone_teacher import diag_log_prob
            old_lp = diag_log_prob(mz0, ls0, z_cmd)
        adv = torch.randn(n_dec)
        dec = torch.ones(n_dec, dtype=torch.bool)

        stats = omni_ppo_update(
            teacher, popt, f474, z_cmd, old_lp, adv, dec,
            epochs=4, minibatch=512, clip=0.20, target_kl=0.08, lr_mult=1.0, base_lr=3.0e-4,
        )
        self.assertEqual(stats['reverted'], 0)
        self.assertLessEqual(stats['kl'], 0.16)
        self.assertGreater(stats['actor_steps'], 0)
        for p in teacher.rec_parameters():
            self.assertTrue(torch.isfinite(p).all())
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())


if __name__ == '__main__':
    unittest.main()
