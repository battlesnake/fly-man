"""Unit tests for `scripts.train_hier_omni_teacher`."""
import math
from pathlib import Path
import unittest

import mujoco
import numpy as np
import torch

from human_fly.free_mocap import BODY
from human_fly.mocap_learning import rate_command
from human_fly.muscle_mapper import MuscleMapper, extract_cpu_moment, extract_skeleton_structure
from scripts.train_hier_omni_teacher import (
    ACT_DIM,
    OBS_DIM,
    FastTD3Actor,
    GPUReplayBuffer,
    LatticeActor,
    LatticeValueNet,
    RunningObsNorm,
    TwinC51Critic,
    actions_to_qdes,
    build_default_pose_and_spans,
    c51_project_target,
    compute_hier_obs,
    fasttd3_update,
    ppo_lattice_update,
)
from scripts.train_standalone_teacher import PRIV_OBS_RAW_DIM, StandaloneCaseSim


class TestHierOmniTeacher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = mujoco.MjModel.from_binary_path(str(BODY))
        cls.struct = extract_skeleton_structure(cls.model)
        cls.mapper = MuscleMapper(cls.struct, reg=1e-3, n_iters=10, compensate_passive=True)
        cls.q_def_np, cls.pos_span_np, cls.neg_span_np, cls.half_rng_np = build_default_pose_and_spans(cls.struct)
        cls.q_def = torch.from_numpy(cls.q_def_np)
        cls.pos_span = torch.from_numpy(cls.pos_span_np)
        cls.neg_span = torch.from_numpy(cls.neg_span_np)
        cls.half_rng = torch.from_numpy(cls.half_rng_np)
        cls.indep_q = torch.from_numpy(cls.struct.indep_qpos_idx)
        cls.indep_d = torch.from_numpy(cls.struct.indep_dof_idx)
        cls.jnt_lo = torch.from_numpy(cls.struct.jnt_lo)
        cls.jnt_hi = torch.from_numpy(cls.struct.jnt_hi)

    def test_hier_obs_yaw_invariance(self):
        torch.manual_seed(3)
        bsz = 4
        raw = torch.randn(bsz, PRIV_OBS_RAW_DIM)
        raw[:, 0] = 0.91
        raw[:, 1] = 1.0
        raw[:, 2] = 0.04
        raw[:, 3] = 0.0
        raw[:, 4] = 0.99
        qpos = torch.randn(bsz, self.struct.nq) * 0.1
        qvel = torch.randn(bsz, self.struct.nv) * 0.2
        fc4 = torch.rand(bsz, 4) * 0.15
        a_prev = torch.randn(bsz, ACT_DIM).clamp(-1, 1)
        vel_cmd = torch.tensor([[1.0, -0.3, 0.5]]).expand(bsz, -1)
        cue_mask = torch.zeros(bsz)

        obs0, c0, s0 = compute_hier_obs(
            raw, qpos, qvel, self.indep_q, self.indep_d, self.q_def, self.half_rng,
            fc4, a_prev, vel_cmd, cue_mask,
        )
        self.assertEqual(obs0.shape, (bsz, OBS_DIM))
        self.assertLess(float((c0 - 1.0).abs().max()), 1e-6)
        self.assertLess(float(s0.abs().max()), 1e-6)

        def rot_raw(r: torch.Tensor, deg: float) -> torch.Tensor:
            out = r.clone()
            th = math.radians(deg)
            c, s = math.cos(th), math.sin(th)
            for ix, iy in (
                (1, 3), (2, 4), (86, 87), (89, 90),
                *[(2271 + 3 * k, 2272 + 3 * k) for k in range(6)],
                (2304, 2305), (2307, 2308),
            ):
                x, y = r[:, ix], r[:, iy]
                out[:, ix] = c * x - s * y
                out[:, iy] = s * x + c * y
            return out

        for deg in (-150.0, -90.0, 45.0, 120.0):
            obs_r, _, _ = compute_hier_obs(
                rot_raw(raw, deg), qpos, qvel, self.indep_q, self.indep_d, self.q_def, self.half_rng,
                fc4, a_prev, vel_cmd, cue_mask,
            )
            diff = float((obs_r - obs0).abs().max())
            self.assertLess(diff, 1e-5, f'Yaw diff at {deg} deg: {diff}')

    def test_fasttd3_c51_and_update(self):
        torch.manual_seed(5)
        dev = torch.device('cpu')
        norm = RunningObsNorm(OBS_DIM)
        actor = FastTD3Actor()
        actor_t = FastTD3Actor()
        actor_t.load_state_dict(actor.state_dict())
        critic = TwinC51Critic()
        critic_t = TwinC51Critic()
        critic_t.load_state_dict(critic.state_dict())

        # Check exact C51 Bellman projection probability mass preservation
        p = torch.softmax(torch.randn(16, critic.num_atoms), dim=-1)
        rew = torch.randn(16) * 2.0 + 1.0
        term = torch.tensor([i % 5 == 0 for i in range(16)], dtype=torch.bool)
        proj = c51_project_target(p, rew, term, critic.support, gamma=0.99)
        self.assertLess(float((proj.sum(dim=-1) - 1.0).abs().max()), 1e-5)

        buf = GPUReplayBuffer(256, OBS_DIM, ACT_DIM, dev)
        obs = torch.randn(128, OBS_DIM)
        nobs = torch.randn(128, OBS_DIM)
        act = torch.tanh(torch.randn(128, ACT_DIM))
        r = torch.randn(128) + 1.5
        trm = torch.zeros(128, dtype=torch.bool)
        trm[:10] = True
        norm.update(obs)
        buf.add_batch(obs, act, r, nobs, trm)

        w0 = actor.head.weight.detach().clone()
        a_opt = torch.optim.AdamW(actor.parameters(), lr=3e-4)
        c_opt = torch.optim.AdamW(critic.parameters(), lr=3e-4)
        ref = [0]
        stats = fasttd3_update(
            actor, actor_t, critic, critic_t, norm, a_opt, c_opt, buf,
            batch_size=32, utd=2, update_step_ref=ref,
        )
        self.assertTrue(math.isfinite(stats['q_loss']) and math.isfinite(stats['a_loss']))
        self.assertGreater(float((actor.head.weight - w0).abs().max()), 1e-6)

    def test_ppo_lattice_stability(self):
        torch.manual_seed(9)
        actor = LatticeActor()
        norm = RunningObsNorm(OBS_DIM)
        a_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
        n_dec = 1024
        nobs = torch.randn(n_dec, OBS_DIM) * 0.5
        with torch.no_grad():
            dist = actor.dist(nobs)
            act = dist.sample().clamp(-1.0, 1.0)
            old_lp = dist.log_prob(act)
        adv = torch.randn(n_dec)
        dec = torch.ones(n_dec, dtype=torch.bool)
        stats = ppo_lattice_update(
            actor, a_opt, nobs, act, old_lp, adv, dec,
            epochs=4, minibatch=256, target_kl=0.06, lr_mult=1.0, base_lr=3e-4,
        )
        self.assertEqual(stats['reverted'], 0)
        self.assertGreater(stats['actor_steps'], 0)
        for p in actor.parameters():
            self.assertTrue(torch.isfinite(p).all())

    def test_end_to_end_mujoco_rollout(self):
        import json
        init_npz = Path('/home/mark/tmp/human-fly/agy/v2_selection_init_states.npz')
        cases_json = Path('artifacts/verification/common-native-review-v2-20261127/cases.json')
        with np.load(init_npz) as z:
            key_ids = z['key_body_ids'].tolist()
            states = {k: z[k].copy() for k in z.files if k != 'key_body_ids'}
        cases = json.loads(cases_json.read_text())['cases']
        c00 = next(c for c in cases if c['id'] == 'calm-000')
        cmd = rate_command('walk_forward', (1.0, 0.0), 1.0)
        body_id = {self.model.body(i).name: i for i in range(self.model.nbody)}
        sim = StandaloneCaseSim(self.model, key_ids, states, cmd, body_id, c00)

        norm = RunningObsNorm(OBS_DIM).eval()
        actor = FastTD3Actor().eval()
        tr_id, cr_id = body_id['toes_r'], body_id['calcn_r']
        tl_id, cl_id = body_id['toes_l'], body_id['calcn_l']
        a_filt = torch.zeros(1, ACT_DIM)
        vel_cmd = torch.tensor([[1.0, 0.0, 0.0]])
        cue = torch.ones(1)

        with torch.no_grad():
            for _ in range(20):
                raw = torch.from_numpy(sim.priv_obs_2314())[None]
                q = torch.from_numpy(sim.view.qpos.astype(np.float32))[None]
                v = torch.from_numpy(sim.view.qvel.astype(np.float32))[None]
                al = torch.from_numpy(sim.view.actuator_length.astype(np.float32))[None]
                av = torch.from_numpy(sim.view.actuator_velocity.astype(np.float32))[None]
                jm = torch.from_numpy(extract_cpu_moment(self.model, sim.view))[None]
                xp = sim.view.xpos
                fc4 = torch.tensor([[xp[tr_id, 2], xp[cr_id, 2], xp[tl_id, 2], xp[cl_id, 2]]], dtype=torch.float32)
                obs163, _, _ = compute_hier_obs(
                    raw, q, v, self.indep_q, self.indep_d, self.q_def, self.half_rng,
                    fc4, a_filt, vel_cmd, cue,
                )
                a_cmd = actor(norm(obs163))
                a_filt = 0.55 * a_filt + 0.45 * a_cmd
                q_des = actions_to_qdes(a_filt, self.q_def, self.pos_span, self.neg_span, self.jnt_lo, self.jnt_hi)
                act_700 = self.mapper.pd_targets_to_actions(q, v, al, av, jm, q_des)[0].numpy()
                sim.step_one(act_700)
                self.assertEqual(act_700.shape, (700,))
                self.assertTrue(np.isfinite(act_700).all())
        self.assertIsNone(sim.first_failure)


if __name__ == '__main__':
    unittest.main()
