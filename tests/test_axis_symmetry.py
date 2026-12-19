"""Tests for exact left-right sagittal mirror symmetry of MS-Human-700 and axis_loco_v1."""
from __future__ import annotations

import json
import unittest

import mujoco
import numpy as np
import torch

from human_fly.axis_symmetry import (
    build_obs164_act37_mirror_maps,
    build_qpos_qvel_mirror_maps,
    mirror_qpos_qvel,
    swap_rl_name,
    symmetrize_obs_norm_,
)
from human_fly.free_mocap import BODY, PREPARED
from human_fly.muscle_mapper import extract_skeleton_structure
from human_fly.warp_observations import physical_batch
from scripts.train_axis_loco_teacher import OBS_DIM_AXIS, compute_axis_obs
from scripts.train_hier_omni_teacher import ACT_DIM, LatticeActor, RunningObsNorm, build_default_pose_and_spans


class TestAxisSymmetry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_binary_path(str(BODY))
        cls.struct = extract_skeleton_structure(cls.model)
        cls.key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
        cls.body_id = {cls.model.body(i).name: i for i in range(cls.model.nbody)}
        cls.pelv_id = cls.body_id['pelvis']
        cls.floor_z = float(cls.model.geom_pos[cls.model.geom('floor').id, 2])
        cls.q_def_np, _, _, cls.half_rng_np = build_default_pose_and_spans(cls.struct)

    def test_qpos_qvel_and_obs164_mirror_exact(self):
        rng = np.random.default_rng(12345)
        q_maps = build_qpos_qvel_mirror_maps(self.model)
        m_maps = build_obs164_act37_mirror_maps(self.struct)
        op, osgn = m_maps['obs_perm'], m_maps['obs_sign']
        ap, asgn = m_maps['act_perm'], m_maps['act_sign']

        # Involutions
        self.assertEqual(np.max(np.abs(op[op] - np.arange(164))), 0)
        self.assertEqual(np.max(np.abs(osgn[op] * osgn - 1.0)), 0.0)
        self.assertEqual(np.max(np.abs(ap[ap] - np.arange(37))), 0)
        self.assertEqual(np.max(np.abs(asgn[ap] * asgn - 1.0)), 0.0)

        # Build valid pose perturbed within joint limits + root tilt/yaw
        q0 = self.model.qpos0.copy()
        q0[0] = 0.25
        q0[1] = -0.15
        q0[2] = 0.94
        quat = np.empty(4, dtype=np.float64)
        axis = np.array([0.2, -0.3, 0.9])
        axis /= np.linalg.norm(axis)
        mujoco.mju_axisAngle2Quat(quat, axis, 0.35)
        mujoco.mju_mulQuat(q0[3:7], quat, q0[3:7])
        for j_i, qa in enumerate(self.struct.indep_qpos_idx):
            lo, hi = self.struct.jnt_lo[j_i], self.struct.jnt_hi[j_i]
            q0[qa] = float(rng.uniform(0.6 * lo, 0.6 * hi))
        v0 = rng.normal(0.0, 0.5, size=self.model.nv)
        v0[:3] = [1.1, -0.2, 0.05]

        d_init = mujoco.MjData(self.model)
        d_init.qpos[:] = q0
        d_init.qvel[:] = v0
        mujoco.mj_step(self.model, d_init)  # resolve slave equality constraints consistently
        q0 = d_init.qpos.copy()
        v0 = d_init.qvel.copy()

        qm, vm = mirror_qpos_qvel(q0, v0, q_maps)
        d0 = mujoco.MjData(self.model)
        d0.qpos[:] = q0
        d0.qvel[:] = v0
        mujoco.mj_forward(self.model, d0)

        dm = mujoco.MjData(self.model)
        dm.qpos[:] = qm
        dm.qvel[:] = vm
        mujoco.mj_forward(self.model, dm)

        sw = np.diag([1.0, -1.0, 1.0])
        max_pos_err = 0.0
        for b in range(1, int(self.model.nbody)):
            nm = self.model.body(b).name
            pnm = swap_rl_name(nm)
            pb = self.body_id[pnm] if (pnm is not None and pnm in self.body_id) else b
            err = float(np.linalg.norm(dm.xpos[pb] - (sw @ d0.xpos[b])))
            max_pos_err = max(max_pos_err, err)
        self.assertLess(max_pos_err, 1e-6)

        # Verify obs164 exact mirror equivariance
        tr_id, cr_id = self.body_id['toes_r'], self.body_id['calcn_r']
        tl_id, cl_id = self.body_id['toes_l'], self.body_id['calcn_l']

        def _obs(d, cmd4_l, a_prev, frc, imp, boh):
            vals = dict(
                qpos=torch.from_numpy(d.qpos.astype(np.float32)).unsqueeze(0),
                qvel=torch.from_numpy(d.qvel.astype(np.float32)).unsqueeze(0),
                act=torch.from_numpy(d.act.astype(np.float32)).unsqueeze(0),
                xpos=torch.from_numpy(d.xpos.astype(np.float32)).unsqueeze(0),
                xmat=torch.from_numpy(d.xmat.reshape(self.model.nbody, 3, 3).astype(np.float32)).unsqueeze(0),
                actuator_length=torch.from_numpy(d.actuator_length.astype(np.float32)).unsqueeze(0),
                actuator_velocity=torch.from_numpy(d.actuator_velocity.astype(np.float32)).unsqueeze(0),
            )
            phys = physical_batch(vals, self.key_ids, self.pelv_id)
            aux = torch.cat((torch.zeros((1, 15)), torch.tensor([frc]), torch.tensor([imp]), torch.tensor([boh])), dim=1).float()
            raw2314 = torch.cat((phys, aux), dim=1)
            fc4 = torch.tensor([[
                d.xpos[tr_id, 2] - self.floor_z, d.xpos[cr_id, 2] - self.floor_z,
                d.xpos[tl_id, 2] - self.floor_z, d.xpos[cl_id, 2] - self.floor_z,
            ]], dtype=torch.float32)
            o, _, _ = compute_axis_obs(
                raw2314, vals['qpos'], vals['qvel'],
                torch.from_numpy(self.struct.indep_qpos_idx), torch.from_numpy(self.struct.indep_dof_idx),
                torch.from_numpy(self.q_def_np), torch.from_numpy(self.half_rng_np),
                fc4, torch.from_numpy(a_prev), torch.tensor([cmd4_l], dtype=torch.float32),
            )
            return o[0].numpy()

        a0 = rng.uniform(-0.5, 0.5, size=(1, 37)).astype(np.float32)
        am = (a0[:, ap] * asgn).astype(np.float32)
        o0 = _obs(d0, [1.05, 0.25, 0.60, -0.05], a0, [80.0, 35.0, 0.0], [15.0, 8.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        om = _obs(dm, [1.05, -0.25, -0.60, -0.05], am, [80.0, -35.0, 0.0], [15.0, -8.0, 0.0], [0.0, 0.0, 1.0, 0.0])
        self.assertLess(float(np.max(np.abs(om - o0[op] * osgn))), 1e-5)

        # Batched mirror check
        qb = np.stack([q0, qm], axis=0)
        vb = np.stack([v0, vm], axis=0)
        qmb, vmb = mirror_qpos_qvel(qb, vb, q_maps)
        self.assertLess(float(np.max(np.abs(qmb[0] - qm))), 1e-6)
        self.assertLess(float(np.max(np.abs(vmb[0] - vm))), 1e-6)

    def test_lattice_actor_equivariance_and_ckpt_compat(self):
        m_maps = build_obs164_act37_mirror_maps(self.struct)
        op_t = torch.from_numpy(m_maps['obs_perm'])
        osgn_t = torch.from_numpy(m_maps['obs_sign'])
        ap_t = torch.from_numpy(m_maps['act_perm'])
        asgn_t = torch.from_numpy(m_maps['act_sign'])

        norm = RunningObsNorm(OBS_DIM_AXIS)
        norm.mean.normal_()
        norm.var.uniform_(0.2, 2.0)
        symmetrize_obs_norm_(norm, op_t, osgn_t)

        actor = LatticeActor(obs_dim=OBS_DIM_AXIS, act_dim=ACT_DIM).eval()
        sd_keys = set(actor.state_dict().keys())
        actor.set_mirror_maps(op_t, osgn_t, ap_t, asgn_t)
        self.assertEqual(sd_keys, set(actor.state_dict().keys()))  # non-persistent buffers keep state_dict clean

        raw = torch.randn(8, OBS_DIM_AXIS)
        raw_m = raw[:, op_t] * osgn_t
        with torch.no_grad():
            a1 = actor.mean_only(norm(raw))
            a2 = actor.mean_only(norm(raw_m))[:, ap_t] * asgn_t
        self.assertLess(float((a1 - a2).abs().max()), 1e-6)

    def test_pelvis_heading_cs_360_pitch_continuity(self):
        from scripts.train_hier_omni_teacher import pelvis_heading_cs

        yaw = 0.72
        c0, s0 = np.cos(yaw), np.sin(yaw)
        # In world axes: yaw rotation around +Z, then pitch nose-down by theta around local right axis (-col2).
        # Let's construct exact orthonormal MuJoCo pelvis R:
        # Neutral: col0=(1,0,0) fwd, col1=(0,0,1) up, col2=col0 x col1=(0,-1,0) right.
        thetas = np.linspace(0.0, 2.0 * np.pi, 17, dtype=np.float32)
        mats = []
        for th in thetas:
            col0 = np.array([c0 * np.cos(th), s0 * np.cos(th), -np.sin(th)], dtype=np.float32)
            col1 = np.array([c0 * np.sin(th), s0 * np.sin(th), np.cos(th)], dtype=np.float32)
            mats.append(np.stack((col0, col1), axis=1))  # (3, 2)
        raw = torch.zeros((len(mats), 10), dtype=torch.float32)
        for i, m2 in enumerate(mats):
            raw[i, 1:7] = torch.from_numpy(m2.reshape(-1))
        ch, sh = pelvis_heading_cs(raw)
        self.assertLess(float((ch - c0).abs().max()), 1e-5)
        self.assertLess(float((sh - s0).abs().max()), 1e-5)

    def test_muscle_mapper_arm_kp_kd_scale(self):
        from human_fly.muscle_mapper import _ARM_DOFS, MuscleMapper, arm_muscle_indices

        m1 = MuscleMapper(self.struct)
        m2 = MuscleMapper(self.struct, arm_kp_scale=0.42, arm_kd_scale=0.60)
        for k, nm in enumerate(self.struct.indep_names):
            r_kp = float(m2.kp_default[k] / m1.kp_default[k])
            r_kd = float(m2.kd_default[k] / m1.kd_default[k])
            if nm in _ARM_DOFS:
                self.assertAlmostEqual(r_kp, 0.42, places=5)
                self.assertAlmostEqual(r_kd, 0.60, places=5)
            else:
                self.assertAlmostEqual(r_kp, 1.0, places=5)
                self.assertAlmostEqual(r_kd, 1.0, places=5)
        arm_m = arm_muscle_indices(self.struct, self.model)
        self.assertGreater(len(arm_m), 20)

    def test_vision_double_bar_roll_vs_duck_targets(self):
        from human_fly.flywire_dac_policy import cmd4_to_hub_targets
        from human_fly.flywire_dac_vision import VISION_DIM, encode_egocentric_scene_128, scene_target_cmd4

        def _eval_scene(bar_h_val: float):
            kw = dict(
                goal_dx=torch.tensor([3.5]), goal_dy=torch.tensor([0.0]),
                pace_mode=torch.tensor([1.15]),
                bar_active=torch.tensor([1.0]), bar_dx=torch.tensor([0.5]),
                bar_dy=torch.tensor([0.0]), bar_h=torch.tensor([bar_h_val]),
                obs_active=torch.tensor([0.0]), obs_dx=torch.tensor([12.0]),
                obs_dy=torch.tensor([0.0]), obs_r=torch.tensor([0.0]),
            )
            return encode_egocentric_scene_128(**kw), scene_target_cmd4(**kw)

        vis_duck, cmd_duck = _eval_scene(0.76)
        vis_roll, cmd_roll = _eval_scene(0.45)
        self.assertEqual(vis_duck.shape, (1, VISION_DIM))
        self.assertEqual(vis_roll.shape, (1, VISION_DIM))
        self.assertAlmostEqual(float(cmd_duck[0, 3]), -0.16, places=4)
        self.assertAlmostEqual(float(cmd_roll[0, 3]), -0.23, places=4)
        self.assertGreater(float(cmd_roll[0, 0]), 1.25)
        h_roll = cmd4_to_hub_targets(cmd_roll)
        self.assertLess(float(h_roll[0, 3]), -0.89)


if __name__ == '__main__':
    unittest.main()
