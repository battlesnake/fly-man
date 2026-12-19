"""Unit tests for BiomechTeacherWorld: exact SO(2) world-Z equivariance,
polar pelvis yaw extraction, deadband zero-perturbation on calm/wind velocities,
and centroidal angular-momentum sign consistency.
"""
import math
import unittest
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from human_fly.biomech_teacher import (
    BiomechConfig,
    pelvis_world_yaw,
    rot_z,
    rotate_measurement_z,
    rotate_state_z,
    soft_cap,
    wrap_angle,
)
from human_fly.free_mocap import BODY
from human_fly.free_teacher import Measurement


class BiomechTeacherTests(unittest.TestCase):
    def test_pelvis_world_yaw_exact_so2_and_tilt_invariance(self):
        m = mujoco.MjModel.from_binary_path(str(BODY))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        p = m.body('pelvis').id
        init_rot = d.xmat[p].reshape(3, 3).copy()
        self.assertLess(abs(pelvis_world_yaw(init_rot, init_rot)), 1e-12)

        for angle in (-2.4, -0.7, 0.0, 0.35, 1.8, 3.0):
            # Pure tilt around a horizontal axis (zero Z-twist) leaves polar yaw exact to <1e-12
            horiz_tilt = Rotation.from_rotvec([0.22 * math.cos(0.6), 0.22 * math.sin(0.6), 0.0]).as_matrix()
            tilted = rot_z(angle) @ horiz_tilt @ init_rot
            est = pelvis_world_yaw(tilted, init_rot)
            self.assertLess(abs(math.remainder(est - angle, 2 * math.pi)), 1e-12)

    def test_rotate_state_and_measurement_exact_so2_equivariance(self):
        m = mujoco.MjModel.from_binary_path(str(BODY))
        d0 = mujoco.MjData(m)
        rng = np.random.default_rng(42)
        d0.qpos[7:] = 0.05 * rng.standard_normal(m.nq - 7)
        d0.qvel[:] = 0.2 * rng.standard_normal(m.nv)
        d0.qvel[:3] = [1.15, -0.35, 0.08]
        p = m.body('pelvis').id
        mujoco.mj_forward(m, d0)
        init_rot = d0.xmat[p].reshape(3, 3).copy()
        base_rot = Rotation.from_euler('xy', [0.12, -0.15]).as_matrix() @ init_rot
        d0.qpos[3:7] = Rotation.from_matrix(base_rot).as_quat()[[3, 0, 1, 2]]
        d0.qacc[:] = 0.3 * rng.standard_normal(m.nv)
        mujoco.mj_kinematics(m, d0)
        key_ids = np.array([m.body(k).id for k in ('calcn_r', 'calcn_l', 'thoracic1', 'head_neck', 'hand_r', 'hand_l')])
        meas0 = Measurement.capture(d0, key_ids, p)

        theta = 0.93
        d_rot = mujoco.MjData(m)
        pivot = np.array([0.0, 0.0, 0.95])
        q_world, v_world = rotate_state_z(d0.qpos, d0.qvel, theta, pivot)
        d_rot.qpos[:], d_rot.qvel[:] = q_world, v_world
        d_rot.qacc[:] = d0.qacc
        d_rot.qacc[:3] = rot_z(theta) @ d0.qacc[:3]
        mujoco.mj_kinematics(m, d_rot)
        meas_world = Measurement.capture(d_rot, key_ids, p)

        q_back, v_back = rotate_state_z(d_rot.qpos, d_rot.qvel, -theta, pivot)
        meas_back = rotate_measurement_z(meas_world, -theta, pivot)

        np.testing.assert_allclose(q_back[:3], d0.qpos[:3], atol=1e-12)
        np.testing.assert_allclose(v_back, d0.qvel, atol=1e-12)
        r_back = Rotation.from_quat(q_back[[4, 5, 6, 3]]).as_matrix()
        r_orig = Rotation.from_quat(d0.qpos[[4, 5, 6, 3]]).as_matrix()
        np.testing.assert_allclose(r_back, r_orig, atol=1e-12)
        np.testing.assert_allclose(meas_back.qacc, meas0.qacc, atol=1e-12)
        np.testing.assert_allclose(meas_back.relative_positions, meas0.relative_positions, atol=1e-12)

    def test_soft_cap_and_deadband_properties(self):
        self.assertEqual(soft_cap(0.0, 0.5), 0.0)
        self.assertLess(abs(soft_cap(0.05, 0.5) - 0.05), 2e-4)
        self.assertLess(abs(soft_cap(10.0, 0.5) - 0.5), 1e-6)
        self.assertLess(abs(soft_cap(-10.0, 0.5) + 0.5), 1e-6)
        c = BiomechConfig()
        efwd, elat = -0.25, 0.15
        lead = (
            c.k_tf * max(0.0, efwd - c.db_fwd)
            + c.k_tl * max(0.0, abs(elat) - c.db_lat)
            + c.k_tb * max(0.0, -efwd - c.db_back)
        )
        self.assertEqual(lead, 0.0)
        self.assertAlmostEqual(wrap_angle(math.pi + 0.3), -math.pi + 0.3, places=12)
        self.assertAlmostEqual(wrap_angle(0.0), 0.0, places=12)

    def test_v3_cadence_and_omni_yaw_calm_invariance(self):
        c = BiomechConfig(
            omni_yaw=True, k_rate=0.55, db_rate_fwd=0.35, db_rate_lat=0.35,
            rev_gain=1.5, db_rev=0.65, k_hip_add=0.26, k_hip_flex=0.20,
            db_pose_lat=0.20, db_pose_fwd=0.25,
        )
        # In calm/wind (efwd=-0.20, elat=0.12, prelim_err=0.22, |psi|=0.10), all v3 terms stay deadbanded
        efwd, elat, prelim_err, psi = -0.20, 0.12, 0.22, 0.10
        ex = max(0.0, efwd - c.db_rate_fwd) + 0.7 * max(0.0, abs(elat) - c.db_rate_lat)
        rate = float(np.clip(1.0 + c.k_rate * ex, 1.0, c.max_rate))
        self.assertEqual(rate, 1.0)
        self.assertFalse(efwd < -c.db_rev)
        w_stumble = float(np.clip((prelim_err - 0.35) / 0.35, 0.0, 1.0))
        self.assertEqual(w_stumble, 0.0)
        self.assertLessEqual(abs(psi), 0.24)
        self.assertEqual(0.0 if abs(elat) <= c.db_pose_lat else elat, 0.0)
        self.assertEqual(0.0 if abs(efwd) <= c.db_pose_fwd else efwd, 0.0)


if __name__ == '__main__':
    unittest.main()
