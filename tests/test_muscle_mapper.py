"""Verification suite for `human_fly.muscle_mapper`."""
import json
from pathlib import Path
import time
import unittest

import mujoco
import numpy as np
import torch

from human_fly.free_mocap import BODY
from human_fly.muscle_mapper import (
    MuscleMapper,
    excitations_to_actions,
    extract_cpu_moment,
    extract_skeleton_structure,
)

INIT_STATES_NPZ = Path('/home/mark/tmp/human-fly/agy/v2_selection_init_states.npz')
MOCAP_WALK_NPZ = Path('artifacts/mocap/oriented-curriculum-20261104/walk/reference.npz')
MOCAP_STANCE_NPZ = Path('artifacts/mocap/oriented-curriculum-20261104/stance/reference.npz')


def _controls_from_actions_np(act: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-5.0 * (np.clip(act, -1.0, 1.0) - 0.5)))


def _hand_span(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    pid = model.body('pelvis').id
    hr = data.xpos[model.body('proximal_row_r').id]
    hl = data.xpos[model.body('proximal_row_l').id]
    pv = data.xpos[pid]
    rot = data.xmat[pid].reshape(3, 3)
    hx, hy = float(rot[0, 0]), float(rot[1, 0])
    hn = max(1e-6, math.hypot(hx, hy))
    c, s = hx / hn, hy / hn
    out_r = -(-s * float(hr[0] - pv[0]) + c * float(hr[1] - pv[1]))
    out_l = (-s * float(hl[0] - pv[0]) + c * float(hl[1] - pv[1]))
    return float(out_r + out_l)


import math


class TestMuscleMapper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_binary_path(str(BODY))
        cls.struct = extract_skeleton_structure(cls.model)
        cls.mapper = MuscleMapper(cls.struct, reg=1e-3, n_iters=12, compensate_passive=True)
        cls.name_to_idx = {nm: i for i, nm in enumerate(cls.struct.indep_names)}
        with np.load(INIT_STATES_NPZ) as z:
            keys = sorted(k for k in z.files if k != 'key_body_ids')
            cls.walk_states = [z[k].copy() for k in keys[:8]]

    def test_muscle_active_force_exact_match(self):
        rng = np.random.default_rng(123)
        data = mujoco.MjData(self.model)
        max_rel_err = 0.0
        max_pas_err = 0.0
        max_tau_identity_err = 0.0

        for idx, st in enumerate(self.walk_states[:6]):
            mujoco.mj_resetData(self.model, data)
            if len(st) == mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION):
                mujoco.mj_setState(self.model, data, st, mujoco.mjtState.mjSTATE_INTEGRATION)
            if idx > 0:
                data.qpos[self.struct.indep_qpos_idx] += rng.uniform(-0.18, 0.18, size=self.struct.n_indep)
                data.qvel[self.struct.indep_dof_idx] += rng.uniform(-1.5, 1.5, size=self.struct.n_indep)
            data.act[:] = 0.0
            mujoco.mj_forward(self.model, data)
            f0 = data.actuator_force.copy()
            qfrc0 = data.qfrc_actuator[6:].copy()
            act_rand = rng.uniform(0.05, 0.95, size=self.struct.nu)
            data.act[:] = act_rand
            mujoco.mj_forward(self.model, data)
            f_rand = data.actuator_force.copy()
            qfrc_rand = data.qfrc_actuator[6:].copy()
            data.act[:] = 1.0
            mujoco.mj_forward(self.model, data)
            f1 = data.actuator_force.copy()
            f_act_mj = f1 - f0

            qpos_t = torch.from_numpy(data.qpos.copy())[None].float()
            alen_t = torch.from_numpy(data.actuator_length.copy())[None].float()
            avel_t = torch.from_numpy(data.actuator_velocity.copy())[None].float()
            jm_t = torch.from_numpy(extract_cpu_moment(self.model, data))[None].float()

            with torch.no_grad():
                f_act_pred = self.mapper.muscle_active_force(alen_t, avel_t)[0].numpy()
                f_pas_pred = self.mapper.muscle_passive_force(alen_t)[0].numpy()
                a_mat, tau_pas = self.mapper.build_torque_matrix(qpos_t, alen_t, avel_t, jm_t)
                c_mat = self.mapper.compute_constraint_jacobian(qpos_t)[0].numpy()

                rel_err = float(np.max(np.abs(f_act_pred - f_act_mj)) / max(1.0, np.max(np.abs(f_act_mj))))
                pas_err = float(np.max(np.abs(f_pas_pred - f0)))
                tau_pred = (tau_pas[0] + a_mat[0] @ torch.from_numpy(act_rand).float()).numpy()
                tau_mj = c_mat.T @ qfrc_rand
                tau_id_err = float(np.max(np.abs(tau_pred - tau_mj)))
                max_rel_err = max(max_rel_err, rel_err)
                max_pas_err = max(max_pas_err, pas_err)
                max_tau_identity_err = max(max_tau_identity_err, tau_id_err)

        print(
            f'\n[Test 1] active_rel_err={max_rel_err:.2e}, passive_max_err={max_pas_err:.2e} N, '
            f'A@act identity err={max_tau_identity_err:.2e} Nm',
            flush=True,
        )
        self.assertLess(max_rel_err, 1e-3)
        self.assertLess(max_pas_err, 1e-1)
        self.assertLess(max_tau_identity_err, 1e-1)

    def test_torque_tracking_accuracy(self):
        rng = np.random.default_rng(42)
        data = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, data)
        mujoco.mj_setState(self.model, data, self.walk_states[0], mujoco.mjtState.mjSTATE_INTEGRATION)
        # Raise shoulder slightly out of neutral 0-rad gimbal lock to match walking/recovery poses
        data.qpos[self.struct.indep_qpos_idx[self.name_to_idx['shoulder_elv_r']]] = 0.25
        data.qpos[self.struct.indep_qpos_idx[self.name_to_idx['shoulder_elv_l']]] = 0.25
        mujoco.mj_forward(self.model, data)

        bsz = 32
        qpos_t = torch.from_numpy(data.qpos.copy())[None].float().expand(bsz, -1)
        alen_t = torch.from_numpy(data.actuator_length.copy())[None].float().expand(bsz, -1)
        avel_t = torch.from_numpy(data.actuator_velocity.copy())[None].float().expand(bsz, -1)
        jm_t = torch.from_numpy(extract_cpu_moment(self.model, data))[None].float().expand(bsz, -1, -1)

        with torch.no_grad():
            a_mat, _ = self.mapper.build_torque_matrix(qpos_t, alen_t, avel_t, jm_t)
            # Sample truly feasible torques generated by smooth random excitations in [0.05, 0.70]
            c_true = torch.from_numpy(rng.uniform(0.05, 0.70, size=(bsz, self.struct.nu))).float()
            tau_targ = torch.bmm(a_mat, c_true.unsqueeze(-1)).squeeze(-1)

            c_sol = self.mapper.solve_excitations(a_mat, tau_targ, n_iters=15)
            tau_got = torch.bmm(a_mat, c_sol.unsqueeze(-1)).squeeze(-1)

            w = 1.0 / self.mapper.tau_scale
            t_w = tau_targ * w[None, :]
            g_w = tau_got * w[None, :]
            cos = torch.nn.functional.cosine_similarity(g_w, t_w, dim=1)
            nrmse = torch.linalg.vector_norm(g_w - t_w, dim=1) / torch.linalg.vector_norm(t_w, dim=1).clamp_min(1e-6)

        mean_cos = float(cos.mean())
        mean_nrmse = float(nrmse.mean())
        print(f'[Test 2] torque cosine={mean_cos:.4f}, nrmse={mean_nrmse:.4f}', flush=True)
        self.assertGreater(mean_cos, 0.96)
        self.assertLess(mean_nrmse, 0.08)

    def test_closed_loop_arm_fling_backstep_crossover(self):
        data = mujoco.MjData(self.model)

        def run_segment(targets: dict[str, float], ticks: int):
            mujoco.mj_resetData(self.model, data)
            mujoco.mj_setState(self.model, data, self.walk_states[0], mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(self.model, data)
            q_des_np = data.qpos[self.struct.indep_qpos_idx].copy()
            q0 = q_des_np.copy()
            for nm, val in targets.items():
                q_des_np[self.name_to_idx[nm]] = val
            q_des = torch.from_numpy(q_des_np)[None].float()

            max_span = _hand_span(self.model, data)
            for _ in range(ticks):
                qpos_t = torch.from_numpy(data.qpos.copy())[None].float()
                qvel_t = torch.from_numpy(data.qvel.copy())[None].float()
                alen_t = torch.from_numpy(data.actuator_length.copy())[None].float()
                avel_t = torch.from_numpy(data.actuator_velocity.copy())[None].float()
                jm_t = torch.from_numpy(extract_cpu_moment(self.model, data))[None].float()
                with torch.no_grad():
                    act = self.mapper.pd_targets_to_actions(qpos_t, qvel_t, alen_t, avel_t, jm_t, q_des)[0].numpy()
                data.ctrl[:] = _controls_from_actions_np(act)
                mujoco.mj_step(self.model, data, nstep=10)
                max_span = max(max_span, _hand_span(self.model, data))
            q_end = data.qpos[self.struct.indep_qpos_idx].copy()
            return q0, q_end, max_span

        # 1) Bilateral outward arm fling within 0.40s (20 ticks)
        _, q_end_arm, max_span = run_segment(
            {
                'shoulder_elv_r': 1.50, 'shoulder_elv_l': 1.50,
                'elbow_flexion_r': 0.20, 'elbow_flexion_l': 0.20,
                'elv_angle_r': 0.00, 'elv_angle_l': 0.00,
            },
            ticks=20,
        )
        sh_r_end = float(q_end_arm[self.name_to_idx['shoulder_elv_r']])
        sh_l_end = float(q_end_arm[self.name_to_idx['shoulder_elv_l']])
        print(f'[Test 3a] arm_fling 0.40s -> hand_span={max_span:.3f}m, sh_r={sh_r_end:.2f}, sh_l={sh_l_end:.2f}', flush=True)
        self.assertGreaterEqual(max_span, 1.20)

        # 2) Sudden backward hip swing & crossover adduction within 0.30s (15 ticks)
        q0_leg, q_end_leg, _ = run_segment(
            {'hip_flexion_r': -0.45, 'hip_adduction_l': 0.40, 'knee_angle_r': 0.45},
            ticks=15,
        )
        dflex_r = float(q_end_leg[self.name_to_idx['hip_flexion_r']] - q0_leg[self.name_to_idx['hip_flexion_r']])
        dadd_l = float(q_end_leg[self.name_to_idx['hip_adduction_l']] - q0_leg[self.name_to_idx['hip_adduction_l']])
        print(
            f'[Test 3b] leg step 0.30s -> hip_flex_r delta={dflex_r:+.3f} (end={q_end_leg[self.name_to_idx["hip_flexion_r"]]:+.3f}), '
            f'hip_add_l delta={dadd_l:+.3f} (end={q_end_leg[self.name_to_idx["hip_adduction_l"]]:+.3f})',
            flush=True,
        )
        self.assertLess(q_end_leg[self.name_to_idx['hip_flexion_r']], -0.20)
        self.assertGreater(q_end_leg[self.name_to_idx['hip_adduction_l']], 0.15)

    def test_mocap_pose_tracking_and_speed(self):
        from human_fly.free_root import transfer
        from human_fly.mocap_learning import MODEL as EULER_MODEL

        old_model = mujoco.MjModel.from_xml_path(str(EULER_MODEL))
        old_data = mujoco.MjData(old_model)
        data = mujoco.MjData(self.model)
        euler_indep = self.struct.indep_qpos_idx - 1

        for label, npz_path in (('stance', MOCAP_STANCE_NPZ), ('walk', MOCAP_WALK_NPZ)):
            with np.load(npz_path) as z:
                q_ref = z['qpos']
                v_ref = z['qvel']
            mujoco.mj_resetData(old_model, old_data)
            old_data.qpos[:] = q_ref[0]
            old_data.qvel[:] = v_ref[0]
            transfer(old_model, old_data, self.model, data)

            errs = []
            for k in range(1, min(10, len(q_ref))):
                q_des_np = q_ref[k, euler_indep].astype(np.float32)
                q_des = torch.from_numpy(q_des_np)[None].float()
                for _ in range(2):  # 2 x 20ms = 40ms frame dt
                    qpos_t = torch.from_numpy(data.qpos.copy())[None].float()
                    qvel_t = torch.from_numpy(data.qvel.copy())[None].float()
                    alen_t = torch.from_numpy(data.actuator_length.copy())[None].float()
                    avel_t = torch.from_numpy(data.actuator_velocity.copy())[None].float()
                    jm_t = torch.from_numpy(extract_cpu_moment(self.model, data))[None].float()
                    with torch.no_grad():
                        act = self.mapper.pd_targets_to_actions(qpos_t, qvel_t, alen_t, avel_t, jm_t, q_des)[0].numpy()
                    data.ctrl[:] = _controls_from_actions_np(act)
                    mujoco.mj_step(self.model, data, nstep=10)
                q_err = float(np.sqrt(np.mean((data.qpos[self.struct.indep_qpos_idx] - q_des_np) ** 2)))
                errs.append(q_err)
            pelvis_z = float(data.xpos[self.model.body('pelvis').id, 2])
            print(f'[Test 4] {label:6s} mean_q_rmse={np.mean(errs):.3f} rad, pelvis_z={pelvis_z:.3f}m', flush=True)
            self.assertLess(float(np.mean(errs)), 0.30)
            self.assertGreater(pelvis_z, 0.70)

        # Benchmark batched PyTorch solver timing for B=1024 on CPU (informational) and GPU-equivalent flops
        b = 1024
        rng = np.random.default_rng(7)
        a_mat = torch.randn((b, self.struct.n_indep, self.struct.nu))
        tau_d = torch.randn((b, self.struct.n_indep)) * 50.0
        # Warmup
        _ = self.mapper.solve_excitations(a_mat[:16], tau_d[:16], n_iters=10)
        t0 = time.perf_counter()
        _ = self.mapper.solve_excitations(a_mat, tau_d, n_iters=10)
        cpu_ms = (time.perf_counter() - t0) * 1000.0
        print(f'[Test 4] B={b} CPU solve_excitations(10 iters): {cpu_ms:.1f} ms', flush=True)


if __name__ == '__main__':
    unittest.main()
