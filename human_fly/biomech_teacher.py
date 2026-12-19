"""Biomechanics Teacher v2: SO(2) heading-adaptive frame, centroidal momentum,
deadbanded bidirectional swing-quickening, and bounded capture-point offsets.

Training/labelling expert only — never used at student evaluation time; every
learned motor command passes through the FlyWire connectome graph.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from human_fly.free_teacher import Measurement
from human_fly.resync_teacher import ResyncTeacherWorld


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def pelvis_world_yaw(rotation: np.ndarray, initial_rotation: np.ndarray) -> float:
    """Frobenius-optimal horizontal SO(2) yaw angle relative to initial_rotation (+X)."""
    rel = rotation @ initial_rotation.T
    return math.atan2(float(rel[1, 0] - rel[0, 1]), float(rel[0, 0] + rel[1, 1]))


def rotate_state_z(qpos: np.ndarray, qvel: np.ndarray, angle: float, pivot: np.ndarray):
    """Exact world-Z Euclidean symmetry transform on free-root (qpos, qvel)."""
    if abs(angle) < 1e-12:
        return qpos.copy(), qvel.copy()
    rz = rot_z(angle)
    q = qpos.copy()
    v = qvel.copy()
    q[:3] = pivot + rz @ (qpos[:3] - pivot)
    rot = rz @ Rotation.from_quat(qpos[[4, 5, 6, 3]]).as_matrix()
    q[3:7] = Rotation.from_matrix(rot).as_quat()[[3, 0, 1, 2]]
    v[:3] = rz @ qvel[:3]
    # Free-joint qvel[3:6] is body-frame angular velocity -> SO(2) world-Z invariant.
    return q, v


def rotate_measurement_z(m: Measurement, angle: float, pivot: np.ndarray) -> Measurement:
    """Exact world-Z Euclidean symmetry transform on pre-integration Measurement."""
    if abs(angle) < 1e-12:
        return m
    rz = rot_z(angle)
    q, v = rotate_state_z(m.qpos, m.qvel, angle, pivot)
    acc = m.qacc.copy()
    acc[:3] = rz @ m.qacc[:3]
    rel = (m.relative_positions.reshape(-1, 3) @ rz.T).reshape(-1).astype(m.relative_positions.dtype)
    return Measurement(
        qpos=q,
        qvel=v,
        qacc=acc,
        force=m.force,
        length=m.length,
        velocity=m.velocity,
        relative_positions=rel,
    )


def soft_cap(value: float, cap: float) -> float:
    if cap <= 0.0 or not math.isfinite(cap):
        return float(value)
    return float(cap * math.tanh(value / cap))


@dataclass
class BiomechConfig:
    k_fwd: float = 0.60
    k_lat: float = 0.60
    k_fwd_back: float = 0.60      # gain when efwd < 0 (front shove / backward velocity error)
    cap_fwd: float = 0.55         # metres: smooth tanh cap on forward capture offset (0 = uncapped)
    cap_lat: float = 0.50         # metres: smooth tanh cap on lateral capture offset (0 = uncapped)
    k_angmom: float = 0.0         # dimensionless L_COM/(m*h) coupling into effective velocity (m/s per m/s)
    k_angmom_fwd: float | None = None  # optional override for forward axis (None -> k_angmom)
    vel_source: str = 'com'       # 'pelvis' or 'com'
    vel_source_fwd: str | None = None  # optional override for forward axis (None -> vel_source)
    k_tf: float = 0.07            # s per (m/s): forward stumble swing-quickening
    db_fwd: float = 0.15          # m/s deadband for forward swing-quickening (protects calm & wind)
    k_tl: float = 0.05            # s per (m/s): lateral stumble swing-quickening
    db_lat: float = 0.25          # m/s deadband for lateral swing-quickening
    k_tb: float = 0.05            # s per (m/s): backward stumble swing-quickening (front shoves)
    db_back: float = 0.45         # m/s deadband for backward swing-quickening (protects headwind)
    max_lead: float = 0.14        # s maximum phase advance
    allow_neg_lead: bool = False  # True reproduces legacy symmetric k_time clip(-max_lead, max_lead)
    yaw_max: float = 0.25         # rad (~14.3 deg): max yaw error shown to teacher (0 = disable yaw adaptation)
    yaw_prio: float = 1.5         # suppress yaw-return torque during large |e_v| > 0.4 m/s stumbles
    yaw_deadband: float = 0.0     # rad: deadband yaw adaptation when |psi| <= yaw_deadband (0 = off)
    yaw_slew: float = 0.0         # rad/tick smooth slew limit when yaw_deadband > 0
    sprint_blend: bool = False    # attenuate COM/angmom lateral coupling during high-efwd forward sprints (back shoves)
    window_base: float = 0.22     # s base phase-estimator search window
    window_vel: float = 0.10      # s per (m/s) dynamic phase window widening during shumbles
    smooth_vref: bool = True      # use trajectory qvel_traj instead of finite-diff across cycle seam
    # --- BiomechTeacher v3 extensions (all default off for exact v2 backwards-compatibility) ---
    omni_yaw: bool = False        # stumble-gated SO(2) yaw frame: fast lock during stumble, gentle return to +X
    yaw_fast_slew: float = 0.09   # rad/tick fast yaw lock rate during active stumble
    yaw_ret_slew: float = 0.016   # rad/tick gentle return rate to +X once stabilized
    k_rate: float = 0.0           # cadence multiplier slope per (m/s) excess stumble speed
    db_rate_fwd: float = 0.35     # m/s forward excess speed deadband before cadence speeds up
    db_rate_lat: float = 0.35     # m/s lateral excess speed deadband before cadence speeds up
    max_rate: float = 1.85        # cap on sprint cadence multiplier
    rev_gain: float = 0.0         # backward-stepping reference rate gain when efwd < -db_rev
    db_rev: float = 0.70          # m/s deadband for backward-shove reversal (protects wind)
    k_hip_add: float = 0.0        # rad per (m/s) direct swing-leg hip adduction/abduction modulation
    k_hip_flex: float = 0.0       # rad per (m/s) direct swing-leg hip flexion/extension modulation
    db_pose_lat: float = 0.20     # m/s lateral deadband before direct swing-hip abduction engages
    db_pose_fwd: float = 0.25     # m/s forward/backward deadband before direct swing-hip flexion engages


class BiomechTeacherWorld(ResyncTeacherWorld):
    cfg: BiomechConfig = BiomechConfig()
    _kin = None
    _ref_kin = None
    _calcn_ids = None
    _theta_virt: float = 0.0
    _prev_rate: float = 1.0

    def reset(self, *args, **kwargs):
        self._theta_virt = 0.0
        self._prev_rate = 1.0
        return super().reset(*args, **kwargs)

    def centroidal_world(self):
        """World-frame whole-body COM velocity, COM angular momentum, pelvis height."""
        import mujoco
        m = self.model
        if self._kin is None:
            self._kin = mujoco.MjData(m)
        d = self._kin
        d.qpos[:], d.qvel[:] = self.data.qpos, self.data.qvel
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        mujoco.mj_subtreeVel(m, d)
        root = self.pelvis_id
        mass = float(m.body_subtreemass[root])
        floor_z = float(d.geom_xpos[m.geom('floor').id, 2])
        height = max(0.4, float(d.subtree_com[root, 2] - floor_z))
        return d.subtree_linvel[root].copy(), d.subtree_angmom[root].copy(), mass, height

    def ref_chart_vel(self, phase: float) -> np.ndarray:
        """Periodic seam-free reference velocity in chart axes (0 lateral, 2 forward)."""
        traj = self.base.trajectory.trajectories[self.trajectory]
        if self.cfg.smooth_vref and 'qvel_traj' in traj:
            qvel_t = traj['qvel_traj']
            fps = float(traj['framerate'])
            n = len(qvel_t)
            u = (phase % float(traj['terminate_time'])) * fps
            i0 = int(math.floor(u)) % n
            i1 = (i0 + 1) % n
            frac = u - math.floor(u)
            v02 = (1.0 - frac) * qvel_t[i0, [0, 2]] + frac * qvel_t[i1, [0, 2]]
            return v02.astype(np.float64)
        virtual = self.estimator.period + phase
        here0, _, _ = self.base.trajectory.query_batch(np.array([virtual, virtual + self.base.dt]), self.trajectory)
        return ((here0[1, [0, 2]] - here0[0, [0, 2]]) / self.base.dt).astype(np.float64)

    def teacher_action(self):
        c = self.cfg
        base = self.base
        pivot = self.adapter.initial_position
        rot = Rotation.from_quat(self.data.qpos[[4, 5, 6, 3]]).as_matrix()
        psi = pelvis_world_yaw(rot, self.adapter.initial_rotation)

        # Compute world COM / pelvis velocity to gauge stumble severity before yaw steering.
        v_com_w, angmom_w, mass, height = self.centroidal_world()
        v_pelvis_w = self.data.qvel[:3].copy()
        v_use_w = v_com_w if c.vel_source == 'com' else v_pelvis_w

        # Stumble speed error in current pelvis-facing XY frame so steady walking at yaw psi
        # is recognized as balanced (allowing brisk yaw return back to +X once stabilized).
        v_facing = rot_z(-psi) @ v_use_w
        prelim_err = math.hypot(float(v_facing[0] - 1.0), float(v_facing[1]))
        if c.omni_yaw:
            w_stumble = float(np.clip((prelim_err - 0.35) / 0.35, 0.0, 1.0))
            max_steer = 0.24 * (1.0 - 0.85 * w_stumble)
            desired = w_stumble * psi
            slew = c.yaw_fast_slew if w_stumble > 0.25 else c.yaw_ret_slew
            delta = wrap_angle(desired - self._theta_virt)
            cand = wrap_angle(self._theta_virt + float(np.clip(delta, -slew, slew)))
            steer_err = wrap_angle(psi - cand)
            if abs(steer_err) > max_steer:
                cand = wrap_angle(psi - math.copysign(max_steer, steer_err))
            self._theta_virt = cand
            theta_virt = self._theta_virt
        elif c.yaw_deadband > 0.0:
            target_theta = 0.0 if abs(psi) <= c.yaw_deadband else (psi - math.copysign(c.yaw_deadband, psi))
            if c.yaw_slew > 0.0:
                delta = wrap_angle(target_theta - self._theta_virt)
                self._theta_virt = wrap_angle(self._theta_virt + float(np.clip(delta, -c.yaw_slew, c.yaw_slew)))
            else:
                self._theta_virt = target_theta
            theta_virt = self._theta_virt
        elif c.yaw_max > 0.0:
            prio_scale = 1.0 / (1.0 + c.yaw_prio * max(0.0, prelim_err - 0.40))
            eff_yaw_max = max(0.04, c.yaw_max * prio_scale)
            psi_steer = eff_yaw_max * math.tanh(psi / eff_yaw_max)
            theta_virt = psi - psi_steer
        else:
            theta_virt = 0.0

        # Rotate current state and pre-step measurement into the virtual heading frame (-theta_virt).
        q_virt, v_virt = rotate_state_z(self.data.qpos, self.data.qvel, -theta_virt, pivot)
        meas_virt = rotate_measurement_z(self.measurement, -theta_virt, pivot)
        rz_inv = rot_z(-theta_virt)
        v_com_virt = rz_inv @ v_com_w
        angmom_virt = rz_inv @ angmom_w

        # Dynamic phase-estimator window so fast recovery steps can re-lock phase immediately.
        self.adapter.coordinates(q_virt, v_virt, self.adapter.current)
        old_win, old_dt = self.estimator.window, self.estimator.dt
        self.estimator.window = float(np.clip(c.window_base + c.window_vel * prelim_err, c.window_base, 0.45))
        if c.k_rate > 0.0 or c.rev_gain > 0.0:
            self.estimator.dt = base.dt * float(np.clip(self._prev_rate, -0.5, c.max_rate))
        try:
            phase, cost = self.estimator.update(self.adapter.current.qpos.copy(), self.adapter.current.qvel.copy())
        finally:
            self.estimator.window = old_win
            self.estimator.dt = old_dt

        # Chart axes: 0 = lateral (Right = -Y_virt), 2 = forward (+X_virt).
        v_ref = self.ref_chart_vel(phase)
        v_pel_lat = float(self.adapter.current.qvel[0])
        v_pel_fwd = float(self.adapter.current.qvel[2])
        v_com_lat = -float(v_com_virt[1])
        v_com_fwd = float(v_com_virt[0])

        vs_lat = c.vel_source
        vs_fwd = c.vel_source if c.vel_source_fwd is None else c.vel_source_fwd
        v_lat_val = v_com_lat if vs_lat == 'com' else v_pel_lat
        v_fwd_val = v_com_fwd if vs_fwd == 'com' else v_pel_fwd
        v_body = np.array([v_lat_val, v_fwd_val], dtype=np.float64)

        ka_lat = c.k_angmom
        ka_fwd = c.k_angmom if c.k_angmom_fwd is None else c.k_angmom_fwd
        if ka_lat != 0.0 or ka_fwd != 0.0:
            # Rightward roll -> +L'_x (matches axis 0 = Right); Forward pitch -> +L'_y (matches axis 2 = Forward).
            v_body[0] += ka_lat * float(angmom_virt[0]) / (mass * height)
            v_body[1] += ka_fwd * float(angmom_virt[1]) / (mass * height)

        if c.sprint_blend:
            # Smoothly transition from full centroidal (efwd_pel <= 0.30: calm/wind/lateral)
            # to pelvis-velocity tracking (efwd_pel >= 0.60: strong forward sprint / back shove).
            efwd_pel = v_pel_fwd - float(v_ref[1])
            w_sp = float(np.clip((efwd_pel - 0.30) / 0.30, 0.0, 1.0))
            if w_sp > 0.0:
                v_body[0] = (1.0 - w_sp) * v_body[0] + w_sp * v_pel_lat
                v_body[1] = (1.0 - w_sp) * v_body[1] + w_sp * v_pel_fwd

        elat = float(v_body[0] - v_ref[0])
        efwd = float(v_body[1] - v_ref[1])

        # Deadbanded bidirectional swing-quickening: zero on calm/wind, fast foot-down on shoves.
        if c.allow_neg_lead:
            lead = float(np.clip(c.k_tf * efwd, -c.max_lead, c.max_lead))
        else:
            lead = float(np.clip(
                c.k_tf * max(0.0, efwd - c.db_fwd)
                + c.k_tl * max(0.0, abs(elat) - c.db_lat)
                + c.k_tb * max(0.0, -efwd - c.db_back),
                0.0,
                c.max_lead,
            ))

        rate = 1.0
        if c.k_rate > 0.0:
            ex = max(0.0, efwd - c.db_rate_fwd) + 0.7 * max(0.0, abs(elat) - c.db_rate_lat)
            rate = float(np.clip(1.0 + c.k_rate * ex, 1.0, c.max_rate))
        if c.rev_gain > 0.0 and efwd < -c.db_rev:
            rate = float(np.clip(1.0 - c.rev_gain * (-efwd - c.db_rev), -1.25, 1.0))
        self._prev_rate = rate

        base_cyc = 2 if c.rev_gain > 0.0 else 1
        virtual = base_cyc * self.estimator.period + phase + lead

        times = virtual + rate * base.dt * np.arange(1, 7)
        poses, positions, _ = base.trajectory.query_batch(times, self.trajectory)
        relative = positions[0, self.key_ids] - positions[0, base.pelvis_id]

        here, _, _ = base.trajectory.query_batch(np.array([virtual]), self.trajectory)
        # Recompute v_ref at shifted virtual phase for consistent position offset (matches balance_teacher_sweep).
        if lead != 0.0:
            if c.smooth_vref:
                v_ref_virt = self.ref_chart_vel(virtual - base_cyc * self.estimator.period)
            else:
                v_ref_virt = ((poses[0, [0, 2]] - here[0, [0, 2]]) / base.dt).astype(np.float64)
            elat = float(v_body[0] - v_ref_virt[0])
            efwd = float(v_body[1] - v_ref_virt[1])

        if c.k_hip_add > 0.0 or c.k_hip_flex > 0.0:
            import mujoco
            bm = base.model
            if self._ref_kin is None:
                self._ref_kin = mujoco.MjData(bm)
                self._calcn_ids = (bm.body('calcn_r').id, bm.body('calcn_l').id)
            elat_pose = 0.0 if abs(elat) <= c.db_pose_lat else (elat - math.copysign(c.db_pose_lat, elat))
            efwd_pose = 0.0 if abs(efwd) <= c.db_pose_fwd else (efwd - math.copysign(c.db_pose_fwd, efwd))
            if elat_pose != 0.0 or efwd_pose != 0.0:
                cr, cl = self._calcn_ids
                poses = poses.copy()
                for j in range(len(poses)):
                    zr = float(positions[j, cr, 2])
                    zl = float(positions[j, cl, 2])
                    wr = float(np.clip((zr - zl - 0.008) / 0.035, 0.0, 1.0))
                    wl = float(np.clip((zl - zr - 0.008) / 0.035, 0.0, 1.0))
                    if c.k_hip_add > 0.0 and elat_pose != 0.0:
                        da_r = float(np.clip(-c.k_hip_add * elat_pose, -0.42, 0.20))
                        da_l = float(np.clip(c.k_hip_add * elat_pose, -0.42, 0.20))
                        poses[j, 7] = float(np.clip(poses[j, 7] + wr * da_r, -0.85, 0.50))
                        poses[j, 22] = float(np.clip(poses[j, 22] + wl * da_l, -0.85, 0.50))
                    if c.k_hip_flex > 0.0 and efwd_pose != 0.0:
                        df = float(np.clip(c.k_hip_flex * efwd_pose, -0.35, 0.45))
                        poses[j, 6] = float(np.clip(poses[j, 6] + wr * df, -0.52, 2.0))
                        poses[j, 21] = float(np.clip(poses[j, 21] + wl * df, -0.52, 2.0))
                self._ref_kin.qpos[:] = poses[0]
                mujoco.mj_kinematics(bm, self._ref_kin)
                relative = self._ref_kin.xpos[self.key_ids] - self._ref_kin.xpos[base.pelvis_id]

        # Build teacher observation using a lightweight proxy with rotated qpos/qvel.
        proxy = type('RotatedData', (), {'qpos': q_virt, 'qvel': v_virt, 'act': self.data.act})()
        raw = self.adapter.observe(proxy, meas_virt, poses[0], poses[1:], relative)

        kf = c.k_fwd if efwd >= 0.0 else c.k_fwd_back
        off_fwd = soft_cap(kf * efwd, c.cap_fwd)
        off_lat = soft_cap(c.k_lat * elat, c.cap_lat)

        s = self.frame.slices['qpos']
        raw[s.start + 0] = here[0, 0] + off_lat
        raw[s.start + 2] = here[0, 2] + off_fwd

        framed, _, _ = self.frame.transform(raw, base, reference_time=float(times[0]))
        with torch.inference_mode():
            action, _ = self.teacher.predict(self.normalization.normalize_obs(framed), deterministic=True)
        self.teacher_calls += 1
        self.phase_log.append((float(self.data.time - self.rollout_start), phase, cost))
        return action
