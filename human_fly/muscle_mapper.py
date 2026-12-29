"""Morphology-aware GPU/CPU torque-to-muscle excitation mapper for MS-Human-700.

Converts high-level 37-DOF independent skeletal PD targets / generalized torques
into physical 700-muscle excitations c in [0, 1] using MuJoCo's exact constraint
Jacobian C(q), instantaneous sparse moment-arm matrix J_m(q), and exact Hill
active/passive force curves (matching mujoco_warp / mju_muscleGain & mju_muscleBias).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import mujoco
import numpy as np
import torch
from torch import nn

_MJ_MINVAL = 1e-15
C_MIN = 1.0 / (1.0 + math.exp(7.5))
C_MAX = 1.0 / (1.0 + math.exp(-2.5))

_DISTAL_LOW_INERTIA = frozenset((
    'mtp_angle_r', 'mtp_angle_l',
    'subtalar_angle_r', 'subtalar_angle_l',
    'pro_sup_r', 'pro_sup_l',
    'deviation_r', 'deviation_l',
    'flexion_r', 'flexion_l',
))
_ARM_DOFS = frozenset((
    'elv_angle_r', 'shoulder_elv_r', 'shoulder_rot_r', 'elbow_flexion_r',
    'elv_angle_l', 'shoulder_elv_l', 'shoulder_rot_l', 'elbow_flexion_l',
))


@dataclass
class SkeletonStructure:
    """Topological joint equality constraints and 37-DOF independent parameterization."""

    nq: int
    nv: int
    nu: int
    n_nonroot: int
    n_indep: int
    indep_jnt_ids: tuple[int, ...]
    indep_names: tuple[str, ...]
    indep_qpos_idx: np.ndarray     # (37,)
    indep_dof_idx: np.ndarray      # (37,) full nv index
    indep_nonroot_idx: np.ndarray  # (37,) index inside 0..78
    jnt_lo: np.ndarray             # (37,)
    jnt_hi: np.ndarray             # (37,)
    qpos0: np.ndarray              # (nq,)
    constraints: tuple[tuple[int, int, int, float, np.ndarray], ...]
    gainprm: np.ndarray            # (nu, 10)
    biasprm: np.ndarray            # (nu, 10)
    lengthrange: np.ndarray        # (nu, 2)
    acc0: np.ndarray               # (nu,)
    tau_scale: np.ndarray          # (37,)
    kp_default: np.ndarray         # (37,)
    kd_default: np.ndarray         # (37,)


def extract_skeleton_structure(model: mujoco.MjModel) -> SkeletonStructure:
    """Extract independent DOFs, ordered joint constraints, muscle params, and PD gains."""
    nq, nv, nu = min(int(model.nq), 86), min(int(model.nv), 85), int(model.nu)
    n_nonroot = nv - 6

    raw_eq = []
    for e in range(int(model.neq)):
        if model.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT or not model.eq_active0[e]:
            continue
        o1, o2 = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
        s_dof = int(model.jnt_dofadr[o1]) - 6
        if o2 >= 0:
            m_dof = int(model.jnt_dofadr[o2]) - 6
            m_qadr = int(model.jnt_qposadr[o2])
            m_q0 = float(model.qpos0[m_qadr])
        else:
            m_dof = -1
            m_qadr = -1
            m_q0 = 0.0
        raw_eq.append((s_dof, m_dof, m_qadr, m_q0, model.eq_data[e, :5].copy().astype(np.float64)))

    slaves = {c[0] for c in raw_eq}
    indep_jnt_ids, indep_names, indep_qpos, indep_dofs, indep_nr = [], [], [], [], []
    jnt_lo, jnt_hi = [], []
    for j in range(1, int(model.njnt)):
        dof = int(model.jnt_dofadr[j])
        if dof >= nv or model.joint(j).name.startswith('arena_'):
            continue
        nr = dof - 6
        if nr in slaves:
            continue
        indep_jnt_ids.append(j)
        indep_names.append(model.joint(j).name)
        indep_qpos.append(int(model.jnt_qposadr[j]))
        indep_dofs.append(dof)
        indep_nr.append(nr)
        if model.jnt_limited[j]:
            lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
        else:
            lo, hi = -math.pi, math.pi
        jnt_lo.append(lo)
        jnt_hi.append(hi)

    known = set(indep_nr)
    ordered_eq = []
    remaining = list(raw_eq)
    while remaining:
        progressed = False
        for item in list(remaining):
            s_dof, m_dof, _, _, _ = item
            if m_dof >= 0 and m_dof not in known:
                continue
            ordered_eq.append(item)
            known.add(s_dof)
            remaining.remove(item)
            progressed = True
        if not progressed:
            raise ValueError('Cyclic or unresolved mjEQ_JOINT dependency')

    # Measure neutral-pose torque capacities for natural per-DOF scaling and PD gains.
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.act[:] = 0.0
    mujoco.mj_forward(model, data)
    f0 = data.actuator_force.copy()
    data.act[:] = 1.0
    mujoco.mj_forward(model, data)
    f_act = data.actuator_force.copy() - f0
    mom = np.zeros((nu, int(model.nv)), dtype=np.float64)
    mujoco.mju_sparse2dense(mom, data.actuator_moment, data.moment_rownnz, data.moment_rowadr, data.moment_colind)
    mom = mom[:, :nv]

    # Include constraint Jacobian C at neutral qpos0 so slave contributions count in torque scale.
    c_mat = np.zeros((n_nonroot, len(indep_nr)), dtype=np.float64)
    for col, nr in enumerate(indep_nr):
        c_mat[nr, col] = 1.0
    for s_dof, m_dof, m_qadr, m_q0, coef in ordered_eq:
        if m_dof < 0:
            continue
        x = float(model.qpos0[m_qadr]) - m_q0
        deriv = float(coef[1] + 2.0 * coef[2] * x + 3.0 * coef[3] * x * x + 4.0 * coef[4] * x * x * x)
        c_mat[s_dof] = deriv * c_mat[m_dof]
    mom_indep = mom[:, 6:] @ c_mat
    pos_cap = np.maximum(mom_indep * f_act[:, None], 0.0).sum(axis=0)
    neg_cap = np.maximum(-mom_indep * f_act[:, None], 0.0).sum(axis=0)
    mean_cap = 0.5 * (pos_cap + neg_cap)
    tau_scale = np.maximum(mean_cap, 12.0).astype(np.float32)

    kp = np.empty(len(indep_names), dtype=np.float32)
    kd = np.empty(len(indep_names), dtype=np.float32)
    for k, nm in enumerate(indep_names):
        ts = float(tau_scale[k])
        if nm in _DISTAL_LOW_INERTIA:
            kp[k] = 0.22 * ts
            kd[k] = 0.012 * ts
        elif nm in _ARM_DOFS:
            kp[k] = 1.25 * ts
            kd[k] = 0.030 * ts
        elif 'head_neck' in nm:
            kp[k] = 0.55 * ts
            kd[k] = 0.025 * ts
        elif 'ankle' in nm:
            kp[k] = 0.85 * ts
            kd[k] = 0.040 * ts
        elif 'knee' in nm:
            kp[k] = 0.90 * ts
            kd[k] = 0.055 * ts
        elif 'hip' in nm:
            kp[k] = 0.85 * ts
            kd[k] = 0.080 * ts
        else:
            kp[k] = 0.85 * ts
            kd[k] = 0.070 * ts

    return SkeletonStructure(
        nq=nq,
        nv=nv,
        nu=nu,
        n_nonroot=n_nonroot,
        n_indep=len(indep_nr),
        indep_jnt_ids=tuple(indep_jnt_ids),
        indep_names=tuple(indep_names),
        indep_qpos_idx=np.asarray(indep_qpos, dtype=np.int64),
        indep_dof_idx=np.asarray(indep_dofs, dtype=np.int64),
        indep_nonroot_idx=np.asarray(indep_nr, dtype=np.int64),
        jnt_lo=np.asarray(jnt_lo, dtype=np.float32),
        jnt_hi=np.asarray(jnt_hi, dtype=np.float32),
        qpos0=model.qpos0.copy().astype(np.float64),
        constraints=tuple(ordered_eq),
        gainprm=model.actuator_gainprm.copy().astype(np.float32),
        biasprm=model.actuator_biasprm.copy().astype(np.float32),
        lengthrange=model.actuator_lengthrange.copy().astype(np.float32),
        acc0=model.actuator_acc0.copy().astype(np.float32),
        tau_scale=tau_scale,
        kp_default=kp,
        kd_default=kd,
    )


def arm_muscle_indices(struct: SkeletonStructure, model: mujoco.MjModel) -> np.ndarray:
    """Return sorted actuator indices `[0..nu-1]` with nonzero moment arm on `_ARM_DOFS`."""
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    mom = np.zeros((model.nu, model.nv), dtype=np.float64)
    mujoco.mju_sparse2dense(mom, data.actuator_moment, data.moment_rownnz, data.moment_rowadr, data.moment_colind)
    arm_dofs = [int(struct.indep_dof_idx[i]) for i, nm in enumerate(struct.indep_names) if nm in _ARM_DOFS]
    if not arm_dofs:
        return np.zeros((0,), dtype=np.int64)
    arm_sum = np.abs(mom[:, arm_dofs]).sum(axis=1)
    return np.nonzero(arm_sum > 1e-4)[0].astype(np.int64)


def extract_cpu_moment(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Return dense `(nu, nv - 6)` non-root moment-arm matrix for human DOFs from MuJoCo `MjData`."""
    mom = np.zeros((model.nu, model.nv), dtype=np.float64)
    mujoco.mju_sparse2dense(mom, data.actuator_moment, data.moment_rownnz, data.moment_rowadr, data.moment_colind)
    return mom[:, 6:min(int(model.nv), 85)].astype(np.float32)


def extract_warp_moment(wd, wp, *, nu: int = 700, nv: int = 85) -> torch.Tensor:
    """Extract `(nworld, nu, nv - 6)` dense moment-arm tensor on GPU without Python loops."""
    act_mom = wp.to_torch(wd.actuator_moment)
    colind = wp.to_torch(wd.moment_colind)
    rownnz = wp.to_torch(wd.moment_rownnz)
    nworld, njmom = act_mom.shape
    dev = act_mom.device
    j_out = torch.zeros((nworld, nu, nv - 6), device=dev, dtype=torch.float32)

    rowadr = wp.to_torch(wd.moment_rowadr).long()
    max_nnz = int(rownnz.max().item())
    if max_nnz == 0:
        return j_out
    offs = torch.arange(max_nnz, device=dev, dtype=torch.long)
    idx = (rowadr.unsqueeze(-1) + offs).clamp(0, njmom - 1)
    mask = offs < rownnz.long().unsqueeze(-1)
    cols = torch.gather(colind.long(), 1, idx.reshape(nworld, -1)).reshape(nworld, nu, max_nnz) - 6
    vals = torch.gather(act_mom.float(), 1, idx.reshape(nworld, -1)).reshape(nworld, nu, max_nnz)
    valid = mask & (cols >= 0) & (cols < (nv - 6))
    j_out.scatter_add_(2, cols.clamp(0, nv - 7), torch.where(valid, vals, torch.zeros_like(vals)))
    return j_out


def excitations_to_actions(controls: torch.Tensor) -> torch.Tensor:
    """Convert target excitations `c in [0, 1]` to simulator `[-1, 1]` actions."""
    c = controls.clamp(C_MIN, C_MAX)
    return (0.5 + 0.2 * torch.logit(c)).clamp(-1.0, 1.0)


def _muscle_gain_length_torch(length: torch.Tensor, lmin: torch.Tensor, lmax: torch.Tensor) -> torch.Tensor:
    a = 0.5 * (lmin + 1.0)
    b = 0.5 * (1.0 + lmax)
    r1 = 0.5 * ((length - lmin) / (a - lmin).clamp_min(_MJ_MINVAL)).square()
    r2 = 1.0 - 0.5 * ((1.0 - length) / (1.0 - a).clamp_min(_MJ_MINVAL)).square()
    r3 = 1.0 - 0.5 * ((length - 1.0) / (b - 1.0).clamp_min(_MJ_MINVAL)).square()
    r4 = 0.5 * ((lmax - length) / (lmax - b).clamp_min(_MJ_MINVAL)).square()
    in_bounds = (length >= lmin) & (length <= lmax)
    val = torch.where(
        length <= a, r1,
        torch.where(length <= 1.0, r2, torch.where(length <= b, r3, r4)),
    )
    return torch.where(in_bounds, val, torch.zeros_like(val))


class MuscleMapper(nn.Module):
    """Differentiable / batched FISTA morphology-aware torque-to-muscle excitation solver."""

    def __init__(
        self,
        struct: SkeletonStructure,
        *,
        reg: float = 1e-3,
        n_iters: int = 15,
        compensate_passive: bool = True,
        arm_kp_scale: float = 1.0,
        arm_kd_scale: float = 1.0,
        elv_kp_scale: float = 1.0,
    ):
        super().__init__()
        self.struct = struct
        self.reg = float(reg)
        self.n_iters = int(n_iters)
        self.compensate_passive = bool(compensate_passive)
        self.arm_kp_scale = float(arm_kp_scale)
        self.arm_kd_scale = float(arm_kd_scale)
        self.elv_kp_scale = float(elv_kp_scale)

        kp_arr = struct.kp_default.copy()
        kd_arr = struct.kd_default.copy()
        if self.arm_kp_scale != 1.0 or self.arm_kd_scale != 1.0:
            for k, nm in enumerate(struct.indep_names):
                if nm in _ARM_DOFS:
                    kp_arr[k] *= self.arm_kp_scale
                    kd_arr[k] *= self.arm_kd_scale
        if self.elv_kp_scale != 1.0:
            for k, nm in enumerate(struct.indep_names):
                if nm in ('elv_angle_r', 'elv_angle_l'):
                    kp_arr[k] *= self.elv_kp_scale
                    kd_arr[k] *= self.elv_kp_scale

        self.register_buffer('indep_qpos_idx', torch.from_numpy(struct.indep_qpos_idx))
        self.register_buffer('indep_dof_idx', torch.from_numpy(struct.indep_dof_idx))
        self.register_buffer('indep_nonroot_idx', torch.from_numpy(struct.indep_nonroot_idx))
        self.register_buffer('jnt_lo', torch.from_numpy(struct.jnt_lo))
        self.register_buffer('jnt_hi', torch.from_numpy(struct.jnt_hi))
        self.register_buffer('tau_scale', torch.from_numpy(struct.tau_scale))
        self.register_buffer('kp_default', torch.from_numpy(kp_arr))
        self.register_buffer('kd_default', torch.from_numpy(kd_arr))

        # Muscle Hill parameters
        g = torch.from_numpy(struct.gainprm)
        b = torch.from_numpy(struct.biasprm)
        lr = torch.from_numpy(struct.lengthrange)
        acc0 = torch.from_numpy(struct.acc0)

        range_lo, range_hi = g[:, 0], g[:, 1]
        force = g[:, 2]
        scale = g[:, 3]
        f0 = torch.where(force < 0.0, scale / acc0.clamp_min(_MJ_MINVAL), force)
        l0 = (lr[:, 1] - lr[:, 0]) / (range_hi - range_lo).clamp_min(_MJ_MINVAL)

        self.register_buffer('f0', f0)
        self.register_buffer('l0', l0)
        self.register_buffer('lr_lo', lr[:, 0])
        self.register_buffer('range_lo', range_lo)
        self.register_buffer('lmin', g[:, 4])
        self.register_buffer('lmax', g[:, 5])
        self.register_buffer('vmax', g[:, 6])
        self.register_buffer('fpmax', b[:, 7])
        self.register_buffer('fvmax', g[:, 8])

        # Base identity columns of C(q)
        c_eye = torch.zeros((struct.n_nonroot, struct.n_indep), dtype=torch.float32)
        for col, nr in enumerate(struct.indep_nonroot_idx.tolist()):
            c_eye[nr, col] = 1.0
        self.register_buffer('c_eye', c_eye)

    def compute_constraint_jacobian(self, qpos: torch.Tensor) -> torch.Tensor:
        """Return batched `(B, nv - 6, 37)` Jacobian mapping independent DOFs -> full DOFs."""
        bsz = qpos.shape[0]
        c_mat = self.c_eye.unsqueeze(0).expand(bsz, -1, -1).clone()
        for s_dof, m_dof, m_qadr, m_q0, coef in self.struct.constraints:
            if m_dof < 0:
                continue
            x = qpos[:, m_qadr].float() - float(m_q0)
            deriv = (
                float(coef[1])
                + 2.0 * float(coef[2]) * x
                + 3.0 * float(coef[3]) * x.square()
                + 4.0 * float(coef[4]) * x.square() * x
            )
            c_mat[:, s_dof, :] = deriv.unsqueeze(-1) * c_mat[:, m_dof, :]
        return c_mat

    def muscle_active_force(self, act_len: torch.Tensor, act_vel: torch.Tensor) -> torch.Tensor:
        """Exact MuJoCo `mju_muscleGain` force per unit activation `(B, 700)` (<= 0)."""
        l_norm = self.range_lo + (act_len.float() - self.lr_lo) / self.l0.clamp_min(_MJ_MINVAL)
        v_norm = act_vel.float() / (self.l0 * self.vmax).clamp_min(_MJ_MINVAL)
        fl = _muscle_gain_length_torch(l_norm, self.lmin, self.lmax)
        y = self.fvmax - 1.0
        fv_pos = self.fvmax - ((y - v_norm).square() / y.clamp_min(_MJ_MINVAL))
        fv_neg = (v_norm + 1.0).clamp_min(0.0).square()
        fv = torch.where(v_norm <= 0.0, fv_neg, torch.where(v_norm <= y, fv_pos, self.fvmax))
        return -self.f0 * fl * fv

    def muscle_passive_force(self, act_len: torch.Tensor) -> torch.Tensor:
        """Exact MuJoCo `mju_muscleBias` passive muscle force `(B, 700)` (<= 0)."""
        l_norm = self.range_lo + (act_len.float() - self.lr_lo) / self.l0.clamp_min(_MJ_MINVAL)
        b = 0.5 * (1.0 + self.lmax)
        denom = (b - 1.0).clamp_min(_MJ_MINVAL)
        f_quad = -self.f0 * self.fpmax * 0.5 * ((l_norm - 1.0) / denom).square()
        f_lin = -self.f0 * self.fpmax * (0.5 + (l_norm - b) / denom)
        return torch.where(
            l_norm <= 1.0,
            torch.zeros_like(l_norm),
            torch.where(l_norm <= b, f_quad, f_lin),
        )

    def build_torque_matrix(
        self,
        qpos: torch.Tensor,
        act_len: torch.Tensor,
        act_vel: torch.Tensor,
        J_m: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build `(A (B, 37, 700), tau_passive (B, 37))` in independent generalized coords."""
        c_mat = self.compute_constraint_jacobian(qpos)
        jm_c = torch.bmm(J_m.float(), c_mat).transpose(1, 2)  # (B, 37, 700)
        f_act = self.muscle_active_force(act_len, act_vel)    # (B, 700)
        a_mat = jm_c * f_act.unsqueeze(1)
        f_pas = self.muscle_passive_force(act_len)            # (B, 700)
        tau_passive = torch.bmm(jm_c, f_pas.unsqueeze(-1)).squeeze(-1)
        return a_mat, tau_passive

    @torch.no_grad()
    def solve_excitations(
        self,
        a_mat: torch.Tensor,
        tau_active_des: torch.Tensor,
        *,
        n_iters: int | None = None,
        reg: float | None = None,
    ) -> torch.Tensor:
        """Solve `min_{c in [0, 1]^700} 0.5 ||W(A c - tau)||^2 + 0.5 reg ||c||^2` via preconditioned FISTA."""
        iters = self.n_iters if n_iters is None else int(n_iters)
        lam = self.reg if reg is None else float(reg)
        inv_w = 1.0 / self.tau_scale
        aw = a_mat * inv_w[None, :, None]
        tw = tau_active_des * inv_w[None, :]

        # Jacobi column preconditioning + exact 37x37 Gram Cholesky warm-start.
        col_d = (aw.square().sum(dim=1) + lam).clamp_min(1e-6)
        inv_sqrt_d = torch.rsqrt(col_d)
        sqrt_d = col_d.sqrt()
        aw_n = aw * inv_sqrt_d.unsqueeze(1)  # (B, 37, 700)
        gram = torch.bmm(aw_n, aw_n.transpose(1, 2))  # (B, 37, 37)
        eye = torch.eye(gram.shape[1], device=gram.device, dtype=gram.dtype).unsqueeze(0)
        l_chol = torch.linalg.cholesky(gram + 1e-2 * eye)
        z0 = torch.cholesky_solve(tw.unsqueeze(-1), l_chol)
        u_sol = torch.clamp(
            torch.bmm(aw_n.transpose(1, 2), z0).squeeze(-1),
            min=torch.zeros_like(sqrt_d),
            max=sqrt_d,
        )
        if iters <= 0:
            return u_sol * inv_sqrt_d

        # Exact spectral norm via 6 power iterations on tiny 37x37 Gram matrix.
        v = gram.abs().sum(dim=2) + 1e-4
        v = v / torch.linalg.vector_norm(v, dim=1, keepdim=True).clamp_min(1e-8)
        for _ in range(6):
            v = torch.bmm(gram, v.unsqueeze(-1)).squeeze(-1)
            v = v / torch.linalg.vector_norm(v, dim=1, keepdim=True).clamp_min(1e-8)
        gv = torch.bmm(gram, v.unsqueeze(-1)).squeeze(-1)
        lip = (v * gv).sum(dim=1) * 1.10 + (lam / col_d.min(dim=1).values) + 1e-6
        step = (1.0 / lip).unsqueeze(-1)

        y = u_sol
        t_k = torch.ones((aw.shape[0],), device=aw.device, dtype=aw.dtype)
        for _ in range(iters):
            res = torch.bmm(aw_n, y.unsqueeze(-1)).squeeze(-1) - tw
            grad = torch.bmm(aw_n.transpose(1, 2), res.unsqueeze(-1)).squeeze(-1) + lam * (y / col_d)
            u_next = torch.clamp(y - step * grad, min=torch.zeros_like(sqrt_d), max=sqrt_d)
            restart = ((y - u_next) * (u_next - u_sol)).sum(dim=1) > 0.0
            t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t_k * t_k))
            beta = ((t_k - 1.0) / t_next).unsqueeze(-1)
            y = torch.where(restart.unsqueeze(-1), u_next, u_next + beta * (u_next - u_sol))
            u_sol = u_next
            t_k = torch.where(restart, torch.ones_like(t_k), t_next)
        return u_sol * inv_sqrt_d

    def pd_targets_to_excitations(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        act_len: torch.Tensor,
        act_vel: torch.Tensor,
        J_m: torch.Tensor,
        q_des: torch.Tensor,
        qvel_des: torch.Tensor | None = None,
        *,
        kp: torch.Tensor | None = None,
        kd: torch.Tensor | None = None,
        n_iters: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `c in [0, 1]^700` and desired active torque for 37-DOF PD targets."""
        q_cur = qpos[:, self.indep_qpos_idx].float()
        qd_cur = qvel[:, self.indep_dof_idx].float()
        qd_targ = torch.zeros_like(qd_cur) if qvel_des is None else qvel_des.float()
        kp_use = self.kp_default if kp is None else kp
        kd_use = self.kd_default if kd is None else kd
        tau_pd = kp_use * (q_des.float() - q_cur) + kd_use * (qd_targ - qd_cur)
        a_mat, tau_pas = self.build_torque_matrix(qpos, act_len, act_vel, J_m)
        tau_act = (tau_pd - tau_pas.clamp(-400.0, 400.0)) if self.compensate_passive else tau_pd
        c = self.solve_excitations(a_mat, tau_act, n_iters=n_iters)
        return c, tau_act

    def pd_targets_to_actions(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        act_len: torch.Tensor,
        act_vel: torch.Tensor,
        J_m: torch.Tensor,
        q_des: torch.Tensor,
        qvel_des: torch.Tensor | None = None,
        *,
        kp: torch.Tensor | None = None,
        kd: torch.Tensor | None = None,
        n_iters: int | None = None,
    ) -> torch.Tensor:
        """Compute normalized simulator actions `[-1, 1]^{B x 700}` from 37-DOF PD targets."""
        c, _ = self.pd_targets_to_excitations(
            qpos, qvel, act_len, act_vel, J_m, q_des, qvel_des, kp=kp, kd=kd, n_iters=n_iters,
        )
        return excitations_to_actions(c)


def normalized_targets_to_qpos(
    u_indep: torch.Tensor,
    struct: SkeletonStructure,
    *,
    lo: torch.Tensor | None = None,
    hi: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map normalized `[-1, 1]` targets to anatomical joint limits `[lo, hi]`."""
    lo_t = torch.from_numpy(struct.jnt_lo).to(u_indep.device) if lo is None else lo
    hi_t = torch.from_numpy(struct.jnt_hi).to(u_indep.device) if hi is None else hi
    mid = 0.5 * (lo_t + hi_t)
    half = 0.5 * (hi_t - lo_t)
    return mid + half * u_indep.clamp(-1.0, 1.0)
