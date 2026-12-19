"""Exact left-right sagittal mirror symmetry operators for MS-Human-700 `axis_loco_v1`."""
from __future__ import annotations

import mujoco
import numpy as np
import torch

# Slave knee DOF polynomials that preserve the same geometric displacement under sagittal L/R reflection
# despite opposite local axis orientations on L vs R in the OpenSim/MuJoCo model.
_NEG_MIRROR_SLAVE_JOINTS = frozenset((
    'knee_angle_r_translation2',
    'knee_angle_l_translation2',
    'knee_angle_r_translation3',
    'knee_angle_l_translation3',
    'knee_angle_r_rotation3',
    'knee_angle_l_rotation3',
))


def swap_rl_name(name: str) -> str | None:
    """Swap exact left/right token in an OpenSim/MuJoCo joint, actuator, or body name."""
    if name.endswith('_r'):
        return name[:-2] + '_l'
    if name.endswith('_l'):
        return name[:-2] + '_r'
    if name.endswith('_R'):
        return name[:-2] + '_L'
    if name.endswith('_L'):
        return name[:-2] + '_R'
    if '_r_' in name:
        return name.replace('_r_', '_l_', 1)
    if '_l_' in name:
        return name.replace('_l_', '_r_', 1)
    return None


def build_qpos_qvel_mirror_maps(model: mujoco.MjModel) -> dict[str, np.ndarray]:
    """Build exact index permutations and sign flips for mirroring `(qpos, qvel)` across world X-Z."""
    qpos_perm = np.arange(model.nq, dtype=np.int64)
    qpos_sign = np.ones(model.nq, dtype=np.float32)
    qvel_perm = np.arange(model.nv, dtype=np.int64)
    qvel_sign = np.ones(model.nv, dtype=np.float32)
    qpos_sign[1] = -1.0  # world y -> -y

    jname_to_id = {model.joint(j).name: j for j in range(1, int(model.njnt))}
    for j in range(1, int(model.njnt)):
        nm = model.joint(j).name
        qa = int(model.jnt_qposadr[j])
        da = int(model.jnt_dofadr[j])
        partner = swap_rl_name(nm)
        if partner is not None and partner in jname_to_id:
            pj = jname_to_id[partner]
            qpos_perm[qa] = int(model.jnt_qposadr[pj])
            qvel_perm[da] = int(model.jnt_dofadr[pj])
            if nm in _NEG_MIRROR_SLAVE_JOINTS:
                qpos_sign[qa] = -1.0
                qvel_sign[da] = -1.0
        elif nm.endswith('_LB') or nm.endswith('_AR'):
            qpos_sign[qa] = -1.0
            qvel_sign[da] = -1.0

    return dict(
        qpos_perm=qpos_perm,
        qpos_sign=qpos_sign,
        qvel_perm=qvel_perm,
        qvel_sign=qvel_sign,
    )


def mirror_qpos_qvel(
    qpos: np.ndarray,
    qvel: np.ndarray,
    maps: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror single `(nq,)/(nv,)` or batched `(N, nq)/(N, nv)` MuJoCo state across the sagittal plane."""
    qp_in = np.asarray(qpos, dtype=np.float64)
    qv_in = np.asarray(qvel, dtype=np.float64)
    single = qp_in.ndim == 1
    if single:
        qp_b = qp_in[None, :]
        qv_b = qv_in[None, :]
    else:
        qp_b = qp_in
        qv_b = qv_in

    qm = qp_b[:, maps['qpos_perm']] * maps['qpos_sign']
    vm = qv_b[:, maps['qvel_perm']] * maps['qvel_sign']

    sw = np.diag([1.0, -1.0, 1.0])
    sb = np.diag([1.0, 1.0, -1.0])  # pelvis local Z points right (-Y world)
    rmat = np.empty(9, dtype=np.float64)
    q_out = np.empty(4, dtype=np.float64)
    for i in range(len(qp_b)):
        mujoco.mju_quat2Mat(rmat, qp_b[i, 3:7])
        r_m = sw @ rmat.reshape(3, 3) @ sb
        mujoco.mju_mat2Quat(q_out, r_m.reshape(-1))
        qm[i, 3:7] = q_out

    vm[:, 0] = qv_b[:, 0]
    vm[:, 1] = -qv_b[:, 1]
    vm[:, 2] = qv_b[:, 2]
    vm[:, 3] = -qv_b[:, 3]
    vm[:, 4] = -qv_b[:, 4]
    vm[:, 5] = qv_b[:, 5]

    if single:
        return qm[0].astype(qpos.dtype), vm[0].astype(qvel.dtype)
    return qm.astype(qpos.dtype), vm.astype(qvel.dtype)


def build_obs164_act37_mirror_maps(struct) -> dict[str, np.ndarray]:
    """Build exact involution maps `(perm, sign)` for 164-D `axis_loco` obs and 37-D actions."""
    n_indep = int(struct.n_indep)
    if n_indep != 37:
        raise ValueError(f'Expected 37 independent DOFs, got {n_indep}')
    name2i = {nm: i for i, nm in enumerate(struct.indep_names)}
    act_perm = np.arange(n_indep, dtype=np.int64)
    act_sign = np.ones(n_indep, dtype=np.float32)
    for i, nm in enumerate(struct.indep_names):
        partner = swap_rl_name(nm)
        if partner is not None and partner in name2i:
            act_perm[i] = name2i[partner]
        elif nm.endswith('_LB') or nm.endswith('_AR'):
            act_sign[i] = -1.0

    obs_perm = np.arange(164, dtype=np.int64)
    obs_sign = np.ones(164, dtype=np.float32)
    obs_sign[2] = -1.0   # orient c_r11
    obs_sign[6] = -1.0   # v_lat
    obs_sign[8] = -1.0   # w_roll
    obs_sign[10] = -1.0  # w_yaw

    obs_perm[11:48] = 11 + act_perm
    obs_sign[11:48] = act_sign
    obs_perm[48:85] = 48 + act_perm
    obs_sign[48:85] = act_sign

    # 6 key landmarks (sternum, head_neck, toes_r, toes_l, prox_r, prox_l)
    for bi, sbi in enumerate((0, 1, 3, 2, 5, 4)):
        obs_perm[85 + 3 * bi:85 + 3 * bi + 3] = [85 + 3 * sbi, 85 + 3 * sbi + 1, 85 + 3 * sbi + 2]
        obs_sign[85 + 3 * bi + 1] = -1.0

    # foot_6: (r_st, l_st, tr_z, cr_z, tl_z, cl_z)
    obs_perm[103:109] = [104, 103, 107, 108, 105, 106]
    obs_sign[110] = -1.0  # xcom_lat

    obs_perm[111:148] = 111 + act_perm
    obs_sign[111:148] = act_sign
    obs_sign[149] = -1.0  # v_lat_cmd
    obs_sign[150] = -1.0  # yaw_rate_cmd
    obs_sign[152] = -1.0  # yaw_cue s
    obs_sign[154] = -1.0  # f_body lat
    obs_sign[157] = -1.0  # i_body lat
    obs_perm[160], obs_perm[161] = 161, 160  # boh humerus_l <-> humerus_r

    return dict(
        obs_perm=obs_perm,
        obs_sign=obs_sign,
        act_perm=act_perm,
        act_sign=act_sign,
    )


@torch.no_grad()
def symmetrize_obs_norm_(obs_norm: torch.nn.Module, obs_perm: torch.Tensor, obs_sign: torch.Tensor) -> None:
    """In-place L/R mirror symmetrization of `RunningObsNorm` mean and variance."""
    m = obs_norm.mean.data
    v = obs_norm.var.data
    obs_norm.mean.data.copy_(0.5 * (m + m[obs_perm] * obs_sign))
    obs_norm.var.data.copy_(0.5 * (v + v[obs_perm]))


def summarize_bilateral_walk_metrics(
    com_lat_hist_l: list[torch.Tensor],
    rst_hist_l: list[torch.Tensor],
    lst_hist_l: list[torch.Tensor],
    pz_hist_l: list[torch.Tensor],
    surv_m: torch.Tensor,
    dt: float = 0.02,
) -> dict[str, float]:
    """Summarize bilateral COM lateral balance, single-support, half-stride timing, and pelvis bob."""
    if not com_lat_hist_l or not rst_hist_l or not lst_hist_l or not pz_hist_l or not bool(surv_m.any()):
        return dict(
            det_walk_r_ss=0.0,
            det_walk_l_ss=0.0,
            det_walk_ss_asym=0.0,
            det_walk_com_frac_l=0.5,
            det_walk_com_lat_mean=0.0,
            det_walk_step_dt_asym=0.0,
            det_walk_pz_lr_diff=0.0,
        )
    com_t = torch.stack(com_lat_hist_l, dim=0)[:, surv_m].float()
    rst_t = torch.stack(rst_hist_l, dim=0)[:, surv_m].bool()
    lst_t = torch.stack(lst_hist_l, dim=0)[:, surv_m].bool()
    pz_t = torch.stack(pz_hist_l, dim=0)[:, surv_m].float()

    r_only = rst_t & (~lst_t)
    l_only = lst_t & (~rst_t)
    r_ss = round(float(r_only.float().mean().item()), 3)
    l_ss = round(float(l_only.float().mean().item()), 3)
    ss_asym = round(abs(r_ss - l_ss), 3)
    com_frac_l = round(float((com_t > 0.0).float().mean().item()), 3)
    com_lat_mean = round(float(com_t.mean().item()), 4)
    if bool(r_only.any()) and bool(l_only.any()):
        pz_lr_diff = round(abs(float(pz_t[r_only].mean().item()) - float(pz_t[l_only].mean().item())), 4)
    else:
        pz_lr_diff = 0.0

    r_np = rst_t.cpu().numpy()
    l_np = lst_t.cpu().numpy()
    step_dt_diffs = []
    for w in range(r_np.shape[1]):
        rw, lw = r_np[:, w], l_np[:, w]
        r_tds = np.where((~rw[:-1]) & rw[1:])[0] + 1
        l_tds = np.where((~lw[:-1]) & lw[1:])[0] + 1
        events = sorted([(int(t), 'R') for t in r_tds] + [(int(t), 'L') for t in l_tds])
        dt_rl = [(t2 - t1) * dt for (t1, s1), (t2, s2) in zip(events, events[1:]) if s1 == 'R' and s2 == 'L']
        dt_lr = [(t2 - t1) * dt for (t1, s1), (t2, s2) in zip(events, events[1:]) if s1 == 'L' and s2 == 'R']
        if dt_rl and dt_lr:
            step_dt_diffs.append(abs(float(np.mean(dt_rl)) - float(np.mean(dt_lr))))
    step_dt_asym = round(float(np.mean(step_dt_diffs)), 4) if step_dt_diffs else 0.0

    return dict(
        det_walk_r_ss=r_ss,
        det_walk_l_ss=l_ss,
        det_walk_ss_asym=ss_asym,
        det_walk_com_frac_l=com_frac_l,
        det_walk_com_lat_mean=com_lat_mean,
        det_walk_step_dt_asym=step_dt_asym,
        det_walk_pz_lr_diff=pz_lr_diff,
    )
