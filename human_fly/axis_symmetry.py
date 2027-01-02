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
    """Build exact index permutations and sign flips for mirroring human `(qpos, qvel)` across world X-Z."""
    human_nq = min(int(model.nq), 86)
    human_nv = min(int(model.nv), 85)
    qpos_perm = np.arange(human_nq, dtype=np.int64)
    qpos_sign = np.ones(human_nq, dtype=np.float32)
    qvel_perm = np.arange(human_nv, dtype=np.int64)
    qvel_sign = np.ones(human_nv, dtype=np.float32)
    qpos_sign[1] = -1.0  # world y -> -y

    jname_to_id = {
        model.joint(j).name: j
        for j in range(1, int(model.njnt))
        if int(model.jnt_qposadr[j]) < human_nq and int(model.jnt_dofadr[j]) < human_nv
    }
    for j in range(1, int(model.njnt)):
        nm = model.joint(j).name
        qa = int(model.jnt_qposadr[j])
        da = int(model.jnt_dofadr[j])
        if qa >= human_nq or da >= human_nv or nm.startswith('arena_'):
            continue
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


def build_obs164_act37_mirror_maps(struct, extra_obs_dim: int = 0) -> dict[str, np.ndarray]:
    """Build exact involution maps `(perm, sign)` for `164 + extra_obs_dim` `axis_loco` obs and 37-D actions."""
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

    obs_dim = 164 + int(extra_obs_dim)
    obs_perm = np.arange(obs_dim, dtype=np.int64)
    obs_sign = np.ones(obs_dim, dtype=np.float32)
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
    if int(extra_obs_dim) >= 24:
        # Mirror 6x4 terrain heightmap columns [0,1,2,3] -> [3,2,1,0] per longitudinal row
        for row in range(6):
            base = 164 + 4 * row
            obs_perm[base:base + 4] = [base + 3, base + 2, base + 1, base]
    if int(extra_obs_dim) >= 28:
        # gaze_cue = [gaze_pitch, gaze_yaw, hazard_alert, swatter_alert]: negate gaze_yaw
        obs_sign[164 + 25] = -1.0
    if int(extra_obs_dim) >= 40:
        # Stage 13 ego-frame foot tactile forces: [28:34] right (calcn_r fz,fx,fy, toes_r fz,fx,fy) <-> [34:40] left
        for k in range(6):
            obs_perm[164 + 28 + k] = 164 + 34 + k
            obs_perm[164 + 34 + k] = 164 + 28 + k
        for k_lat in (30, 33, 36, 39):
            obs_sign[164 + k_lat] = -1.0
    if int(extra_obs_dim) >= 44:
        # [40:44]: [hand_r_load, hand_l_load, leg_r_tension, leg_l_tension]
        obs_perm[164 + 40], obs_perm[164 + 41] = 164 + 41, 164 + 40
        obs_perm[164 + 42], obs_perm[164 + 43] = 164 + 43, 164 + 42
    if int(extra_obs_dim) >= 48:
        # [44:48]: Central-Complex short-term hazard memory [ahead, drop_pit, left_haz, right_haz]
        obs_perm[164 + 46], obs_perm[164 + 47] = 164 + 47, 164 + 46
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
            det_walk_st_asym_pw=0.0,
            det_walk_com_frac_l=0.5,
            det_walk_com_asym_pw=0.0,
            det_walk_com_lat_mean=0.0,
            det_walk_com_lat_abs_pw=0.0,
            det_walk_step_dt_asym=0.0,
            det_walk_pz_lr_diff=0.0,
        )
    com_t = torch.stack(com_lat_hist_l, dim=0)[:, surv_m].float()
    rst_t = torch.stack(rst_hist_l, dim=0)[:, surv_m].bool()
    lst_t = torch.stack(lst_hist_l, dim=0)[:, surv_m].bool()
    pz_t = torch.stack(pz_hist_l, dim=0)[:, surv_m].float()

    r_only = rst_t & (~lst_t)
    l_only = lst_t & (~rst_t)
    r_ss_pw = r_only.float().mean(dim=0)
    l_ss_pw = l_only.float().mean(dim=0)
    r_st_pw = rst_t.float().mean(dim=0)
    l_st_pw = lst_t.float().mean(dim=0)
    com_fl_pw = (com_t > 0.0).float().mean(dim=0)
    com_lat_pw = com_t.mean(dim=0)

    r_ss = round(float(r_ss_pw.mean().item()), 3)
    l_ss = round(float(l_ss_pw.mean().item()), 3)
    ss_asym = round(float((r_ss_pw - l_ss_pw).abs().mean().item()), 3)
    st_asym_pw = round(float((r_st_pw - l_st_pw).abs().mean().item()), 3)
    com_frac_l = round(float(com_fl_pw.mean().item()), 3)
    com_asym_pw = round(float((com_fl_pw - 0.5).abs().mean().item()), 3)
    com_lat_mean = round(float(com_lat_pw.mean().item()), 4)
    com_lat_abs_pw = round(float(com_lat_pw.abs().mean().item()), 4)

    pz_diffs = []
    for w in range(r_only.shape[1]):
        ro_w, lo_w = r_only[:, w], l_only[:, w]
        if bool(ro_w.any()) and bool(lo_w.any()):
            pz_diffs.append(abs(float(pz_t[ro_w, w].mean().item()) - float(pz_t[lo_w, w].mean().item())))
    pz_lr_diff = round(float(np.mean(pz_diffs)), 4) if pz_diffs else 0.0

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
        det_walk_st_asym_pw=st_asym_pw,
        det_walk_com_frac_l=com_frac_l,
        det_walk_com_asym_pw=com_asym_pw,
        det_walk_com_lat_mean=com_lat_mean,
        det_walk_com_lat_abs_pw=com_lat_abs_pw,
        det_walk_step_dt_asym=step_dt_asym,
        det_walk_pz_lr_diff=pz_lr_diff,
    )


def build_symmetric_stand_qpos(
    model: mujoco.MjModel,
    q_maps: dict[str, np.ndarray] | None = None,
    floor_z: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct an exact sagittal-symmetric level standing `(qpos, zeros_qvel)` on `floor_z`."""
    if q_maps is None:
        q_maps = build_qpos_qvel_mirror_maps(model)
    nq_h = len(q_maps['qpos_perm'])
    nv_h = len(q_maps['qvel_perm'])
    q = np.asarray(model.qpos0[:nq_h], dtype=np.float64).copy()
    q[0] = 0.0
    q[1] = 0.0
    # Level upright pelvis: col0=(1,0,0) fwd, col1=(0,0,1) up, col2=(0,-1,0) right
    r_level = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    q_quat = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q_quat, r_level.reshape(-1))
    q[3:7] = q_quat
    for nm in ('hip_adduction_r', 'hip_adduction_l'):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, nm)
        if jid >= 0 and int(model.jnt_qposadr[jid]) < nq_h:
            q[int(model.jnt_qposadr[jid])] = -0.04
    v0 = np.zeros(nv_h, dtype=np.float64)
    qm, _ = mirror_qpos_qvel(q, v0, q_maps)
    q[7:] = 0.5 * (q[7:] + qm[7:])
    d = mujoco.MjData(model)
    d.qpos[:nq_h] = q
    if model.nmocap > 0:
        d.mocap_pos[:, 2] = float(floor_z) - 5.0
    mujoco.mj_forward(model, d)
    foot_ids = [model.body(nm).id for nm in ('toes_r', 'calcn_r', 'toes_l', 'calcn_l')]
    min_foot_z = min(float(d.xpos[fid, 2]) for fid in foot_ids)
    q[2] += (float(floor_z) + 0.008) - min_foot_z
    d.qpos[:nq_h] = q
    if model.nmocap > 0:
        d.mocap_pos[:, 2] = float(floor_z) - 5.0
    mujoco.mj_forward(model, d)
    return q.astype(np.float64), v0


def build_raw2304_act700_mirror_maps(
    model: mujoco.MjModel,
    key_ids: list[int],
    q_maps: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Build exact sagittal-mirror involution maps for `raw_2304`, `d_feat_378`, and `act_700`."""
    if q_maps is None:
        q_maps = build_qpos_qvel_mirror_maps(model)
    nu = int(model.nu)
    if nu != 700:
        raise ValueError(f'Expected 700 muscle actuators, got {nu}')
    if len(key_ids) != 6:
        raise ValueError(f'Expected 6 landmark key_ids, got {len(key_ids)}')

    act_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(nu)]
    act_name2i = {nm: i for i, nm in enumerate(act_names)}
    act700_perm = np.arange(nu, dtype=np.int64)
    unmatched = []
    for i, nm in enumerate(act_names):
        partner = swap_rl_name(nm)
        if partner is not None and partner in act_name2i:
            act700_perm[i] = act_name2i[partner]
        elif (nm + '_L') in act_name2i:
            act700_perm[i] = act_name2i[nm + '_L']
        elif nm.endswith('_L') and nm[:-2] in act_name2i:
            act700_perm[i] = act_name2i[nm[:-2]]
        else:
            unmatched.append(nm)
    if unmatched:
        raise ValueError(f'Unmatched muscle actuators under mirror: {unmatched[:10]}')

    raw_perm = np.arange(2304, dtype=np.int64)
    raw_sign = np.ones(2304, dtype=np.float32)

    # [0]: pelvis_z (+1); [1:7]: pelvis rotation cols 0..1 -> y-row flips sign
    raw_sign[1:7] = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float32)

    # [7:86]: q[:, 7:86] (79 non-free human qpos)
    nq_rel = min(int(model.nq), 86) - 7
    if nq_rel != 79:
        raise ValueError(f'Expected 79 non-free qpos, got {nq_rel}')
    raw_perm[7:86] = 7 + (q_maps['qpos_perm'][7:86] - 7)
    raw_sign[7:86] = q_maps['qpos_sign'][7:86]

    # [86:92]: [vx, vy, vz, wx, wy, wz] in world frame
    raw_sign[86:92] = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float32)

    # [92:171]: v[:, 6:85] (79 non-free human qvel)
    nv_rel = min(int(model.nv), 85) - 6
    if nv_rel != 79:
        raise ValueError(f'Expected 79 non-free qvel, got {nv_rel}')
    raw_perm[92:171] = 92 + (q_maps['qvel_perm'][6:85] - 6)
    raw_sign[92:171] = q_maps['qvel_sign'][6:85]

    # [171:871]: act, [871:1571]: actuator_length, [1571:2271]: actuator_velocity
    raw_perm[171:871] = 171 + act700_perm
    raw_perm[871:1571] = 871 + act700_perm
    raw_perm[1571:2271] = 1571 + act700_perm

    # [2271:2289]: 6 landmark bodies relative to pelvis (x, y, z) in world frame
    lm_names = [model.body(kid).name for kid in key_ids]
    lm_name2i = {nm: idx for idx, nm in enumerate(lm_names)}
    for bi, bnm in enumerate(lm_names):
        pnm = swap_rl_name(bnm)
        sbi = lm_name2i[pnm] if (pnm is not None and pnm in lm_name2i) else bi
        raw_perm[2271 + 3 * bi:2271 + 3 * bi + 3] = [2271 + 3 * sbi, 2271 + 3 * sbi + 1, 2271 + 3 * sbi + 2]
        raw_sign[2271 + 3 * bi + 1] = -1.0

    # Derive 378-D causal_delta_v1 mirror map from extract_kin = [0:171] + [2271:2289]
    kin_idx = np.concatenate((np.arange(171, dtype=np.int64), np.arange(2271, 2289, dtype=np.int64)))
    kin_pos = {int(ri): ki for ki, ri in enumerate(kin_idx)}
    kin_perm = np.asarray([kin_pos[int(raw_perm[ri])] for ri in kin_idx], dtype=np.int64)
    kin_sign = raw_sign[kin_idx].astype(np.float32)
    d378_perm = np.concatenate((kin_perm, 189 + kin_perm))
    d378_sign = np.concatenate((kin_sign, kin_sign))

    return dict(
        raw2304_perm=raw_perm,
        raw2304_sign=raw_sign,
        d378_perm=d378_perm,
        d378_sign=d378_sign,
        act700_perm=act700_perm,
    )


@torch.no_grad()
def symmetrize_raw2289_norm_(
    policy: torch.nn.Module,
    raw2304_perm: torch.Tensor,
    raw2304_sign: torch.Tensor,
) -> None:
    """In-place L/R mirror symmetrization of `(2289,)` physical `mean` and `scale` buffers."""
    perm = raw2304_perm[:2289]
    sgn = raw2304_sign[:2289]
    m = policy.mean.data
    s = policy.scale.data
    v = s * s
    policy.mean.data.copy_(0.5 * (m + m[perm] * sgn))
    policy.scale.data.copy_(torch.sqrt((0.5 * (v + v[perm])).clamp_min(1e-8)))


def pelvis_heading_cs(raw: torch.Tensor | np.ndarray):
    """Singularity-free horizontal heading `(c, s)` immune to 360-degree sagittal pitch & side-lying rolls.

    Uses `col2 = col0 x col1` (pelvis local right axis): `(-col2_y, +col2_x)` stays constant `(cos yaw, sin yaw)`
    across the entire 360° pitch circle (prone, supine, inverted mid-dive-roll), smoothly blending to pelvis
    forward `(r00, r10)` only near pure ±90° side-lying rolls where `col2` is vertical and `(r00, r10)` is horizontal.
    Exact identity `(1.0, 0.0)` when facing +X upright.
    """
    is_np = isinstance(raw, np.ndarray)
    t = torch.as_tensor(raw, dtype=torch.float32) if is_np else raw
    r00, r01 = t[..., 1], t[..., 2]
    r10, r11 = t[..., 3], t[..., 4]
    r20, r21 = t[..., 5], t[..., 6]
    c2x = r10 * r21 - r20 * r11
    c2y = r20 * r01 - r00 * r21
    hx_alt = -c2y
    hy_alt = c2x
    alt_n = torch.hypot(hx_alt, hy_alt)
    alt_u_x = hx_alt / alt_n.clamp_min(1e-6)
    alt_u_y = hy_alt / alt_n.clamp_min(1e-6)
    x_n = torch.hypot(r00, r10)
    x_u_x = r00 / x_n.clamp_min(1e-6)
    x_u_y = r10 / x_n.clamp_min(1e-6)
    w_lat = ((alt_n - 0.15) / 0.20).clamp(0.0, 1.0)
    hx = w_lat * alt_u_x + (1.0 - w_lat) * x_u_x
    hy = w_lat * alt_u_y + (1.0 - w_lat) * x_u_y
    hn = torch.hypot(hx, hy).clamp_min(1e-6)
    ch, sh = hx / hn, hy / hn
    if is_np:
        return ch.numpy(), sh.numpy()
    return ch, sh
