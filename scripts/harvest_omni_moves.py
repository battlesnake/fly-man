"""Retarget clean Male2 backward-retreat, yaw-turn, dodge, hop, and zero-momentum
sway/stand-to-walk BVH clips to the free-root MS-Human-700 rig and roll out the
FlyWire motion tracker (L 1774) in native 700-muscle MuJoCo physics (both clip
tracking and shoved walk->recovery transitions) to harvest omnidirectional
recovery primitives for Stage A ('Painting the Fence' v4).

Strict split guard: refuses any development-split BVH listed in configs/mocap-curriculum-v1.json.
"""
from __future__ import annotations

import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
import torch

from human_fly.disturbances import FallMonitor
from human_fly.free_mocap import BODY, PREPARED, physical_state
from human_fly.free_root import transfer
from human_fly.mocap import read_bvh
from human_fly.mocap_learning import MODEL, rate_command
from human_fly.mocap_orientation import SegmentIK, orientation_targets
from human_fly.reference_features import (
    FUTURE,
    ReferenceStudent,
    imitation_reward,
    policy_features,
    pose,
    yaw_of,
)
from human_fly.retarget import LANDMARKS, anatomical_targets
from scripts.eval_student import load_student
from scripts.retarget_mocap_curriculum import expanded_derivatives

DT = 0.02

# Strictly Male2 clips NOT in development split
OMNI_BVH_SPECS = [
    # 1. Sudden backward retreat & backward-to-forward recovery (mixed-051, mixed-050, mixed-041)
    ('quick_retreat', 'Male2_E6_QuickRetreat.bvh'),
    ('retreat', 'Male2_E5_Retreat.bvh'),
    ('stand_to_walk_back', 'Male2_B4_StandToWalkBackwards.bvh'),
    ('walk_backwards', 'Male2_B5_WalkBackwards.bvh'),
    ('walk_back_stop_fwd', 'Male2_B8_WalkBackwardsStopForward.bvh'),
    ('stand_to_run_back', 'Male2_C6_StandToRunBackwards.bvh'),
    ('run_back_stop_fwd', 'Male2_C10_RunBackwardsStopRunForward.bvh'),
    # 2. Yaw correction, crossover turns, & quick lateral/diagonal dodges (mixed-091, mixed-000, mixed-070)
    ('turn_left_45', 'Male2_B10_WalkTurnLeft45.bvh'),
    ('turn_right_45', 'Male2_B14_WalkTurnRight45.bvh'),
    ('turn_left_90', 'Male2_B9_WalkTurnLeft90.bvh'),
    ('turn_right_90', 'Male2_B12_WalkTurnRight90.bvh'),
    ('ma_sidestep_left', 'Male2_E9_SideStepLeft.bvh'),
    ('ma_sidestep_right', 'Male2_E10_SideStepRight.bvh'),
    ('dodge_left', 'Male2_E19_DodgeLeft.bvh'),
    ('dodge_right', 'Male2_E20_DodgeRight.bvh'),
    ('walk_hop_walk', 'Male2_B17_WalkToHopToWalk.bvh'),
    ('run_fwd', 'Male2_C3_Run.bvh'),
    # 3. Zero-momentum sway, arm counter-swing, & re-initiating step (mixed-050)
    ('sway_recover', 'Male2_A2_Sway.bvh'),
    ('swing_arms', 'Male2_A3_SwingArms.bvh'),
    ('stand_to_walk', 'Male2_B1_StandToWalk.bvh'),
    ('quick_sidestep_r', 'Male2_C25_QuickSidestepRight.bvh'),
    ('walk_back_turn_fwd', 'Male2_B7_WalkBackwardsTurnForward.bvh'),
    ('switch_stance_wide', 'Male2_D16_SwitchStanceMore.bvh'),
]


def retarget_bvh_to_free_root(bvh_path: Path, scalar_model, scalar_data, free_model, free_data,
                              marker_ids: list[int], pelvis_id: int, act_template: np.ndarray,
                              floor_z: float, max_seconds: float = 3.6) -> dict:
    raw = read_bvh(str(bvh_path))
    begin = min(0.25, raw.duration / 10.0)
    end = min(begin + max_seconds, raw.duration)
    motion = raw.resample(dt=0.04, start=begin, stop=end)
    names, targets, mapping = anatomical_targets(motion, scalar_model)
    rot_names, rotations = orientation_targets(motion, scalar_model, mapping)
    weights = [3.0 if n == 'pelvis' else 1.5 if 'toes' in n else 1.0 for n in names]
    ik = SegmentIK(scalar_model, names, rot_names, weights)
    q = ik.coordinates.expand(scalar_model.key_qpos[0, ik.coordinates.independent])[0]
    poses = []
    for i, target in enumerate(targets):
        ik.rotation_targets = rotations[i]
        q, _ = ik.solve(target, q, max_evaluations=60 if i == 0 else 25)
        poses.append(q)
    poses = np.asarray(poses)

    def foot_gap(q_vec):
        ik.positions(q_vec)
        return min(
            ik.data.geom_xpos[g, 2]
            - abs(ik.data.geom_xmat[g].reshape(3, 3)[2, 2]) * scalar_model.geom_size[g, 1]
            - scalar_model.geom_size[g, 0]
            for g in ik.foot_geoms
        )

    before = np.asarray([foot_gap(q_vec) for q_vec in poses])
    offset = float(np.quantile(before, 0.05) + 0.0005)
    poses[:, 1] -= offset

    times_40ms = np.arange(len(poses)) * 0.04
    grid_50hz = np.arange(0.0, times_40ms[-1] + 1e-9, DT)
    c = ik.coordinates
    spline = PchipInterpolator(times_40ms, poses[:, c.independent], axis=0)
    qva = [expanded_derivatives(c, spline(t), spline(t, 1), spline(t, 2)) for t in grid_50hz]
    qs = np.asarray([v[0] for v in qva])
    vs = np.asarray([v[1] for v in qva])

    markers, xmats, vels, joints, qpos_free, qvel_free = [], [], [], [], [], []
    for k in range(len(grid_50hz)):
        mujoco.mj_resetData(scalar_model, scalar_data)
        scalar_data.qpos[:] = qs[k]
        scalar_data.qvel[:] = vs[k]
        mujoco.mj_forward(scalar_model, scalar_data)
        mujoco.mj_resetData(free_model, free_data)
        transfer(scalar_model, scalar_data, free_model, free_data)
        free_data.act[:] = act_template
        mujoco.mj_forward(free_model, free_data)
        markers.append(free_data.xpos[marker_ids].copy())
        xmats.append(free_data.xmat[pelvis_id].copy())
        vels.append(free_data.qvel[:3].copy())
        joints.append(free_data.qpos[7:].copy().astype(np.float32))
        qpos_free.append(free_data.qpos.copy())
        qvel_free.append(free_data.qvel.copy())

    yaw, feats = pose(
        torch.tensor(np.asarray(markers)).float(),
        torch.tensor(np.asarray(xmats)).float(),
        torch.tensor(np.asarray(vels)).float(),
        floor_z,
    )
    return dict(
        pose=feats,
        yaw=yaw,
        joints=torch.from_numpy(np.asarray(joints)),
        qpos=np.asarray(qpos_free, dtype=np.float64),
        qvel=np.asarray(qvel_free, dtype=np.float64),
    )


def _retarget_worker(args_tuple):
    cid, bvh_name, bvh_path_str, model_xml_str, act_template, floor_z = args_tuple
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    scalar_model = (
        mujoco.MjModel.from_binary_path(model_xml_str)
        if model_xml_str.endswith('.mjb')
        else mujoco.MjModel.from_xml_path(model_xml_str)
    )
    scalar_data = mujoco.MjData(scalar_model)
    free_model = mujoco.MjModel.from_binary_path(str(BODY))
    free_data = mujoco.MjData(free_model)
    pelvis_id = free_model.body('pelvis').id
    marker_ids = [free_model.body(n).id for n in LANDMARKS]
    cdict = retarget_bvh_to_free_root(
        Path(bvh_path_str), scalar_model, scalar_data, free_model, free_data,
        marker_ids, pelvis_id, act_template, floor_z,
    )
    return cid, bvh_name, dict(
        pose=cdict['pose'].numpy(),
        yaw=cdict['yaw'].numpy(),
        joints=cdict['joints'].numpy(),
        qpos=cdict['qpos'],
        qvel=cdict['qvel'],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bvh-dir', type=Path, default=Path('/home/mark/tmp/human-fly/mocap-20261104/Male2_bvh'))
    p.add_argument('--model-xml', type=Path, default=Path(MODEL))
    p.add_argument('--tracker', default='/home/mark/tmp/human-fly/claude/night-20261126/L/main-t1/tracker-01774.pt')
    p.add_argument('--init', default='artifacts/claude/bc/graph-bal2x/checkpoint.pt')
    p.add_argument('--bank', default='/home/mark/tmp/human-fly/claude/clip-bank/bank.npz')
    p.add_argument('--cache-npz', type=Path, default=Path('/home/mark/tmp/human-fly/agy/omni_clip_bank.npz'))
    p.add_argument('--out', type=Path, default=Path('/home/mark/tmp/human-fly/agy/dagger/omni-mocap-r1'))
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--max-error', type=float, default=0.44)
    p.add_argument('--seed', type=int, default=20261130)
    a = p.parse_args()

    torch.set_num_threads(2)
    # Enforce strict train/dev split boundary
    decl = json.loads(Path('configs/mocap-curriculum-v1.json').read_text())
    dev_sources = {c['source'] for c in decl['clips'] if c['split'] != 'train'}
    for cid, bvh_name in OMNI_BVH_SPECS:
        if bvh_name in dev_sources:
            raise RuntimeError(f'Forbidden non-train BVH clip: {cid} ({bvh_name})')

    zb = np.load(a.bank)
    act_template = zb['act'].copy() if zb['act'].ndim == 1 else zb['act'][0].copy()
    floor_z = float(zb['floor'])

    free_model = mujoco.MjModel.from_binary_path(str(BODY))
    free_data = mujoco.MjData(free_model)
    view = mujoco.MjData(free_model)
    pelvis_id = free_model.body('pelvis').id
    thorax_id = free_model.body('thoracic1').id
    hum_l_id = free_model.body('humerus_l').id
    hum_r_id = free_model.body('humerus_r').id
    marker_ids = [free_model.body(n).id for n in LANDMARKS]
    key_ids = json.loads((PREPARED / 'report.json').read_text())['key_body_ids']
    walk_cmd = rate_command('walk_forward', (1.0, 0.0), 1.0)

    clips_dict = {}
    if a.cache_npz.exists():
        print('Loading cached retargeted omni bank:', a.cache_npz, flush=True)
        zc = np.load(a.cache_npz, allow_pickle=False)
        meta = json.loads(str(zc['ranges']))
        for m in meta:
            s, e = m['start'], m['end']
            clips_dict[m['clip']] = dict(
                pose=torch.from_numpy(zc['pose'][s:e]).float(),
                yaw=torch.from_numpy(zc['yaw'][s:e]).float(),
                joints=torch.from_numpy(zc['joints'][s:e]).float(),
                qpos=zc['qpos'][s:e].astype(np.float64),
                qvel=zc['qvel'][s:e].astype(np.float64),
            )
    else:
        pose_l, yaw_l, jnt_l, qp_l, qv_l, meta = [], [], [], [], [], []
        cursor = 0
        tasks = []
        for cid, bvh_name in OMNI_BVH_SPECS:
            bp = a.bvh_dir / bvh_name
            if not bp.exists():
                print(f'Skipping missing {bp}', flush=True)
                continue
            tasks.append((cid, bvh_name, str(bp), str(a.model_xml), act_template, floor_z))

        with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
            for cid, bvh_name, res in ex.map(_retarget_worker, tasks):
                clips_dict[cid] = dict(
                    pose=torch.from_numpy(res['pose']).float(),
                    yaw=torch.from_numpy(res['yaw']).float(),
                    joints=torch.from_numpy(res['joints']).float(),
                    qpos=res['qpos'],
                    qvel=res['qvel'],
                )
                n_f = len(res['qpos'])
                pose_l.append(res['pose'])
                yaw_l.append(res['yaw'])
                jnt_l.append(res['joints'])
                qp_l.append(res['qpos'])
                qv_l.append(res['qvel'])
                meta.append(dict(clip=cid, bvh=bvh_name, start=cursor, end=cursor + n_f))
                cursor += n_f
                print(f'Retargeted {cid:22s} ({bvh_name}): {n_f} frames ({n_f*DT:.2f}s)', flush=True)

        # Also add time-reversed teacher_walk for crisp continuous backward gait!
        all_ranges = json.loads(str(zb['ranges']))
        wr = [r for r in all_ranges if r['clip'] == 'teacher_walk'][0]
        rev_qp = zb['qpos'][wr['start']:wr['start'] + 240][::-1].copy()
        rev_qv = -zb['qvel'][wr['start']:wr['start'] + 240][::-1].copy()
        mk, xm, pv = [], [], []
        for qp, qv in zip(rev_qp, rev_qv):
            view.qpos[:] = qp
            view.qvel[:] = qv
            mujoco.mj_fwdPosition(free_model, view)
            mujoco.mj_fwdVelocity(free_model, view)
            mk.append(view.xpos[marker_ids].copy())
            xm.append(view.xmat[pelvis_id].copy())
            pv.append(qv[:3].copy())
        ryaw, rpose = pose(
            torch.tensor(np.asarray(mk)).float(),
            torch.tensor(np.asarray(xm)).float(),
            torch.tensor(np.asarray(pv)).float(),
            floor_z,
        )
        rjnt = torch.tensor(rev_qp[:, 7:]).float()
        clips_dict['rev_teacher_walk'] = dict(pose=rpose, yaw=ryaw, joints=rjnt, qpos=rev_qp, qvel=rev_qv)
        n_f = len(rev_qp)
        pose_l.append(rpose.numpy())
        yaw_l.append(ryaw.numpy())
        jnt_l.append(rjnt.numpy())
        qp_l.append(rev_qp)
        qv_l.append(rev_qv)
        meta.append(dict(clip='rev_teacher_walk', bvh='teacher_walk_reversed', start=cursor, end=cursor + n_f))
        a.cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            a.cache_npz,
            pose=np.concatenate(pose_l).astype(np.float32),
            yaw=np.concatenate(yaw_l).astype(np.float32),
            joints=np.concatenate(jnt_l).astype(np.float32),
            qpos=np.concatenate(qp_l),
            qvel=np.concatenate(qv_l),
            ranges=json.dumps(meta),
        )
        print('Saved retargeted omni clip bank ->', a.cache_npz, flush=True)

    # Roll out L 1774 across all omni clips (unpushed + omnidirectionally shoved!)
    saved = torch.load(a.tracker, map_location='cpu', weights_only=False)
    student = load_student(a.init, saved.get('obs_clamp', 10.0))
    tracker = ReferenceStudent(student)
    tracker.load_state_dict(saved['tracker'])
    tracker.eval()
    gi = student.group_index.numpy()
    future = torch.tensor(FUTURE)
    rng = np.random.default_rng(a.seed)
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION

    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob('*.npz'):
        old.unlink()

    def sync_view():
        st = np.empty(mujoco.mj_stateSize(free_model, state_spec))
        mujoco.mj_getState(free_model, free_data, st, state_spec)
        mujoco.mj_setState(free_model, view, st, state_spec)
        mujoco.mj_fwdPosition(free_model, view)
        mujoco.mj_fwdVelocity(free_model, view)

    ep_idx = 0
    stats = {}
    total_frames = 0
    push_bodies = (thorax_id, hum_l_id, hum_r_id)

    for cid, cdict in clips_dict.items():
        length = len(cdict['qpos'])
        c_frames, c_eps = 0, 0
        variants = [(k / 8.0, False) for k in range(8)] + [(k / 8.0, True) for k in range(8)]
        for frac, pushed in variants:
            f0 = int(frac * max(1, length - max(FUTURE) - 18))
            ticks = length - f0 - max(FUTURE) - 3
            if ticks < 10:
                continue
            force = np.zeros((ticks + 5, 3))
            p_body = thorax_id
            if pushed and ticks > 18:
                t_p = int(rng.integers(3, min(14, ticks - 8)))
                dur = int(rng.integers(5, 14))
                ang = float(rng.uniform(-math.pi, math.pi))
                mag = float(rng.uniform(35.0, 95.0))
                force[t_p:t_p + dur, 0] = mag * math.cos(ang)
                force[t_p:t_p + dur, 1] = mag * math.sin(ang)
                p_body = int(rng.choice(push_bodies))

            mujoco.mj_resetData(free_model, free_data)
            free_data.qpos[:] = cdict['qpos'][f0]
            free_data.qvel[:] = cdict['qvel'][f0]
            free_data.act[:] = act_template
            # Randomly rotate initial world yaw so policy learns world-frame +X alignment vs arbitrary yaw!
            yaw_jit = float(rng.uniform(-0.55, 0.55)) if pushed else 0.0
            if abs(yaw_jit) > 1e-4:
                half = 0.5 * yaw_jit
                dq = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
                q_cur = free_data.qpos[3:7].copy()
                q_new = np.empty(4)
                mujoco.mju_mulQuat(q_new, dq, q_cur)
                free_data.qpos[3:7] = q_new
                c_y, s_y = math.cos(yaw_jit), math.sin(yaw_jit)
                vx0, vy0 = free_data.qvel[0], free_data.qvel[1]
                free_data.qvel[0] = c_y * vx0 - s_y * vy0
                free_data.qvel[1] = s_y * vx0 + c_y * vy0

            mujoco.mj_forward(free_model, free_data)
            sync_view()
            mon = FallMonitor(SimpleNamespace(model=free_model, data=view, pelvis_id=pelvis_id))
            mon.sample()

            seg_raw, seg_lbl = [], []
            for t in range(ticks):
                markers = torch.tensor(view.xpos[marker_ids][None]).float()
                yaw_now, now_pose = pose(
                    markers,
                    torch.tensor(view.xmat[pelvis_id][None]).float(),
                    torch.tensor(free_data.qvel[None, :3]).float(),
                    floor_z,
                )
                rows = torch.minimum(f0 + t + future, torch.tensor(length - 1))[None]
                ref_yaw = cdict['yaw'] + yaw_jit
                ref = policy_features(
                    cdict['pose'], ref_yaw, cdict['joints'],
                    rows, yaw_now, now_pose,
                    torch.tensor(free_data.qpos[None, 7:]).float(),
                )
                raw_np = np.r_[physical_state(free_model, view, key_ids), walk_cmd].astype(np.float32)
                if not np.isfinite(raw_np).all():
                    break
                with torch.no_grad():
                    u = tracker.pre_tanh(torch.from_numpy(raw_np)[None], ref)[0].numpy()
                grp = np.tanh(u).astype(np.float32)

                free_data.xfrc_applied[:] = 0.0
                free_data.xfrc_applied[p_body, :3] = force[t]
                warn0 = free_data.warning.number.copy()
                t0_sim = float(free_data.time)
                act_700 = np.clip(grp[gi].astype(np.float64), -1.0, 1.0)
                free_data.ctrl[:] = 1.0 / (1.0 + np.exp(-5.0 * (act_700 - 0.5)))
                mujoco.mj_step(free_model, free_data, nstep=10)
                if (abs(free_data.time - t0_sim - DT) > 1e-6 or np.any(free_data.warning.number - warn0)
                        or not np.isfinite(free_data.qpos).all() or not np.isfinite(free_data.qvel).all()
                        or np.abs(free_data.qvel).max() > 500.0):
                    break
                sync_view()
                mon.sample()
                if mon.first is not None or view.xpos[pelvis_id, 2] < 0.45:
                    break

                markers2 = torch.tensor(view.xpos[marker_ids][None]).float()
                _, feats2 = pose(
                    markers2,
                    torch.tensor(view.xmat[pelvis_id][None]).float(),
                    torch.tensor(free_data.qvel[None, :3]).float(),
                    floor_z,
                )
                row_next = min(f0 + t + 1, length - 1)
                _, _, err = imitation_reward(
                    feats2,
                    torch.tensor(free_data.qpos[None, 7:]).float(),
                    cdict['pose'][row_next][None],
                    cdict['joints'][row_next][None],
                    torch.tensor([False]),
                )
                if float(err[0]) > a.max_error:
                    break
                seg_raw.append(raw_np)
                seg_lbl.append(grp)

            if len(seg_raw) >= 6:
                np.savez_compressed(
                    a.out / f'ep-{ep_idx:05d}-{cid}.npz',
                    raw=np.asarray(seg_raw, dtype=np.float32),
                    label=np.asarray(seg_lbl, dtype=np.float32),
                    clip=cid,
                )
                ep_idx += 1
                c_eps += 1
                c_frames += len(seg_raw)
                total_frames += len(seg_raw)
        stats[cid] = dict(segments=c_eps, frames=c_frames)
        print(f'Harvested {cid:22s}: {c_eps:2d} segs, {c_frames:4d} frames', flush=True)

    summary = dict(total_segments=ep_idx, total_frames=total_frames, by_clip=stats)
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('DONE omni harvest:', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
