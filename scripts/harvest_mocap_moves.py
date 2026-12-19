"""Harvest physical martial-arts, dance, sidestep, and basketball-shuffle
recovery moves by rolling out the trained FlyWire motion tracker (L 1774) in
native free-root MuJoCo physics on strictly train-split mocap clips from bank.npz.

Lightweight (<500 MB RSS, zero msgym teacher allocation) using BODY + bank.npz
directly. Saves off-walk dynamic recovery segments in standard DAgger .npz format
(raw: [T, 2304] float32, label: [T, 138] float32).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from human_fly.disturbances import FallMonitor
from human_fly.free_mocap import BODY, PREPARED, physical_state
from human_fly.mocap_learning import rate_command
from human_fly.reference_features import (
    FUTURE,
    ReferenceStudent,
    imitation_reward,
    policy_features,
    pose,
    rotate_into,
    yaw_of,
)
from human_fly.retarget import LANDMARKS
from scripts.eval_student import load_student

MOCAP_CLIPS = (
    'side_left',
    'side_right',
    'dance_steps',
    'basketball',
    'stance',
    'jab_left',
    'jab_right',
)
DT = 0.02


def is_off_walk_dynamic(model, data, pelvis_id: int, floor: float) -> bool:
    rot = data.xmat[pelvis_id].reshape(3, 3)
    hx, hy = float(rot[0, 0]), float(rot[1, 0])
    hn = max(math.hypot(hx, hy), 1e-8)
    c, s = hx / hn, hy / hn
    vx = c * float(data.qvel[0]) + s * float(data.qvel[1])
    vy = -s * float(data.qvel[0]) + c * float(data.qvel[1])
    ang_spd = float(np.linalg.norm(data.qvel[3:6]))
    pelvis_z = float(data.xpos[pelvis_id, 2] - floor)
    toes_r_z = float(data.xpos[model.body('toes_r').id, 2] - floor)
    toes_l_z = float(data.xpos[model.body('toes_l').id, 2] - floor)
    return (
        abs(vy) > 0.24
        or vx > 1.34
        or vx < 0.50
        or max(toes_r_z, toes_l_z) > 0.068
        or pelvis_z < 0.85
        or ang_spd > 0.90
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tracker', default='/home/mark/tmp/human-fly/claude/night-20261126/L/main-t1/tracker-01774.pt')
    p.add_argument('--init', default='artifacts/claude/bc/graph-bal2x/checkpoint.pt')
    p.add_argument('--bank', default='/home/mark/tmp/human-fly/claude/clip-bank/bank.npz')
    p.add_argument('--out', type=Path, default=Path('/home/mark/tmp/human-fly/agy/dagger/mocap-r1'))
    p.add_argument('--starts', type=int, default=10)
    p.add_argument('--max-error', type=float, default=0.38)
    p.add_argument('--seed', type=int, default=20261129)
    a = p.parse_args()

    torch.set_num_threads(2)
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob('*.npz'):
        old.unlink()

    saved = torch.load(a.tracker, map_location='cpu', weights_only=False)
    student = load_student(a.init, saved.get('obs_clamp', 10.0))
    tracker = ReferenceStudent(student)
    tracker.load_state_dict(saved['tracker'])
    tracker.eval()
    error_mode = saved.get('ref_mode', 'absolute') == 'error'
    gi = student.group_index.numpy()

    prep_report = json.loads((PREPARED / 'report.json').read_text())
    key_ids = prep_report['key_body_ids']
    model = mujoco.MjModel.from_binary_path(str(BODY))
    data = mujoco.MjData(model)
    view = mujoco.MjData(model)
    pelvis_id = model.body('pelvis').id
    marker_ids = [model.body(n).id for n in LANDMARKS]
    walk_cmd = rate_command('walk_forward', (1.0, 0.0), 1.0)
    thorax_id = model.body('thoracic1').id

    zb = np.load(a.bank)
    all_ranges = json.loads(str(zb['ranges']))
    ranges = [r for r in all_ranges if r['clip'] in MOCAP_CLIPS]
    table = {
        'pose': torch.tensor(zb['pose']).float(),
        'yaw': torch.tensor(zb['yaw']).float(),
        'joints': torch.tensor(zb['joints']).float(),
        'qpos': zb['qpos'].astype(np.float64),
        'qvel': zb['qvel'].astype(np.float64),
        'act': zb['act'].copy(),
        'floor': float(zb['floor']),
    }
    floor = table['floor']
    future = torch.tensor(FUTURE)
    rng = np.random.default_rng(a.seed)
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION

    def sync_view():
        st = np.empty(mujoco.mj_stateSize(model, state_spec))
        mujoco.mj_getState(model, data, st, state_spec)
        mujoco.mj_setState(model, view, st, state_spec)
        mujoco.mj_fwdPosition(model, view)
        mujoco.mj_fwdVelocity(model, view)

    ep_idx = 0
    stats_by_clip = {}
    total_frames = 0
    for r in ranges:
        clip = r['clip']
        length = r['end'] - r['start']
        clip_frames = 0
        clip_eps = 0
        variants = [(k / a.starts, False) for k in range(a.starts)] + [(k / 6.0, True) for k in range(6)]
        for frac, pushed in variants:
            f0 = r['start'] + int(frac * max(1, length - max(FUTURE) - 18))
            end = r['end']
            ticks = end - f0 - max(FUTURE) - 4
            if ticks < 12:
                continue
            force = np.zeros((ticks + 10, 3))
            if pushed and ticks > 25:
                t_p = int(rng.integers(6, min(20, ticks - 10)))
                dur = int(rng.integers(6, 14))
                ang = float(rng.uniform(-math.pi, math.pi))
                mag = float(rng.uniform(25.0, 60.0))
                force[t_p:t_p + dur, 0] = mag * math.cos(ang)
                force[t_p:t_p + dur, 1] = mag * math.sin(ang)

            mujoco.mj_resetData(model, data)
            data.qpos[:] = table['qpos'][f0]
            data.qvel[:] = table['qvel'][f0]
            data.act[:] = table['act']
            mujoco.mj_forward(model, data)
            sync_view()
            monitor = FallMonitor(SimpleNamespace(model=model, data=view, pelvis_id=pelvis_id))
            monitor.sample()

            seg_raw, seg_lbl = [], []
            for t in range(ticks):
                markers = torch.tensor(view.xpos[marker_ids][None])
                yaw, now_pose = pose(
                    markers,
                    torch.tensor(view.xmat[pelvis_id][None]),
                    torch.tensor(data.qvel[None, :3]),
                    floor,
                )
                rows = torch.minimum(f0 + t + future, torch.tensor(end - 1))[None]
                if error_mode:
                    ref = policy_features(
                        table['pose'], table['yaw'], table['joints'],
                        rows, yaw.float(), now_pose.float(),
                        torch.tensor(data.qpos[None, 7:]).float(),
                    )
                else:
                    ref = policy_features(table['pose'], table['yaw'], table['joints'], rows, yaw.float())
                raw_np = np.r_[physical_state(model, view, key_ids), walk_cmd].astype(np.float32)
                if not np.isfinite(raw_np).all():
                    break
                with torch.no_grad():
                    u = tracker.pre_tanh(torch.from_numpy(raw_np)[None], ref)[0].numpy()
                grp = np.tanh(u).astype(np.float32)
                keep_frame = is_off_walk_dynamic(model, view, pelvis_id, floor)

                data.xfrc_applied[:] = 0.0
                data.xfrc_applied[thorax_id, :3] = force[t]
                warn0 = data.warning.number.copy()
                t0_sim = float(data.time)
                act_700 = np.clip(grp[gi].astype(np.float64), -1.0, 1.0)
                data.ctrl[:] = 1.0 / (1.0 + np.exp(-5.0 * (act_700 - 0.5)))
                mujoco.mj_step(model, data, nstep=10)
                if (abs(data.time - t0_sim - DT) > 1e-6 or np.any(data.warning.number - warn0)
                        or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all()
                        or np.abs(data.qvel).max() > 500.0):
                    break
                sync_view()
                monitor.sample()
                if monitor.first is not None or view.xpos[pelvis_id, 2] < 0.4:
                    break

                markers2 = torch.tensor(view.xpos[marker_ids][None])
                _, feats2 = pose(
                    markers2,
                    torch.tensor(view.xmat[pelvis_id][None]),
                    torch.tensor(data.qvel[None, :3]),
                    floor,
                )
                row_next = min(f0 + t + 1, end - 1)
                _, _, err = imitation_reward(
                    feats2.float(),
                    torch.tensor(data.qpos[None, 7:]).float(),
                    table['pose'][row_next][None],
                    table['joints'][row_next][None],
                    torch.tensor([False]),
                )
                if float(err[0]) > a.max_error:
                    break
                if keep_frame:
                    seg_raw.append(raw_np)
                    seg_lbl.append(grp)
                elif len(seg_raw) >= 8:
                    np.savez_compressed(
                        a.out / f'mocap-{clip}-{ep_idx:04d}.npz',
                        raw=np.asarray(seg_raw, dtype=np.float32),
                        label=np.asarray(seg_lbl, dtype=np.float32),
                        clip=clip,
                    )
                    clip_frames += len(seg_raw)
                    clip_eps += 1
                    ep_idx += 1
                    seg_raw, seg_lbl = [], []
                else:
                    seg_raw, seg_lbl = [], []

            if len(seg_raw) >= 8:
                np.savez_compressed(
                    a.out / f'mocap-{clip}-{ep_idx:04d}.npz',
                    raw=np.asarray(seg_raw, dtype=np.float32),
                    label=np.asarray(seg_lbl, dtype=np.float32),
                    clip=clip,
                )
                clip_frames += len(seg_raw)
                clip_eps += 1
                ep_idx += 1

        stats_by_clip[clip] = dict(segments=clip_eps, frames=clip_frames)
        total_frames += clip_frames
        print(json.dumps(dict(clip=clip, segments=clip_eps, frames=clip_frames)), flush=True)

    summary = dict(total_segments=ep_idx, total_frames=total_frames, by_clip=stats_by_clip)
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
