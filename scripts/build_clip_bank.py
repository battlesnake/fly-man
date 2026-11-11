"""Clip bank for the motion tracker (GPU night plan P3).

For each training-split clip (configs/mocap-curriculum-v1.json) and the
privileged teacher's own walking cycle (tiled), the scalar 85-coordinate
reference is linearly resampled to the 50 Hz control rate, velocities are taken
by central differences, and every frame is converted to the free-root body
(free_root.transfer) for native kinematics. Stored per frame: the pose
features of human_fly.reference_features (heading-frame pelvis-relative markers,
pelvis velocity, height), heading, the 79 joint coordinates, and the full
free-root qpos/qvel for reference-state initialisation. Development clips are
never included.
"""
import argparse
import json
from pathlib import Path

import numpy as np

CLIPS = Path('artifacts/mocap/oriented-curriculum-20261104')
TRAIN = ('walk', 'side_left', 'side_right', 'stance', 'basketball', 'dance_steps', 'jab_left', 'jab_right')
DT = .02


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('/home/mark/tmp/human-fly/claude/clip-bank/bank.npz'))
    p.add_argument('--clips', default=','.join(TRAIN))
    p.add_argument('--walk-cycles', type=int, default=10)
    p.add_argument('--development', action='store_true',
                   help='build an evaluation-only bank of development-split clips (never for training)')
    a = p.parse_args()
    split = {c['id']: c['split'] for c in json.loads(Path('configs/mocap-curriculum-v1.json').read_text())['clips']}
    import mujoco
    import torch
    from human_fly.common_native_review import ReviewWorld
    from human_fly.free_root import transfer
    from human_fly.reference_features import pose
    world = ReviewWorld()
    base, model = world.base, world.model
    walk = base.trajectory.trajectories[0]
    world.scheduled_force, world.scheduled_bodies = np.zeros((10, 3)), ['thoracic1']*10
    world.reset(10, index=120, disturbance=None)
    act = world.data.act.copy()  # a typical walking activation for reset states
    floor = float(world.data.geom_xpos[model.geom('floor').id, 2])
    sources = []
    for clip in a.clips.split(','):
        if clip == 'teacher_walk':
            continue
        assert split[clip] == ('development' if a.development else 'train'), clip
        z = np.load(CLIPS/clip/'reference.npz')
        sources.append((clip, z['time']-z['time'][0], z['qpos'].astype(np.float64)))
    # Teacher walking cycle, tiled with the cyclic root advance used by its trajectory query.
    times = np.arange(0, a.walk_cycles*walk['terminate_time'], DT)
    q, _, _ = base.trajectory.query_batch(times, 0)
    sources.append(('teacher_walk', times, q.astype(np.float64)))

    marker_ids = world.marker_ids
    rows = {k: [] for k in ('pose', 'yaw', 'joints', 'qpos', 'qvel', 'clip')}
    ranges = []
    for ci, (clip, t, qs) in enumerate(sources):
        grid = np.arange(0, t[-1]+1e-9, DT)
        qr = np.stack([np.interp(grid, t, qs[:, j]) for j in range(qs.shape[1])], 1)
        vr = np.gradient(qr, DT, axis=0)
        start = sum(len(x) for x in rows['clip'])
        markers, xmats, vels = [], [], []
        for k in range(len(grid)):
            mujoco.mj_resetData(base.model, world.source)
            world.source.qpos[:], world.source.qvel[:] = qr[k], vr[k]
            mujoco.mj_forward(base.model, world.source)
            mujoco.mj_resetData(model, world.data)
            transfer(base.model, world.source, model, world.data)
            world.data.act[:] = act
            mujoco.mj_forward(model, world.data)
            markers.append(world.data.xpos[marker_ids].copy())
            xmats.append(world.data.xmat[world.pelvis_id].copy())
            vels.append(world.data.qvel[:3].copy())
            rows['joints'].append(world.data.qpos[7:].copy())
            rows['qpos'].append(world.data.qpos.copy()); rows['qvel'].append(world.data.qvel.copy())
        yaw, feats = pose(torch.tensor(np.asarray(markers)), torch.tensor(np.asarray(xmats)),
                          torch.tensor(np.asarray(vels)), floor)
        rows['pose'].append(feats.numpy()); rows['yaw'].append(yaw.numpy()); rows['clip'].append(np.full(len(grid), ci))
        ranges.append(dict(clip=clip, start=start, end=start+len(grid), seconds=round(float(grid[-1]), 2)))
        print(json.dumps(ranges[-1]), flush=True)
    out = dict(pose=np.concatenate(rows['pose']).astype(np.float32), yaw=np.concatenate(rows['yaw']).astype(np.float32),
               joints=np.asarray(rows['joints'], np.float32), qpos=np.asarray(rows['qpos']), qvel=np.asarray(rows['qvel']),
               clip=np.concatenate(rows['clip']).astype(np.int64), act=act, floor=floor)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out, ranges=json.dumps(ranges))
    print(json.dumps(dict(frames=len(out['yaw']), clips=[r['clip'] for r in ranges], floor=floor)))


if __name__ == '__main__':
    main()
