"""Can the privileged walking teacher physically follow retargeted mocap clips?

The msgym teacher observes the current pose, the reference pose, five future
reference poses and reference key-body offsets; it has no explicit phase input,
so it is a general reference tracker that may transfer beyond walking. Each
retargeted clip (artifacts/mocap/oriented-curriculum-20261104/<id>/reference.npz,
scalar 85-coordinate chart, 25 fps) is appended to the teacher's trajectory bank;
the body starts in the clip's first frame and the clock teacher tracks the clip
for its duration. Reported per clip: fall time, pelvis-relative marker RMS
against the reference, root displacement error. Diagnostic only: no training,
no development sources (clips are kinematic references, not walking sources).
"""
import argparse
import json
from pathlib import Path

import numpy as np

CLIPS = Path('artifacts/mocap/oriented-curriculum-20261104')
_W = {}


def clip_trajectory(base, qpos, frame_dt):
    import mujoco
    m, d = base.model, mujoco.MjData(base.model)
    xpos = []
    for q in qpos:
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); xpos.append(d.xpos.copy())
    qpos = qpos.astype(np.float32); xpos = np.asarray(xpos, np.float32)
    qvel = np.zeros_like(qpos); qvel[:-1] = (qpos[1:]-qpos[:-1])/frame_dt
    n = len(qpos)
    return dict(qpos_traj=qpos, xpos_traj=xpos, qvel_traj=qvel, framerate=1/frame_dt, velocity=0., period=n*frame_dt,
                stride=0., num_frames=n, dt=frame_dt, terminate_time=n*frame_dt,
                pelvis_trans=(xpos[-1, 1, :]-xpos[0, 1, :]).astype(np.float32))


def init(balance):
    import torch
    torch.set_num_threads(1)
    if balance:
        from scripts.balance_teacher_sweep import make_world
        _W['world'] = make_world(); _W['world'].gains = (balance, balance, 0., 0.)
    else:
        from human_fly.common_teacher_review import TeacherReviewWorld
        _W['world'] = TeacherReviewWorld()
    _W['balance'] = balance


def start(world, index, q0, v0):
    import mujoco
    from human_fly.free_root import transfer
    from human_fly.free_teacher import Measurement
    base = world.base
    mujoco.mj_resetData(base.model, world.source)
    world.source.qpos[:], world.source.qvel[:] = q0, v0
    mujoco.mj_forward(base.model, world.source)
    mujoco.mj_resetData(world.model, world.data)
    transfer(base.model, world.source, world.model, world.data)
    mujoco.mj_forward(world.model, world.data)
    world.measurement = Measurement.capture(world.data, world.key_ids, world.pelvis_id)
    world.initial_reference, world.trajectory = 0., index
    base.init_time, base.current_traj_index = 0., index
    world.origin_time = world.rollout_start = float(world.data.time)
    world.pulse, world.seed, world.source_index = None, -1, 0
    world.scheduled_force, world.scheduled_bodies = np.zeros((0, 3)), []
    world.restart_monitor()


def run(clip):
    from human_fly.free_teacher import ScalarChartError
    from human_fly.mocap_learning import InvalidPhysics
    world = _W['world']; base = world.base
    if clip.startswith('bank:'):
        # Control: one of the teacher's own walking trajectories through the same splice.
        own = base.trajectory.trajectories[int(clip[5:])]
        frame_dt = float(own['dt'])
        z = dict(qpos=own['qpos_traj'].astype(np.float64), qvel=own['qvel_traj'].astype(np.float64),
                 model_markers=None, marker_names=[])
    else:
        z = np.load(CLIPS/clip/'reference.npz')
        frame_dt = float(z['time'][1]-z['time'][0])
    bank = base.trajectory.trajectories
    if clip.startswith('bank:'):
        index, traj = int(clip[5:]), bank[int(clip[5:])]  # original cyclic trajectory, run 3 s
    else:
        traj = clip_trajectory(base, z['qpos'], frame_dt)
        if 'clip_index' not in _W:
            bank.append(traj); _W['clip_index'] = len(bank)-1; base.trajectory.num_trajectories = len(bank)
        else:
            bank[_W['clip_index']] = traj
        index = _W['clip_index']
    if _W['balance']:
        from human_fly.resync_teacher import PhaseEstimator
        world.estimator = PhaseEstimator(traj, base.dt)
        world.phase_log = []; world.lead, world.filtered = 0., None
    start(world, index, z['qpos'][0], z['qvel'][0])
    names = list(z['marker_names'])
    ticks = 150 if clip.startswith('bank:') else int((traj['terminate_time']-7*base.dt)/.02)
    fell, reason, errs, root = None, None, [], []
    for k in range(ticks):
        try:
            action = np.clip(np.asarray(world.teacher_action(), dtype=np.float64), -1, 1)
            world.step(action)
        except (ScalarChartError, InvalidPhysics) as e:
            fell, reason = k*.02, type(e).__name__; break
        if world.first_failure is not None:
            fell, reason = (k+1)*.02, 'fall'; break
        t = (k+1)*.02
        f = int(round(t/frame_dt))
        if z['model_markers'] is not None and abs(f*frame_dt-t) < 1e-6 and f < len(z['qpos']):
            sim = world.view.xpos[world.marker_ids]
            ref = z['model_markers'][f]
            p = names.index('pelvis')
            errs.append(np.sqrt(np.mean(np.sum(((sim-sim[p])-(ref-ref[p]))**2, -1))))
            root.append(np.linalg.norm(sim[p, :2]-ref[p, :2]))
    return dict(clip=clip, balance=_W['balance'], duration=round(ticks*.02, 2), fell=fell, reason=reason,
                marker_rms_cm=round(100*float(np.mean(errs)), 1) if errs else None,
                root_error_end_cm=round(100*float(root[-1]), 1) if root else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clips', default='walk,side_left,side_right,quick_side,stance,basketball,dance_steps,jab_left,jab_right,tai_chi')
    p.add_argument('--balance', type=float, default=0., help='capture-point gain (0 = clock teacher)')
    a = p.parse_args()
    init(a.balance)
    for clip in a.clips.split(','):
        print(json.dumps(run(clip)), flush=True)


if __name__ == '__main__':
    main()
