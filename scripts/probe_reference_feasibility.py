"""Are the training-bank clips trackable at all? (diagnostic after the 12 Nov T1 night)

The T1 tracker lost ~70 % of clip episodes at any learning rate. Two explanations:
(a) PPO from a zero-initialised reference input lacks signal; (b) the retargeted
clips are not dynamically consistent (4 Nov audit: ~250-550 N of missing root
force), so no muscle policy can follow them. This probe idealises the actuators.

Conditions, all from the evaluator's starts (clip frames 0, 1/3, 2/3; reference-state
initialisation from the bank's qpos/qvel), same lost rule (mean marker error > 0.4 m):
  zero        zero tracker (graph-bal2x, reference ignored), no help: the evaluator baseline
  root        zero tracker plus a PD force/torque on the 6 free-root dofs toward the reference
  joint       relaxed muscles (action -1) plus PD torques on every hinge dof, root unassisted
  joint_root  joint plus root: full-state PD tracking (should be near-perfect)
PD per 2 ms substep: tau_s = ((M^-1)_ss)^-1 (kp e + kd de)_s on the assisted dofs s;
no gravity compensation (tree-based compensation lifts the stance foot), so contacts carry the weight;
targets linearly interpolated between the 20 ms reference frames. Reported: completion,
fall/lost, marker error, and the root force (N), root torque (N m) and hinge torque (N m)
the help supplied. `joint` has no balance feedback, so it loses even the teacher walk: it is
not a feasibility test. The measure is the root help `joint_root` needs on each clip against
the physically consistent teacher walk (control): far larger root help means the clip is not
dynamically consistent for this body as given.

Uses the training bank only (diagnostic; the development bank stays evaluation-only).
"""
import argparse
import json
from pathlib import Path

import numpy as np

CONDITIONS = ('zero', 'root', 'joint', 'joint_root')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank', default='/home/mark/tmp/human-fly/claude/clip-bank/bank.npz')
    p.add_argument('--init', default='artifacts/claude/bc/graph-bal2x/checkpoint.pt')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--conditions', default=','.join(CONDITIONS))
    p.add_argument('--clips', default='', help='comma list; default all')
    p.add_argument('--hz', type=float, default=4., help='PD natural frequency')
    p.add_argument('--max-error', type=float, default=.4)
    p.add_argument('--walk-seconds', type=float, default=10.)
    a = p.parse_args()
    import mujoco
    import torch
    from human_fly.common_native_review import ReviewWorld, raw_input
    from human_fly.free_teacher import Measurement
    from human_fly.reference_features import FUTURE, ReferenceStudent, imitation_reward, policy_features, pose
    from scripts.eval_student import load_student
    torch.set_num_threads(4)
    z = np.load(a.bank)
    ranges = json.loads(str(z['ranges']))
    table = {k: torch.tensor(z[k]) for k in ('pose', 'yaw', 'joints')}
    student = load_student(a.init)
    tracker = ReferenceStudent(student).eval()
    gi = student.group_index.numpy()
    world = ReviewWorld()
    model, data = world.model, world.data
    floor = float(z['floor'])
    future = torch.tensor(FUTURE)
    nv = model.nv
    w = 2*np.pi*a.hz
    kp, kd = w*w, 2*w
    relaxed = world.env.action(-np.ones(700))
    M = np.zeros((nv, nv))
    err = np.zeros(nv)
    wanted = [c for c in a.clips.split(',') if c]
    rows_out = []
    for cond in a.conditions.split(','):
        sel = np.zeros(nv, bool)
        if cond in ('root', 'joint_root'):
            sel[:6] = True
        if cond in ('joint', 'joint_root'):
            sel[6:] = True
        for r in ranges:
            if wanted and r['clip'] not in wanted:
                continue
            length = r['end']-r['start']
            if r['clip'] == 'teacher_walk':
                length = min(length, int(a.walk_seconds/.02)+max(FUTURE)+5)
            for frac in (0., 1/3, 2/3):
                if r['clip'] == 'teacher_walk' and frac > 0:
                    continue
                f0 = r['start']+int(frac*(length-max(FUTURE)-20))
                end = r['start']+length
                ticks = end-f0-max(FUTURE)-5
                if ticks < 10:
                    continue
                world.scheduled_force, world.scheduled_bodies = np.zeros((ticks+10, 3)), ['thoracic1']*(ticks+10)
                mujoco.mj_resetData(model, data)
                data.qpos[:], data.qvel[:], data.act[:] = z['qpos'][f0], z['qvel'][f0], z['act']
                mujoco.mj_forward(model, data)
                world.measurement = Measurement.capture(data, world.key_ids, world.pelvis_id)
                world.origin_time = world.rollout_start = float(data.time)
                world.restart_monitor()
                errs, fell, lost, done = [], False, False, 0
                root_f, root_t, hinge_t = [], [], []
                for t in range(ticks):
                    if cond in ('zero', 'root'):
                        markers = torch.tensor(world.view.xpos[world.marker_ids][None])
                        yaw, _ = pose(markers, torch.tensor(world.view.xmat[world.pelvis_id][None]),
                                      torch.tensor(data.qvel[None, :3]), floor)
                        rows = torch.minimum(f0+t+future, torch.tensor(end-1))[None]
                        ref = policy_features(table['pose'], table['yaw'], table['joints'], rows, yaw.float())
                        raw = torch.from_numpy(raw_input(world))[None]
                        with torch.no_grad():
                            u = tracker.pre_tanh(raw, ref)[0].numpy()
                        control = world.env.action(np.clip(np.tanh(u)[gi].astype(np.float64), -1, 1))
                    else:
                        control = relaxed
                    data.ctrl[:] = control
                    data.xfrc_applied[:] = 0
                    r0, r1 = min(f0+t, end-1), min(f0+t+1, end-1)
                    for s in range(10):
                        if sel.any():
                            x = (s+1)/10.
                            qa, qb = z['qpos'][r0], z['qpos'][r1]
                            target = qa*(1-x)+qb*x
                            target[3:7] /= np.linalg.norm(target[3:7])
                            mujoco.mj_differentiatePos(model, err, 1., data.qpos, target)
                            dq = (z['qvel'][r0]*(1-x)+z['qvel'][r1]*x)-data.qvel
                            mujoco.mj_fullM(model, data, M)
                            acc = kp*err+kd*dq
                            # Effective inertia of the assisted dofs while the others move freely:
                            # ((M^-1)_ss)^-1. Using M_ss over-gains light free chains (unstable at 2 ms).
                            tau = np.zeros(nv)
                            tau[sel] = np.linalg.solve(np.linalg.inv(M)[np.ix_(sel, sel)], acc[sel])
                            tau[~sel] = 0.
                            data.qfrc_applied[:] = tau
                            if s == 9:
                                root_f.append(float(np.linalg.norm(tau[:3]))); root_t.append(float(np.linalg.norm(tau[3:6])))
                                hinge_t.append(float(np.abs(tau[6:]).max()))
                        mujoco.mj_step(model, data)
                    data.qfrc_applied[:] = 0
                    if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()) or np.abs(data.qvel).max() > 500:
                        fell = True; break
                    world.refresh(); world.monitor.sample()
                    if world.first_failure is None and (world.monitor.first is not None or world.view.xpos[world.pelvis_id, 2] < .4):
                        world.first_failure = float(data.time-world.rollout_start)
                    if world.first_failure is not None:
                        fell = True; break
                    markers = torch.tensor(world.view.xpos[world.marker_ids][None])
                    _, feats = pose(markers, torch.tensor(world.view.xmat[world.pelvis_id][None]),
                                    torch.tensor(data.qvel[None, :3]), floor)
                    _, _, e = imitation_reward(feats.float(), torch.tensor(data.qpos[None, 7:]).float(),
                                               table['pose'][r1][None], table['joints'][r1][None], torch.tensor([False]))
                    errs.append(float(e[0])); done = t+1
                    if e[0] > a.max_error:
                        lost = True; break
                q = lambda v, pc: round(float(np.percentile(v, pc)), 1) if v else None
                rows_out.append(dict(condition=cond, clip=r['clip'], start_fraction=round(frac, 2), ticks=ticks,
                                     completed=round(done/ticks, 3), fell=fell, lost=lost,
                                     mean_marker_error_m=round(float(np.mean(errs)), 4) if errs else None,
                                     root_force_n_p50=q(root_f, 50), root_force_n_p95=q(root_f, 95),
                                     root_torque_nm_p95=q(root_t, 95), hinge_torque_nm_p95=q(hinge_t, 95)))
                print(json.dumps(rows_out[-1]), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for r in rows_out:
        s = summary.setdefault(r['condition'], {}).setdefault(r['clip'], dict(starts=0, completed=0, mean_fraction=0., err=[]))
        s['starts'] += 1; s['completed'] += r['completed'] >= .999; s['mean_fraction'] += r['completed']
        if r['mean_marker_error_m'] is not None:
            s['err'].append(r['mean_marker_error_m'])
    for c in summary.values():
        for s in c.values():
            s['mean_fraction'] = round(s['mean_fraction']/s['starts'], 3)
            s['err'] = round(float(np.mean(s['err'])), 3) if s['err'] else None
    (a.out/'report.json').write_text(json.dumps(dict(args={k: str(v) for k, v in vars(a).items()}, rows=rows_out,
                                                     summary=summary), indent=1))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
