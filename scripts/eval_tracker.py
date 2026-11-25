"""Native evaluation of a motion tracker (GPU night plan P7, T1).

For each clip in a bank (training bank, or the evaluation-only development bank
from build_clip_bank --development), the native review world starts at clip
frames 0, 1/3 and 2/3 of the way through (reference-state initialisation, the
bank's free-root qpos/qvel and activation), and the tracker runs until the clip's
end (teacher_walk: up to --walk-seconds). Reported per clip and start: fall,
reference lost (mean marker error > --max-error), mean marker error, fraction of
the clip completed. --tracker zero evaluates graph-bal2x with zero reference
weights, the tracker's step-0 baseline.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tracker', required=True, help='tracker-*.pt or "zero"')
    p.add_argument('--init', default='artifacts/claude/bc/graph-bal2x/checkpoint.pt')
    p.add_argument('--bank', default='/home/mark/tmp/human-fly/claude/clip-bank/bank.npz')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-error', type=float, default=.4)
    p.add_argument('--walk-seconds', type=float, default=10.)
    p.add_argument('--obs-clamp', type=float, default=10., help='zero tracker only: clip of the student\'s normalised inputs')
    p.add_argument('--starts', type=int, default=3,
                   help='evenly spaced start fractions per clip, k/starts (3: 0, 1/3, 2/3 as before; one start decides the bar at 13)')
    p.add_argument('--noise-std', type=float, default=0., help='pre-tanh Gaussian exploration noise (training-noise robustness check)')
    p.add_argument('--noise-seed', type=int, default=0)
    p.add_argument('--clips', default='', help='comma list of clips to evaluate; default all')
    p.add_argument('--disturb-cases', default='', help='cases.json of the common native review matrix: evaluate only teacher_walk, '
                   'one episode per case (start 0), with the case\'s force pulses; compare against --tracker zero on the same cases')
    p.add_argument('--conditions', default='calm,lateral,back,mixed', help='with --disturb-cases: conditions to run (wind has no pulses)')
    p.add_argument('--per-condition', type=int, default=20, help='with --disturb-cases: first N cases of each condition')
    p.add_argument('--case-offset', type=int, default=0, help='with --disturb-cases: skip the first N cases of each condition (held-out cases)')
    p.add_argument('--keep-going', action='store_true', help='do not stop at reference loss: run to the clip end or a physical fall; adds '
                   'fell_tick, final_error_m (mean marker error over the last 50 ticks) and recovered (no fall, final error under --max-error)')
    p.add_argument('--ref-gain', type=float, default=1., help='diagnostic: multiply the normalised reference features by this (0 = ignore the reference)')
    p.add_argument('--ref-clamp', type=float, default=0., help='diagnostic: clamp the normalised reference features to +-this (0 = the model\'s own +-10)')
    p.add_argument('--ref-zero', default='', help='diagnostic: comma list of reference feature groups to zero (after normalisation): '
                   'markers, velocity, height, heading, joints')
    p.add_argument('--gate-lo', type=float, default=0., help='diagnostic: fade the reference to zero as the previous tick\'s marker error rises from --gate-lo to --gate-hi (0 = off)')
    p.add_argument('--gate-hi', type=float, default=0.)
    p.add_argument('--no-saved-gate', action='store_true', help='ignore the vel_gate stored in the save (gpu_tracker --vel-gate)')
    p.add_argument('--gate-hold', type=int, default=0, help='keep the gate at its lowest value of the last N ticks (a latch)')
    p.add_argument('--gate-on', default='err', choices=('err', 'vel', 'joints'), help='signal the gate fades on: previous tick marker error, or the current reference-error velocity / joint norm')
    p.add_argument('--trace', action='store_true', help='diagnostic: per-tick marker error and reference-error velocity/height/joint norms in each row')
    a = p.parse_args()
    import mujoco
    import torch
    from human_fly.common_native_review import ReviewWorld, raw_input
    from human_fly.free_teacher import Measurement
    from human_fly.mocap_learning import InvalidPhysics
    from human_fly.reference_features import FUTURE, POSE, REF_DIM, ReferenceStudent, imitation_reward, policy_features, pose
    from scripts.eval_student import load_student
    torch.set_num_threads(4)
    z = np.load(a.bank)
    ranges = json.loads(str(z['ranges']))
    table = {k: torch.tensor(z[k]) for k in ('pose', 'yaw', 'joints')}
    saved = None if a.tracker == 'zero' else torch.load(a.tracker, map_location='cpu', weights_only=False)
    # a save carries the input clip it was trained with; --obs-clamp applies to the zero tracker
    student = load_student(a.init, a.obs_clamp if saved is None else saved.get('obs_clamp', 10.))
    tracker = ReferenceStudent(student)
    error_mode = False
    if saved is not None:
        tracker.load_state_dict(saved['tracker'])
        error_mode = saved.get('ref_mode', 'absolute') == 'error'
    tracker.eval()
    if saved is not None and saved.get('vel_gate') and not a.gate_hi and not a.no_saved_gate:  # a gated training run's own gate
        g = saved['vel_gate']
        a.gate_on, a.gate_lo, a.gate_hi, a.gate_hold = 'vel', g['lo'], g['hi'], g['hold']
        print(f'applying the save\'s velocity gate {g}', flush=True)
    keep = torch.ones(REF_DIM)
    for g in [g for g in a.ref_zero.split(',') if g]:  # layout of reference_features.policy_features: per future frame POSE+2, then 79 joints
        if g == 'joints':
            keep[len(FUTURE)*(POSE+2):] = 0.
            continue
        for j in range(len(FUTURE)):
            o = j*(POSE+2)
            keep[{'markers': slice(o, o+51), 'velocity': slice(o+51, o+54), 'height': slice(o+54, o+55),
                  'heading': slice(o+POSE, o+POSE+2)}[g]] = 0.
    recent = []

    def gate(errs, ref):
        if not a.gate_hi:
            return 1.
        if a.gate_on == 'err':
            if not errs:
                return 1.
            x = errs[-1]
        else:
            x = float(ref[0, 51:54].norm()) if a.gate_on == 'vel' else float(ref[0, 4*(POSE+2):].norm())
        g = float(np.clip((a.gate_hi-x)/(a.gate_hi-a.gate_lo), 0., 1.))
        recent.append(g)
        del recent[:-max(a.gate_hold, 1)]
        return min(recent)
    gi = student.group_index.numpy()
    world = ReviewWorld()
    model = world.model
    floor = float(z['floor'])
    future = torch.tensor(FUTURE)
    rows_out = []
    noise = np.random.default_rng(a.noise_seed)
    wanted = {c for c in a.clips.split(',') if c}
    picked = []
    if a.disturb_cases:
        from human_fly.common_evaluation import schedule
        every = json.loads(Path(a.disturb_cases).read_text())['cases']
        picked = [c for k in a.conditions.split(',') for c in [c for c in every if c['condition'] == k][a.case_offset:a.case_offset+a.per_condition]]
        assert picked, f'no cases for {a.conditions}'
    assert wanted <= {r['clip'] for r in ranges}, f'unknown clips {wanted}'
    for r in ranges:
        if wanted and r['clip'] not in wanted or picked and r['clip'] != 'teacher_walk':
            continue
        length = r['end']-r['start']
        if r['clip'] == 'teacher_walk':
            length = min(length, int(a.walk_seconds/.02)+max(FUTURE)+5)
        for frac, case in ([(0., c) for c in picked] if picked else [(k/a.starts, None) for k in range(a.starts)]):
            if r['clip'] == 'teacher_walk' and frac > 0:
                continue
            f0 = r['start']+int(frac*(length-max(FUTURE)-20))
            end = r['start']+length
            ticks = end-f0-max(FUTURE)-5
            if ticks < 10:
                continue
            world.scheduled_force, world.scheduled_bodies = np.zeros((ticks+10, 3)), ['thoracic1']*(ticks+10)
            if case:  # the case's pulses, from the walk's first tick (the clip start stands in for the review source state)
                world.scheduled_force, world.scheduled_bodies = schedule(case)
            mujoco.mj_resetData(model, world.data)
            world.data.qpos[:], world.data.qvel[:], world.data.act[:] = z['qpos'][f0], z['qvel'][f0], z['act']
            mujoco.mj_forward(model, world.data)
            world.measurement = Measurement.capture(world.data, world.key_ids, world.pelvis_id)
            world.origin_time = world.rollout_start = float(world.data.time)
            world.restart_monitor()
            errs, fell, lost, done, lost_at, fell_tick, trace = [], False, False, 0, None, None, []
            recent.clear()
            for t in range(ticks):
                markers = torch.tensor(world.view.xpos[world.marker_ids][None])
                yaw, now_pose = pose(markers, torch.tensor(world.view.xmat[world.pelvis_id][None]),
                                     torch.tensor(world.data.qvel[None, :3]), floor)
                rows = torch.minimum(f0+t+future, torch.tensor(end-1))[None]
                if error_mode:  # reference minus current pose (gpu_tracker --ref-mode error)
                    ref = policy_features(table['pose'], table['yaw'], table['joints'], rows, yaw.float(), now_pose.float(),
                                          torch.tensor(world.data.qpos[None, 7:]).float())
                else:
                    ref = policy_features(table['pose'], table['yaw'], table['joints'], rows, yaw.float())
                if saved is not None and (a.ref_gain != 1. or a.ref_clamp or a.ref_zero or a.gate_hi):  # diagnostic knobs on the normalised reference
                    n = (ref-tracker.ref_mean)/tracker.ref_scale*a.ref_gain*keep*gate(errs, ref)
                    if a.ref_clamp:
                        n = torch.clamp(n, -a.ref_clamp, a.ref_clamp)
                    ref = n*tracker.ref_scale+tracker.ref_mean
                if a.trace:
                    trace.append([round(float(ref[0, 51:54].norm()), 4), round(float(ref[0, 54].abs()), 4), round(float(ref[0, 4*(POSE+2):].norm()), 4),
                                  round(float(ref[0, :51].norm()), 4)])
                raw = torch.from_numpy(raw_input(world))[None]
                with torch.no_grad():
                    u = tracker.pre_tanh(raw, ref)[0].numpy()
                if a.noise_std:
                    u = u+a.noise_std*noise.standard_normal(u.shape)
                try:
                    world.step(np.clip(np.tanh(u)[gi].astype(np.float64), -1, 1))
                except InvalidPhysics:
                    fell, fell_tick = True, t; break
                if world.first_failure is not None:
                    fell, fell_tick = True, t; break
                markers = torch.tensor(world.view.xpos[world.marker_ids][None])
                _, feats = pose(markers, torch.tensor(world.view.xmat[world.pelvis_id][None]),
                                torch.tensor(world.data.qvel[None, :3]), floor)
                row = min(f0+t+1, end-1)
                _, _, err = imitation_reward(feats.float(), torch.tensor(world.data.qpos[None, 7:]).float(),
                                             table['pose'][row][None], table['joints'][row][None], torch.tensor([False]))
                errs.append(float(err[0]))
                done = t+1
                if err[0] > a.max_error:
                    lost = True
                    lost_at = t+1 if lost_at is None else lost_at
                    if not a.keep_going:
                        break
            # completed: fraction of the clip reached before the first loss (or the fall), as without --keep-going
            rows_out.append(dict(clip=r['clip'], start_fraction=round(frac, 2), ticks=ticks,
                                 completed=round((lost_at or done)/ticks, 3),
                                 fell=fell, lost=lost, mean_marker_error_m=round(float(np.mean(errs)), 4) if errs else None))
            if a.trace:
                rows_out[-1]['trace'] = [dict(vel=v, height=h, joints=j, markers=m, err=round(e, 4)) for (v, h, j, m), e in zip(trace, errs)]
            if a.keep_going:
                final = float(np.mean(errs[-50:])) if errs else None
                rows_out[-1].update(fell_tick=fell_tick, lost_tick=lost_at, ran_ticks=done,
                                    final_error_m=None if final is None else round(final, 4),
                                    max_error_m=round(float(np.max(errs)), 4) if errs else None,
                                    recovered=bool(not fell and final is not None and final < a.max_error))
            if case:
                rows_out[-1].update(condition=case['condition'], case=case['id'])
            print(json.dumps(rows_out[-1]), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for r in rows_out:
        s = summary.setdefault(r.get('condition', r['clip']), dict(starts=0, completed=0, mean_fraction=0.))
        s['starts'] += 1; s['completed'] += r['completed'] >= .999; s['mean_fraction'] += r['completed']
        if 'condition' in r:  # disturbance mode: falls and lost references, the gate's counts
            s['fell'] = s.get('fell', 0)+r['fell']; s['lost'] = s.get('lost', 0)+r['lost']
            if 'recovered' in r:
                s['recovered'] = s.get('recovered', 0)+r['recovered']
    for s in summary.values():
        s['mean_fraction'] = round(s['mean_fraction']/s['starts'], 3)
    (a.out/'report.json').write_text(json.dumps(dict(tracker=a.tracker, bank=a.bank, rows=rows_out, summary=summary), indent=1))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
