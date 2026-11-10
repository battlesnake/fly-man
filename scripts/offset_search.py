"""Rescue search in the balance teacher's low-dimensional offset space.

The muscle-space search (scripts/recovery_search.py) finds rescues that are
knife-edge open-loop luck (about 70% fail under small jitter). Here a rescue is
instead a short teacher takeover: from the student's own state shortly before a
fall, the k=0.6 balance teacher drives for one window (default 1 s) with an extra
time-varying foot-placement offset (forward, lateral; piecewise linear over 5
knots, 10 numbers), then the fly-graph student resumes. A rescue counts only if
the student itself then survives past the nominal fall. The offset programme is
searched by a small cross-entropy method, starting with the plain takeover
(offset zero). Labels are the teacher's coordinated actions in the window, so
every label is a closed-loop feedback action handing back to a state the
student can handle.

Same output format as dagger_collect / recovery_search (raw, label 138 groups,
tick, force per row); episodes.jsonl records search and jitter-probe statistics.
Training sources 10-39 only.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

_W = {}


def init(checkpoint, options):
    import torch
    torch.set_num_threads(1)
    from human_fly.common_native_review import Mechanics
    from human_fly.sequence_bank import group_mapping
    from scripts import recovery_search as rs
    from scripts.balance_teacher_sweep import make_world
    from scripts.eval_student import load_student
    world = make_world()
    world.gains = tuple(options['gains'])+(0.,)*(4-len(options['gains']))
    actor = load_student(checkpoint)
    rs._W.update(actor=actor, world=world, mech=Mechanics(world), group_index=actor.group_index.numpy(), o=options)
    _W['rs'], _W['o'] = rs, options
    _W['reps'], _ = group_mapping(json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups'])


def offsets(theta, window):
    knots = np.asarray(theta).reshape(-1, 2)
    at = np.linspace(0, window-1, len(knots))
    k = np.arange(window)
    return np.stack([np.interp(k, at, knots[:, 0]), np.interp(k, at, knots[:, 1])], 1)


def teacher_window(world, theta, window, record=False):
    """Balance teacher drives `window` ticks with the offset programme. Returns
    (fell, reward, raws, labels)."""
    from human_fly.common_native_review import raw_input
    from human_fly.free_teacher import ScalarChartError
    from human_fly.mocap_learning import InvalidPhysics
    from human_fly.resync_teacher import PhaseEstimator
    from scripts.ppo_finetune import reward
    rs, reps = _W['rs'], _W['reps']
    world.estimator = PhaseEstimator(world.base.trajectory.trajectories[world.trajectory], world.base.dt)
    world.phase_log = []
    program = offsets(theta, window)
    raws, labels, total = [], [], 0.
    try:
        for k in range(window):
            world.extra = program[k]
            raw = raw_input(world)
            try:
                action = np.asarray(world.teacher_action(), dtype=np.float64)
            except ScalarChartError:
                return True, total-10., raws, labels
            if record:
                raws.append(raw); labels.append(action[reps].astype(np.float32))
            try:
                _, info = world.step(np.clip(action, -1, 1))
            except InvalidPhysics:
                return True, total-10., raws, labels
            fell = world.first_failure is not None
            total += reward(rs._W['mech'].sample(world), info['control'], fell)
            if fell:
                return True, total, raws, labels
    finally:
        world.extra = np.zeros(2)
    return False, total, raws, labels


def attempt(world, snap, theta, until, window):
    rs = _W['rs']
    rs.restore(world, snap)
    fell, r, _, _ = teacher_window(world, theta, window)
    if fell:
        return False, r, rs.tick_of(world)
    fell, _, r2, _, _ = rs.run(world, until)
    return not fell, r+r2, rs.tick_of(world)


def episode(args):
    from scripts.ppo_finetune import episode_spec, TRAIN_SOURCES
    index, out = args
    rs, o = _W['rs'], _W['o']
    world = rs._W['world']
    rng = np.random.default_rng(93109000+index)
    horizon, window = o['horizon'], o['window']
    kind, force, bodies = episode_spec(rng, o['difficulty'], horizon)
    source, start = int(rng.choice(TRAIN_SOURCES)), int(rng.integers(50, 301))
    world.scheduled_force, world.scheduled_bodies = force, bodies
    world.reset(source, index=start, disturbance=None)
    active = np.abs(force[:, :2]).sum(1) > 0
    onsets = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    started = time.monotonic()
    raws, labels, row_ticks, events, history, end = [], [], [], [], {}, 'horizon'
    while rs.tick_of(world) < horizon:
        fell = False
        while rs.tick_of(world) < horizon:
            history[rs.tick_of(world)] = rs.snapshot(world)
            for old in [t for t in history if t < rs.tick_of(world)-o['keep_ticks']]:
                del history[old]
            fell, *_ = rs.run(world, rs.tick_of(world)+1)
            if fell:
                break
        if not fell:
            break
        fall_tick = rs.tick_of(world)
        prior = onsets[onsets <= fall_tick]
        onset = int(prior[-1]) if len(prior) else 0
        rescued, tried = None, set()
        for back in o['branch_back']:
            b = max(fall_tick-back, onset)
            if b in tried or b not in history or fall_tick-b < o['min_lead']:
                continue
            tried.add(b)
            until = min(horizon, max(b+o['branch_ticks'], fall_tick+o['beyond']))
            mean, sigma, best, tries, scored = np.zeros(10), o['sigma'], None, 0, []
            for it in range(o['iterations']):
                batch = [mean] if it == 0 else []
                batch += [mean+sigma*rng.standard_normal(10) for _ in range(o['samples']-len(batch))]
                scored = []
                for theta in batch:
                    ok, r, reached = attempt(world, history[b], theta, until, window)
                    tries += 1
                    scored.append((reached-b+1e-3*r, ok, r, theta))
                    if ok and (best is None or r > best[0]):
                        best = (r, theta)
                if best is not None:
                    break
                scored.sort(key=lambda z: -z[0])
                mean, sigma = np.mean([z[3] for z in scored[:o['elite']]], 0), sigma*o['shrink']
            event = dict(fall_tick=fall_tick, back=back, branch=b, onset=onset, success=best is not None,
                         tries=tries, takeover_only=bool(best is not None and not np.any(best[1])))
            if best is not None and o['probe']:
                kept = sum(attempt(world, history[b], best[1]+o['probe_sigma']*rng.standard_normal(10), until, window)[0]
                           for _ in range(o['probe']))
                event['probe_survived'] = int(kept)
            events.append(event)
            if best is not None:
                rescued = (b, best[1])
                break
        if rescued is None:
            end = 'unrescued'
            break
        b, theta = rescued
        rs.restore(world, history[b])
        fell, _, xs, ys = teacher_window(world, theta, window, record=True)
        if fell:
            end = 'replay_mismatch'
            break
        raws += xs; labels += ys; row_ticks += list(range(b, b+len(xs)))
        history = {t: s for t, s in history.items() if t <= b}
        if len(events) >= o['max_rescues']:
            end = 'max_rescues'
            break
    row_ticks = np.asarray(row_ticks, np.int32)
    np.savez(Path(out)/f'{index:06d}.npz', raw=np.asarray(raws, np.float32).reshape(-1, 2304),
             label=np.asarray(labels, np.float32).reshape(-1, 138), tick=row_ticks,
             force=force[row_ticks].astype(np.float32).reshape(-1, 3))
    return dict(index=index, kind=str(kind), source=source, end=end, ticks=rs.tick_of(world), rows=len(raws),
                events=events, seconds=time.monotonic()-started)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--episodes', type=int, required=True)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--horizon', type=int, default=750)
    p.add_argument('--difficulty', type=float, default=1.)
    p.add_argument('--gains', default='0.6:0.6')
    p.add_argument('--window', type=int, default=50, help='teacher takeover (label) window, ticks')
    p.add_argument('--branch-back', default='100,60,175', help='ticks before the fall to branch, in order')
    p.add_argument('--branch-ticks', type=int, default=200)
    p.add_argument('--beyond', type=int, default=100)
    p.add_argument('--min-lead', type=int, default=15)
    p.add_argument('--samples', type=int, default=12, help='offset programmes per iteration')
    p.add_argument('--iterations', type=int, default=3)
    p.add_argument('--elite', type=int, default=3)
    p.add_argument('--sigma', type=float, default=.15, help='initial knot sigma, m')
    p.add_argument('--shrink', type=float, default=.6)
    p.add_argument('--probe', type=int, default=0)
    p.add_argument('--probe-sigma', type=float, default=.05)
    p.add_argument('--max-rescues', type=int, default=12)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    o = dict(horizon=a.horizon, difficulty=a.difficulty, gains=[float(x) for x in a.gains.split(':')], window=a.window,
             branch_back=[int(x) for x in a.branch_back.split(',')], branch_ticks=a.branch_ticks, beyond=a.beyond,
             min_lead=a.min_lead, samples=a.samples, iterations=a.iterations, elite=a.elite, sigma=a.sigma,
             shrink=a.shrink, probe=a.probe, probe_sigma=a.probe_sigma, max_rescues=a.max_rescues)
    o['keep_ticks'] = max(o['branch_back'])+5
    (a.out/'config.json').write_text(json.dumps(dict(vars(a), out=str(a.out), options=o), indent=1))
    jobs = [(i, str(a.out)) for i in range(a.first, a.first+a.episodes) if not (a.out/f'{i:06d}.npz').exists()]
    started, rows = time.monotonic(), 0
    with mp.get_context('spawn').Pool(a.workers, initializer=init, initargs=(a.student, o)) as pool, \
            (a.out/'episodes.jsonl').open('a') as log:
        for k, r in enumerate(pool.imap_unordered(episode, jobs)):
            rows += r['rows']
            log.write(json.dumps(r)+'\n'); log.flush()
            print(json.dumps(dict(done=k+1, of=len(jobs), rows=rows, end=r['end'], kind=r['kind'],
                                  rescues=sum(e['success'] for e in r['events']), wall=round(time.monotonic()-started))),
                  flush=True)
    print(json.dumps(dict(finished=len(jobs), rows=rows, wall=time.monotonic()-started)), flush=True)


if __name__ == '__main__':
    main()
