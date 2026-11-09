"""Recovery search: physics-verified recovery labels for the student's own falls.

For each training episode (sources 10-39, random disturbances from
ppo_finetune.episode_spec) the deterministic student runs until it falls. From
branch points shortly before the fall the exact native simulator is restored and
perturbed continuations are tried: temporally correlated Gaussian noise in the
student's pre-tanh 138-group command for a window W, then the deterministic
student until the branch ends. Branch points are clamped to the latest
push onset (no labels from before a push the student cannot foresee). If none survives, a cross-entropy step recentres
the noise on the longest-surviving samples and retries. Surviving branches are
kept, and the best
(highest summed reward) becomes the new nominal trajectory; the search then
continues from the end of its noise window, so one episode can contribute a
recovery at every disturbance. Labels are the commands actually applied
(tanh(u) per group) on the kept noise windows: actions the real physics showed
lead to recovery, with no teacher involved.

Output: one npz per episode (raw 2304 inputs, label 138 groups) in the
dagger_collect format, so `train_bc.py --extra` consumes it directly, plus
episodes.jsonl with per-episode search statistics.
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
    from human_fly.common_native_review import ReviewWorld, Mechanics
    from scripts.eval_student import load_student
    _W['actor'] = load_student(checkpoint)
    _W['world'] = ReviewWorld()
    _W['mech'] = Mechanics(_W['world'])
    _W['group_index'] = _W['actor'].group_index.numpy()
    _W['o'] = options


def snapshot(world):
    from human_fly.teacher_distillation import state
    return dict(state=state(world.model, world.data), measurement=world.measurement,
                rollout_start=world.rollout_start, low_since=world.monitor.low_since,
                first=world.monitor.first, first_failure=world.first_failure)


def restore(world, snap):
    import copy
    import mujoco
    mujoco.mj_resetData(world.model, world.data)
    mujoco.mj_setState(world.model, world.data, snap['state'], mujoco.mjtState.mjSTATE_INTEGRATION)
    world.measurement = copy.deepcopy(snap['measurement'])
    world.rollout_start = snap['rollout_start']
    world.refresh()
    world.monitor.low_since, world.monitor.first = snap['low_since'], snap['first']
    world.first_failure = snap['first_failure']


def tick_of(world):
    return round((world.data.time-world.rollout_start)/.02)


def run(world, until, noise=None, record=False):
    """Advance to absolute tick `until` or a fall. noise[k] is added to the
    pre-tanh command for the first len(noise) ticks. Returns (fell, invalid,
    reward_sum, raws, labels)."""
    import torch
    from human_fly.common_native_review import raw_input
    from human_fly.mocap_learning import InvalidPhysics
    from scripts.ppo_finetune import pre_tanh, reward
    actor, gi, mech = _W['actor'], _W['group_index'], _W['mech']
    raws, labels, total, k = [], [], 0., 0
    while tick_of(world) < until:
        raw = raw_input(world)
        with torch.inference_mode():
            u = pre_tanh(actor, torch.from_numpy(raw)[None])[0].numpy()
        if noise is not None and k < len(noise):
            u = u+noise[k]
        g = np.tanh(u)
        if record:
            raws.append(raw); labels.append(g.astype(np.float32))
        try:
            _, info = world.step(np.clip(g[gi].astype(np.float64), -1, 1))
        except InvalidPhysics:
            return True, True, total-10., raws, labels
        fell = world.first_failure is not None
        total += reward(mech.sample(world), info['control'], fell)
        k += 1
        if fell:
            return True, False, total, raws, labels
    return False, False, total, raws, labels


def correlated_noise(rng, n, sigma, rho):
    out = np.zeros((n, 138))
    e = rng.standard_normal(138)*sigma
    for k in range(n):
        out[k] = e
        e = rho*e+np.sqrt(1-rho**2)*sigma*rng.standard_normal(138)
    return out


def episode(args):
    from scripts.ppo_finetune import episode_spec, TRAIN_SOURCES
    index, out = args
    o, world = _W['o'], _W['world']
    rng = np.random.default_rng(92109000+index)
    horizon = o['horizon']
    kind, force, bodies = episode_spec(rng, o['difficulty'], horizon)
    source, start = int(rng.choice(TRAIN_SOURCES)), int(rng.integers(50, 301))
    world.scheduled_force, world.scheduled_bodies = force, bodies
    world.reset(source, index=start, disturbance=None)
    started = time.monotonic()
    raws, labels, row_ticks, events = [], [], [], []
    active = np.abs(force[:, :2]).sum(1) > 0
    onsets = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    # Ring of recent snapshots on the nominal path (one per tick).
    history = {}
    end = 'horizon'
    while tick_of(world) < horizon:
        # Nominal deterministic rollout with per-tick snapshots.
        fell = False
        while tick_of(world) < horizon:
            history[tick_of(world)] = snapshot(world)
            for old in [t for t in history if t < tick_of(world)-o['keep_ticks']]:
                del history[old]
            fell, invalid, *_ = run(world, tick_of(world)+1)
            if fell:
                break
        if not fell:
            break
        fall_tick = tick_of(world)
        rescued = None
        # Never branch before the latest push onset: the student cannot see a
        # push coming, so pre-push labels would only perturb calm walking.
        prior = onsets[onsets <= fall_tick]
        onset = int(prior[-1]) if len(prior) else 0
        tried = set()
        for back in o['branch_back']:
            b = max(fall_tick-back, onset)
            if b in tried or b not in history or fall_tick-b < o['min_lead']:
                continue
            tried.add(b)
            until = min(horizon, max(b+o['branch_ticks'], fall_tick+o['beyond']))
            mean, sigma, best, tries = np.zeros((o['window'], 138)), o['sigma'], None, 0
            for it in range(o['iterations']):
                scored = []
                for k in range(o['branches']):
                    restore(world, history[b])
                    noise = mean+correlated_noise(rng, o['window'], sigma, o['rho'])
                    f, inv, r, xs, ys = run(world, until, noise=noise)
                    survived = tick_of(world)-b
                    scored.append((survived+1e-3*r, not f, r, noise))
                    tries += 1
                    if not f and (best is None or r > best[0]):
                        best = (r, noise)
                if best is not None:
                    break
                scored.sort(key=lambda z: -z[0])
                elite = [z[3] for z in scored[:o['elite']]]
                mean, sigma = np.mean(elite, 0), sigma*o['shrink']
            events.append(dict(fall_tick=fall_tick, back=back, branch=b, onset=onset, success=best is not None, tries=tries,
                               best_survived=int(max(z[0] for z in scored))))
            if best is not None:
                rescued = (b, best)
                break
        if rescued is None:
            end = 'unrescued'
            break
        b, (r, noise) = rescued
        if o['probe']:
            # Robustness of the rescue to small extra noise: knife-edge luck or a basin?
            until = min(horizon, max(b+o['branch_ticks'], events[-1]['fall_tick']+o['beyond']))
            kept = 0
            for _ in range(o['probe']):
                restore(world, history[b])
                f, *_ = run(world, until, noise=noise+correlated_noise(rng, o['window'], o['probe_sigma'], o['rho']))
                kept += not f
            events[-1]['probe_survived'] = kept
            restore(world, history[b])
            f, *_ = run(world, until)
            events[-1]['nominal_from_branch_fell'] = bool(f)
        restore(world, history[b])
        f, inv, r2, xs, ys = run(world, b+o['window'], noise=noise, record=True)
        if f:  # should not happen: same state and noise as the kept branch
            end = 'replay_mismatch'
            break
        raws += xs; labels += ys; row_ticks += list(range(b, b+len(xs)))
        history = {t: s for t, s in history.items() if t <= b}
        if len(events) >= o['max_rescues']:
            end = 'max_rescues'
            break
    path = Path(out)/f'{index:06d}.npz'
    row_ticks = np.asarray(row_ticks, np.int32)
    np.savez(path, raw=np.asarray(raws, np.float32).reshape(-1, 2304), label=np.asarray(labels, np.float32).reshape(-1, 138),
             tick=row_ticks, force=force[row_ticks].astype(np.float32).reshape(-1, 3))
    return dict(index=index, kind=str(kind), source=source, end=end, ticks=tick_of(world), rows=len(raws),
                events=events, seconds=time.monotonic()-started)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--episodes', type=int, required=True)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--horizon', type=int, default=750)
    p.add_argument('--difficulty', type=float, default=.7)
    p.add_argument('--branches', type=int, default=16, help='samples per iteration')
    p.add_argument('--branch-back', default='100,175,50,250', help='ticks before the fall to branch, tried in order')
    p.add_argument('--branch-ticks', type=int, default=200, help='branch length incl. noise window')
    p.add_argument('--beyond', type=int, default=100, help='a branch must also survive this far past the nominal fall')
    p.add_argument('--probe', type=int, default=0, help='jittered re-runs of each rescue (diagnostic)')
    p.add_argument('--probe-sigma', type=float, default=.1)
    p.add_argument('--min-lead', type=int, default=15, help='skip branch points closer than this to the fall')
    p.add_argument('--window', type=int, default=50, help='noise (label) window in ticks')
    p.add_argument('--iterations', type=int, default=3, help='cross-entropy iterations per branch point')
    p.add_argument('--elite', type=int, default=4)
    p.add_argument('--shrink', type=float, default=.7)
    p.add_argument('--sigma', type=float, default=.3)
    p.add_argument('--rho', type=float, default=.9)
    p.add_argument('--max-rescues', type=int, default=12)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    options = dict(horizon=a.horizon, difficulty=a.difficulty, branches=a.branches, beyond=a.beyond,
                   iterations=a.iterations, elite=a.elite, shrink=a.shrink, min_lead=a.min_lead, probe=a.probe, probe_sigma=a.probe_sigma,
                   branch_back=[int(x) for x in a.branch_back.split(',')], branch_ticks=a.branch_ticks,
                   window=a.window, sigma=a.sigma, rho=a.rho, max_rescues=a.max_rescues)
    options['keep_ticks'] = max(options['branch_back'])+5
    (a.out/'config.json').write_text(json.dumps(dict(vars(a), out=str(a.out), options=options), indent=1))
    jobs = [(i, str(a.out)) for i in range(a.first, a.first+a.episodes) if not (a.out/f'{i:06d}.npz').exists()]
    log = (a.out/'episodes.jsonl').open('a')
    started, rows = time.monotonic(), 0
    with mp.get_context('spawn').Pool(a.workers, initializer=init, initargs=(a.student, options)) as pool:
        for k, r in enumerate(pool.imap_unordered(episode, jobs)):
            rows += r['rows']
            log.write(json.dumps(r)+'\n'); log.flush()
            print(json.dumps(dict(done=k+1, of=len(jobs), rows=rows, end=r['end'], kind=r['kind'],
                                  rescues=sum(e['success'] for e in r['events']), wall=round(time.monotonic()-started))),
                  flush=True)
    print(json.dumps(dict(finished=len(jobs), rows=rows, wall=time.monotonic()-started)), flush=True)


if __name__ == '__main__':
    main()
