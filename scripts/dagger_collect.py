"""Student-state data aggregation with the phase-resynchronised teacher as labeller.

Episodes start from training sources 10-39 with random disturbances (same
generator as ppo_finetune). In 'student' episodes the current student acts and
the resync teacher labels every visited state; in 'teacher' episodes the resync
teacher acts (covering its own recovery trajectories). Rows in the last 0.3 s
before a fall are dropped (no recoverable label). Output: one npz per episode
with raw 2304 inputs and 138 teacher group labels.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

_W = {}
DROP_BEFORE_FALL = 15


def init(checkpoint, difficulty, gains=None, noise=0., rho=.9):
    import torch
    torch.set_num_threads(1)
    from human_fly.sequence_bank import group_mapping
    from scripts.eval_student import load_student
    _W['actor'] = load_student(checkpoint)
    if gains is None:
        from human_fly.resync_teacher import ResyncTeacherWorld
        _W['world'] = ResyncTeacherWorld()
    else:
        from scripts.balance_teacher_sweep import make_world
        _W['world'] = make_world()
        _W['world'].gains = tuple(gains)+(0.,)*(3-len(gains))
    _W['noise'], _W['rho'] = noise, rho
    _W['reps'], _ = group_mapping(json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups'])
    _W['difficulty'] = difficulty


def episode(args):
    import torch
    from human_fly.common_native_review import raw_input
    from human_fly.free_teacher import ScalarChartError
    from human_fly.mocap_learning import InvalidPhysics
    from human_fly.resync_teacher import PhaseEstimator
    from scripts.ppo_finetune import episode_spec, TRAIN_SOURCES
    index, out, horizon, teacher_fraction = args
    rng = np.random.default_rng(91109000+index)
    world, actor, reps = _W['world'], _W['actor'], _W['reps']
    gi, sigma, rho = actor.group_index.numpy(), _W['noise'], _W['rho']
    e = rng.standard_normal(138)*sigma
    mode = 'teacher' if rng.random() < teacher_fraction else 'student'
    kind, force, bodies = episode_spec(rng, _W['difficulty'], horizon)
    source, start = int(rng.choice(TRAIN_SOURCES)), int(rng.integers(50, 301))
    world.scheduled_force, world.scheduled_bodies = force, bodies
    world.reset(source, index=start, disturbance=None)
    world.estimator = PhaseEstimator(world.base.trajectory.trajectories[world.trajectory], world.base.dt)
    world.phase_log = []
    raws, labels, end = [], [], 'horizon'
    started = time.monotonic()
    for tick in range(horizon):
        raw = raw_input(world)
        try:
            label = np.asarray(world.teacher_action(), dtype=np.float32)
        except ScalarChartError:
            end = 'teacher_chart'
            break
        if mode == 'student':
            with torch.inference_mode():
                action = actor.step(torch.from_numpy(raw)[None])[0][0].numpy().astype(np.float64)
        else:
            action = label.astype(np.float64)
        raws.append(raw); labels.append(label[reps])
        if sigma:
            # DART-style motor noise on the executed command; the label stays the
            # clean expert action, so the student learns to correct its own wobble.
            action = action+e[gi]
            e = rho*e+np.sqrt(1-rho**2)*sigma*rng.standard_normal(138)
        try:
            world.step(np.clip(action, -1, 1))
        except InvalidPhysics:
            end = 'invalid'
            break
        if world.first_failure is not None:
            end = 'fall'
            break
    keep = len(raws)-DROP_BEFORE_FALL if end in ('fall', 'invalid') else len(raws)
    keep = max(keep, 0)
    path = Path(out)/f'{index:06d}.npz'
    np.savez(path, raw=np.asarray(raws[:keep], np.float32), label=np.asarray(labels[:keep], np.float32))
    return dict(index=index, mode=mode, kind=kind, end=end, ticks=len(raws), kept=keep, source=source,
                seconds=time.monotonic()-started)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--episodes', type=int, required=True)
    p.add_argument('--first', type=int, default=0, help='episode index offset (seeds)')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--horizon', type=int, default=750)
    p.add_argument('--teacher-fraction', type=float, default=.2)
    p.add_argument('--difficulty', type=float, default=.7)
    p.add_argument('--gains', default=None, help='balance teacher k_forward:k_lateral[:k_time]; default plain resync')
    p.add_argument('--noise', type=float, default=0., help='OU motor noise sigma per group on executed actions')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"config.json").write_text(json.dumps(dict(vars(a), out=str(a.out)), indent=1))
    jobs = [(i, str(a.out), a.horizon, a.teacher_fraction) for i in range(a.first, a.first+a.episodes)
            if not (a.out/f'{i:06d}.npz').exists()]
    log = (a.out/'episodes.jsonl').open('a')
    started, rows = time.monotonic(), 0
    with mp.get_context('spawn').Pool(a.workers, initializer=init, initargs=(a.student, a.difficulty,
                         None if a.gains is None else [float(x) for x in a.gains.split(':')], a.noise)) as pool:
        for k, r in enumerate(pool.imap_unordered(episode, jobs)):
            rows += r['kept']
            log.write(json.dumps(r)+'\n'); log.flush()
            if k % 20 == 0:
                print(json.dumps(dict(done=k+1, of=len(jobs), rows=rows, wall=round(time.monotonic()-started))), flush=True)
    print(json.dumps(dict(finished=len(jobs), rows=rows, wall=time.monotonic()-started)), flush=True)


if __name__ == '__main__':
    main()
