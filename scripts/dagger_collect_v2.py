"""Broad multi-pulse & all-angle DAgger collection with BiomechTeacherWorld (v2).

Improvements over scripts/dagger_collect.py:
1. Uses BiomechTeacherWorld (SO(2) heading-adaptive frame, deadbanded bidirectional
   swing-quickening, smoothly bounded capture-point + centroidal momentum offsets).
2. Samples a balanced review-aligned + curriculum multi-pulse distribution:
   calm, sustained wind (20 s), lateral jabs, strong back shoves (up to 105 N),
   and multi-pulse all-angle shoulder/torso impacts ('mixed', 30-180 N, [-pi, pi],
   humerus_r / humerus_l / thoracic1), on training sources 10-39 ONLY.
3. Drops the final 25 ticks (0.5 s) before any fall/chart event so only valid
   stabilizing trajectories enter the dataset.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from human_fly.biomech_teacher import BiomechConfig
from scripts.biomech_teacher_sweep import PRESETS

_W = {}
TRAIN_SOURCES = tuple(range(10, 40))
DROP_BEFORE_FALL = 25


def sample_disturbance(rng: np.random.Generator, horizon: int):
    kind = str(rng.choice(
        ('calm', 'wind', 'lateral', 'back', 'mixed_med', 'mixed_full'),
        p=(0.10, 0.22, 0.18, 0.24, 0.13, 0.13),
    ))
    force = np.zeros((horizon + 100, 3), dtype=np.float64)
    bodies = ['thoracic1'] * len(force)
    if kind == 'wind':
        sigma = float(rng.uniform(3.5, 6.0))
        cap = float(rng.uniform(12.0, 17.0))
        eta = np.zeros(2)
        for t in range(int(rng.integers(15, 50)), horizon):
            eta = np.clip(0.98 * eta + sigma * np.sqrt(1.0 - 0.98**2) * rng.standard_normal(2), -cap, cap)
            force[t, :2] = eta
    elif kind == 'lateral':
        t = int(rng.integers(80, 150))
        while t < horizon - 80:
            dur = int(rng.integers(5, 13))
            sign = -1.0 if rng.integers(2) else 1.0
            mag = float(rng.uniform(25.0, 150.0))
            body = str(rng.choice(('humerus_r', 'humerus_l', 'thoracic1')))
            force[t:t + dur, 1] = sign * mag
            bodies[t:t + dur] = [body] * dur
            t += dur + int(rng.integers(140, 260))
    elif kind == 'back':
        t = int(rng.integers(80, 150))
        while t < horizon - 100:
            dur = int(rng.integers(30, 62))
            mag = float(rng.uniform(35.0, 100.0))
            angle = float(rng.normal(0.0, 0.18))
            body = str(rng.choice(('thoracic1', 'thoracic1', 'humerus_r', 'humerus_l')))
            force[t:t + dur, :2] = mag * np.array([np.cos(angle), np.sin(angle)])
            bodies[t:t + dur] = [body] * dur
            t += dur + int(rng.integers(180, 320))
    elif kind in ('mixed_med', 'mixed_full'):
        scale = 0.70 if kind == 'mixed_med' else 1.0
        t = int(rng.integers(80, 145))
        for _ in range(5):
            if t >= horizon - 60:
                break
            dur = int(rng.integers(5, 41))
            angle = float(rng.uniform(-np.pi, np.pi))
            mag = float(rng.uniform(30.0, 180.0)) * scale
            body = str(rng.choice(('humerus_r', 'humerus_l', 'thoracic1')))
            if t + dur <= len(force):
                force[t:t + dur, :2] = mag * np.array([np.cos(angle), np.sin(angle)])
                bodies[t:t + dur] = [body] * dur
            t += dur + int(rng.integers(100, 201))
    return kind, force, bodies


def init(checkpoint: str, preset_name: str, noise: float, rho: float):
    import torch
    torch.set_num_threads(1)
    from human_fly.biomech_teacher import BiomechTeacherWorld
    from human_fly.sequence_bank import group_mapping
    from scripts.eval_student import load_student

    _W['actor'] = load_student(checkpoint)
    _W['world'] = BiomechTeacherWorld()
    _W['world'].cfg = PRESETS[preset_name]
    _W['noise'], _W['rho'] = noise, rho
    _W['reps'], _ = group_mapping(json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups'])


def run_episode(args):
    import torch
    from human_fly.common_native_review import raw_input
    from human_fly.free_teacher import ScalarChartError
    from human_fly.mocap_learning import InvalidPhysics
    from human_fly.resync_teacher import PhaseEstimator

    index, out, horizon, teacher_fraction = args
    rng = np.random.default_rng(92112800 + index)
    world, actor, reps = _W['world'], _W['actor'], _W['reps']
    gi, sigma, rho = actor.group_index.numpy(), _W['noise'], _W['rho']
    e = rng.standard_normal(138) * sigma
    mode = 'teacher' if rng.random() < teacher_fraction else 'student'
    kind, force, bodies = sample_disturbance(rng, horizon)
    source, start = int(rng.choice(TRAIN_SOURCES)), int(rng.integers(50, 301))
    world.scheduled_force, world.scheduled_bodies = force, bodies
    world.reset(source, index=start, disturbance=None)
    world.estimator = PhaseEstimator(world.base.trajectory.trajectories[world.trajectory], world.base.dt)
    world.phase_log = []

    raws, labels, end = [], [], 'horizon'
    student_hidden = None
    started = time.monotonic()
    for _ in range(horizon):
        raw = raw_input(world)
        try:
            label = np.asarray(world.teacher_action(), dtype=np.float32)
        except ScalarChartError:
            end = 'teacher_chart'
            break
        if mode == 'student':
            with torch.inference_mode():
                cmd_t, student_hidden = actor.step(torch.from_numpy(raw)[None], student_hidden)
                action = cmd_t[0].numpy().astype(np.float64)
        else:
            action = label.astype(np.float64)
        raws.append(raw)
        labels.append(label[reps])
        if sigma:
            action = action + e[gi]
            e = rho * e + np.sqrt(1.0 - rho**2) * sigma * rng.standard_normal(138)
        try:
            world.step(np.clip(action, -1.0, 1.0))
        except InvalidPhysics:
            end = 'invalid'
            break
        if world.first_failure is not None:
            end = 'fall'
            break

    keep = len(raws) - DROP_BEFORE_FALL if end in ('fall', 'invalid', 'teacher_chart') else len(raws)
    keep = max(keep, 0)
    path = Path(out) / f'{index:06d}.npz'
    np.savez(path, raw=np.asarray(raws[:keep], np.float32), label=np.asarray(labels[:keep], np.float32))
    return dict(
        index=index, mode=mode, kind=kind, end=end,
        ticks=len(raws), kept=keep, source=source,
        seconds=round(time.monotonic() - started, 2),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student', required=True)
    p.add_argument('--preset', default='v2_yaw_frame', choices=tuple(PRESETS))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=600)
    p.add_argument('--first', type=int, default=3000)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--horizon', type=int, default=1000)
    p.add_argument('--teacher-fraction', type=float, default=0.35)
    p.add_argument('--noise', type=float, default=0.05)
    p.add_argument('--rho', type=float, default=0.90)
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'config.json').write_text(json.dumps(
        dict(vars(a), out=str(a.out), preset_cfg=vars(PRESETS[a.preset])),
        indent=2,
    ))
    jobs = [
        (i, str(a.out), a.horizon, a.teacher_fraction)
        for i in range(a.first, a.first + a.episodes)
        if not (a.out / f'{i:06d}.npz').exists()
    ]
    log = (a.out / 'episodes.jsonl').open('a')
    started, rows = time.monotonic(), 0
    with mp.get_context('spawn').Pool(
        a.workers, initializer=init, initargs=(a.student, a.preset, a.noise, a.rho)
    ) as pool:
        for k, r in enumerate(pool.imap_unordered(run_episode, jobs), 1):
            rows += r['kept']
            log.write(json.dumps(r) + '\n')
            log.flush()
            if k % 25 == 0 or k == len(jobs):
                print(json.dumps(dict(done=k, of=len(jobs), rows=rows, wall=round(time.monotonic() - started, 1))), flush=True)
    print(json.dumps(dict(finished=len(jobs), rows=rows, wall=round(time.monotonic() - started, 1))), flush=True)


if __name__ == '__main__':
    main()
