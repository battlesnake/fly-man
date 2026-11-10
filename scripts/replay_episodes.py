"""Deterministic replay of recovery-search training episodes (same seeds, same
disturbances, no noise) with a given student: did fine-tuning fix the falls it
was trained on? Prints per-kind fall counts and mean survival ticks."""
import argparse
import collections
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

_W = {}


def init(checkpoint):
    import torch
    torch.set_num_threads(1)
    from scripts import recovery_search as rs
    rs.init(checkpoint, {})
    _W['rs'] = rs


def replay(args):
    from scripts.ppo_finetune import episode_spec, TRAIN_SOURCES
    index, seed0, difficulty, horizon = args
    rs = _W['rs']; world = rs._W['world']
    rng = np.random.default_rng(seed0+index)
    kind, force, bodies = episode_spec(rng, difficulty, horizon)
    source, start = int(rng.choice(TRAIN_SOURCES)), int(rng.integers(50, 301))
    world.scheduled_force, world.scheduled_bodies = force, bodies
    world.reset(source, index=start, disturbance=None)
    fell, *_ = rs.run(world, horizon)
    return dict(index=index, kind=str(kind), fell=bool(fell), ticks=rs.tick_of(world))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student', required=True)
    p.add_argument('--episodes', type=Path, required=True, help='recovery_search output folder')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--seed0', type=int, default=92109000, help='recovery_search 92109000, offset_search 93109000')
    a = p.parse_args()
    cfg = json.loads((a.episodes/'config.json').read_text())['options']
    idx = sorted(json.loads(l)['index'] for l in (a.episodes/'episodes.jsonl').open())
    jobs = [(i, a.seed0, cfg['difficulty'], cfg['horizon']) for i in idx]
    with mp.get_context('spawn').Pool(a.workers, initializer=init, initargs=(a.student,)) as pool:
        rows = list(pool.imap_unordered(replay, jobs))
    summary = collections.defaultdict(lambda: dict(n=0, falls=0, ticks=0))
    for r in rows:
        s = summary[r['kind']]; s['n'] += 1; s['falls'] += r['fell']; s['ticks'] += r['ticks']
    out = {k: dict(n=v['n'], falls=v['falls'], mean_seconds=.02*v['ticks']/v['n']) for k, v in sorted(summary.items())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(student=a.student, summary=out, rows=sorted(rows, key=lambda r: r['index'])), indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
