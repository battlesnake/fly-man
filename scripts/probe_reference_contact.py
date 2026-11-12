"""Ground-contact consistency of a clip bank's reference poses (12 Nov diagnostic).

For every frame: if the posed body touches the floor, the deepest contact penetration;
otherwise how far the root must drop for first contact (float height, 12-step bisection).
Writes per-clip: floating fraction (>5 mm), median/max float, deepest penetration.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank', default='/home/mark/tmp/human-fly/claude/clip-bank/bank.npz')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    import mujoco
    from human_fly.common_native_review import ReviewWorld
    z = np.load(a.bank)
    model = ReviewWorld().model
    data = mujoco.MjData(model)
    out = {}
    for r in json.loads(str(z['ranges'])):
        gaps = []
        for f in range(r['start'], r['end']):
            q = z['qpos'][f].copy()
            data.qpos[:] = q; mujoco.mj_forward(model, data)
            if data.ncon > 0:
                gaps.append(min(c.dist for c in data.contact[:data.ncon])); continue
            lo, hi = 0., .3
            for _ in range(12):
                mid = (lo+hi)/2; data.qpos[:] = q; data.qpos[2] -= mid; mujoco.mj_forward(model, data)
                lo, hi = (lo, mid) if data.ncon > 0 else (mid, hi)
            gaps.append(hi)
        g = np.array(gaps); fl = g > .005
        out[r['clip']] = dict(frames=len(g), floating=round(float(fl.mean()), 3),
                              float_p50_mm=round(float(np.median(g[fl])*1e3), 1) if fl.any() else 0.,
                              float_max_mm=round(float(g.max()*1e3), 1), deepest_penetration_mm=round(float(-g.min()*1e3), 1))
        print(r['clip'], out[r['clip']], flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'report.json').write_text(json.dumps(dict(bank=a.bank, clips=out), indent=1))


if __name__ == '__main__':
    main()
