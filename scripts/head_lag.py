"""Does the head lag unwanted (pushed) motion in the simulator?

From recorded teacher/student rollouts (traces.npz with model_markers, com,
force), take every push onset (force switching on), project horizontal
velocities of pelvis, sternum, head and centre of mass onto the push direction,
and report their change from the 100 ms pre-push mean at fixed delays. In humans
the head stays nearly still in space at first (inertia plus neck reflexes) while
the pushed trunk moves; the head then catches up.
"""
import argparse
import glob
import json

import numpy as np

DT = .02
DELAYS = (2, 5, 10, 20, 30)  # ticks: 40, 100, 200, 400, 600 ms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders', nargs='+', help='case folders or globs containing traces.npz')
    a = p.parse_args()
    paths = sorted({f for g in a.folders for f in glob.glob(g)})
    rows = {k: [] for k in ('pelvis', 'sternum', 'head', 'com')}
    count = 0
    for folder in paths:
        try:
            z = np.load(folder+'/traces.npz')
        except FileNotFoundError:
            continue
        names = list(z['marker_names'])
        pos = {k: z['model_markers'][:, names.index('head_neck' if k == 'head' else k), :2] for k in ('pelvis', 'sternum', 'head')}
        pos['com'] = z['com'][:, :2]
        force = z['force'][:, :2]
        on = np.linalg.norm(force, axis=1) > 1e-6
        onsets = np.flatnonzero(on & ~np.r_[False, on[:-1]])
        vel = {k: np.diff(v, axis=0)/DT for k, v in pos.items()}  # vel[t] ~ between frames t, t+1
        n = len(vel['com'])
        for t in onsets:
            if t < 5 or t+max(DELAYS) >= n:
                continue
            direction = force[t]/np.linalg.norm(force[t])
            count += 1
            for k in rows:
                v = vel[k]@direction
                base = v[t-5:t].mean()
                rows[k].append([v[t+d]-base for d in DELAYS])
    out = dict(pushes=count, delays_ms=[d*20 for d in DELAYS])
    for k, r in rows.items():
        r = np.asarray(r)
        out[k] = dict(mean=np.round(r.mean(0), 3).tolist(), median=np.round(np.median(r, 0), 3).tolist())
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
