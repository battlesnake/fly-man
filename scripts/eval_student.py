"""Lean parallel native evaluation of a CommonStudent checkpoint on the fixed
500-case development matrix (or a per-condition subset). Unassisted; reuses the
unchanged ReviewWorld/record_case recorder so metrics match earlier campaigns.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

CASES = Path('artifacts/verification/common-native-review-20261106/cases.json')
_W = {}


def load_student(path, obs_clamp=10.):
    import torch
    from scipy import sparse
    from human_fly.common_students import CommonStudent
    from human_fly.connectome import PROCESSED
    saved = torch.load(path, map_location='cpu', weights_only=False)
    learner = saved.get('learner', saved)
    config = dict(learner['config'])
    config.pop('version')
    config.pop('wiring_sha256', None)
    config['graph_arithmetic'] = 'sparse'
    sd = learner['state_dict']
    matrix = sparse.load_npz(PROCESSED/'incoming_l2.npz') if config['kind'] == 'graph' else None
    mean = sd['mean'].numpy()
    variance = (sd['scale'].numpy()**2)  # clamp_min(1e-4) is idempotent on scale**2
    actor = CommonStudent(mean=mean, variance=variance, matrix=matrix, **config)
    actor.load_state_dict(sd)
    actor.obs_clamp = float(obs_clamp)
    actor.eval()
    return actor


TEACHERS = {'clock': None, 'hard': dict(mode='hard'), 'pll': dict(mode='pll'),
            'hard-noanchor': dict(mode='hard')}


def init(checkpoint, obs_clamp=10.):
    import torch
    torch.set_num_threads(1)
    if checkpoint.startswith('teacher:'):
        variant = checkpoint.split(':', 1)[1]
        if variant == 'balance':
            # Capture-point balance teacher, gains fixed from training-source sweeps.
            from scripts.balance_teacher_sweep import make_world
            _W['actor'] = None
            _W['world'] = make_world()
            _W['world'].gains = (.6, .6, 0., 0.)
            return
        if variant == 'clock':
            from human_fly.common_teacher_review import TeacherReviewWorld as World
        else:
            from human_fly.resync_teacher import ResyncTeacherWorld
            class World(ResyncTeacherWorld):
                estimator_options = TEACHERS[variant]
                anchor_position = not variant.endswith('noanchor')
        _W['actor'] = None
        _W['world'] = World()
        return
    from human_fly.common_native_review import ReviewWorld
    _W['actor'] = load_student(checkpoint, obs_clamp)
    _W['world'] = ReviewWorld()


def run(args):
    case, folder = args
    started = time.monotonic()
    if _W['actor'] is None:
        from human_fly.common_teacher_review import record_teacher_case
        result = record_teacher_case(_W['world'], case, folder)
        log = getattr(_W['world'], 'phase_log', None)
        if log:
            np.save(Path(folder)/'phase_log.npy', np.asarray(log))
    else:
        from human_fly.common_native_review import record_case
        result = record_case(_W['world'], _W['actor'], case, folder)
    o = result['outcome']
    return dict(id=case['id'], condition=case['condition'], outcome=o, invalid=result['invalid'],
                progress=result['forward_progress_m'], lateral=result['lateral_displacement_m'],
                vel_err=result['mean_com_velocity_error_m_s'], seconds=time.monotonic()-started)


def summarize(rows):
    out = {}
    for c in sorted({r['condition'] for r in rows}):
        rs = [r for r in rows if r['condition'] == c]
        t = np.array([r['outcome']['time'] for r in rs])
        surv = sum(not r['outcome']['event'] for r in rs)
        out[c] = dict(n=len(rs), mean_time=float(t.mean()), median_time=float(np.median(t)),
                      survivors=int(surv), invalid=sum(r['invalid'] is not None for r in rs),
                      mean_progress=float(np.mean([r['progress'] for r in rs])))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--conditions', default='calm,wind,lateral,back,mixed')
    p.add_argument('--per-condition', type=int, default=100)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--obs-clamp', type=float, default=10., help='clip of the normalised physical inputs (trained at 10)')
    p.add_argument('--train-mirrors', type=int, default=0,
                   help='instead: the first N pairs per condition moved to training sources (source_seed - 30), '
                        'as in balance_teacher_sweep and warp_eval')
    a = p.parse_args()
    matrix = json.loads(CASES.read_text())['cases']
    wanted = a.conditions.split(',')
    if a.train_mirrors:
        from scripts.warp_eval import mirror_cases
        cases = mirror_cases(wanted, a.train_mirrors)
    else:
        # Pairs are ordered by source family (10 per source): stratify across all 10 sources.
        cases = [c for c in matrix if c['condition'] in wanted and c['pair'] % 10 < max(1, a.per_condition // 10)]
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(c, a.out/'cases'/c['id']) for c in cases if not (a.out/'cases'/c['id']/'metrics.json').exists()]
    rows = []
    started = time.monotonic()
    with mp.get_context('spawn').Pool(a.workers, initializer=init, initargs=(a.checkpoint, a.obs_clamp)) as pool:
        for r in pool.imap_unordered(run, jobs):
            rows.append(r)
            print(json.dumps(dict(done=len(rows), of=len(jobs), id=r['id'], t=r['outcome']['time'],
                                  wall=round(time.monotonic()-started, 1))), flush=True)
    for c in cases:
        m = a.out/'cases'/c['id']/'metrics.json'
        if c['id'] not in {r['id'] for r in rows} and m.exists():
            d = json.loads(m.read_text())
            rows.append(dict(id=c['id'], condition=c['condition'], outcome=d['outcome'], invalid=d['invalid'],
                             progress=d['forward_progress_m'], lateral=d['lateral_displacement_m'],
                             vel_err=d['mean_com_velocity_error_m_s'], seconds=d['elapsed_seconds']))
    report = dict(checkpoint=a.checkpoint, rows=sorted(rows, key=lambda r: r['id']), summary=summarize(rows),
                  wall_seconds=time.monotonic()-started)
    (a.out/'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report['summary'], indent=1))


if __name__ == '__main__':
    main()
