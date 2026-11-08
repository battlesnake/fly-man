"""Fresh MLP baseline data routing and deterministic imitation diagnostics."""
from collections import defaultdict
import json
from pathlib import Path
import time
import numpy as np
import torch
from human_fly.common_data_packing import digest
from human_fly.common_fit import CommonFit, SequenceWindows
from human_fly.common_students import CommonStudent

SPLIT = Path('artifacts/analysis/imitation-split-20261108')


def load_data(root=SPLIT):
    root = Path(root)
    verified = json.loads((root / 'verified.json').read_text())
    report_path = root / 'report.json'
    if not verified['passed'] or digest(report_path) != verified['files'][str(report_path)]:
        raise ValueError('Unverified split')
    report = json.loads(report_path.read_text())
    if not report['completed'] or digest(root / 'normalization.npz') != report['normalization_sha256']:
        raise ValueError('Incomplete or changed split normalization')
    pack_path = Path(report['packed_report'])
    if digest(pack_path) != report['packed_report_sha256']:
        raise ValueError('Changed packed report')
    for name, expected in report['packed_files'].items():
        if digest(pack_path.parent / name) != expected:
            raise ValueError('Changed packed data: ' + name)
    parts = report['partitions']
    if ({r['source_sha256'] for r in parts['train']} & {r['source_sha256'] for r in parts['validation']}):
        raise ValueError('Source family leakage')
    return (report, np.load(pack_path.parent / 'raw_x.npy', mmap_mode='r'),
            np.load(pack_path.parent / 'teacher_group.npy', mmap_mode='r'))


def make_learner(report, raw, target, *, seed, device='cpu', pacer=None, root=SPLIT):
    # Only training episodes enter the optimizer sampler. Context is unnecessary
    # for this stateless MLP; the historical recurrent samplers remain unchanged.
    rows = report['partitions']['train']
    episodes = [(raw[r['offset']:r['offset']+r['rows']], target[r['offset']:r['offset']+r['rows']]) for r in rows]
    bank = SequenceWindows(episodes, digest(Path(root) / 'report.json'), context=0, targets=32)
    groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
    with np.load(Path(root) / 'normalization.npz') as norm:
        actor = CommonStudent('mlp', groups, norm['mean'], norm['variance'], seed=seed)
    return CommonFit(actor, bank, device=device, batch_size=4, pacer=pacer)


def evaluate(actor, raw, target, rows, *, chunk=32, pacer=None):
    """Every requested frame exactly once; no random sampling or optimizer state.

    Stateless MLP only. A recurrent arm needs its own episode-state evaluator.
    The same muscle weighting/action+excitation loss as CommonFit is retained.
    """
    if actor.kind != 'mlp' or chunk < 1 or not rows:
        raise ValueError('Require MLP and nonempty diagnostic partition')
    device = next(actor.parameters()).device
    weights = torch.full((700,), 700 / (2 * 600), device=device)
    weights[:100] = 700 / (2 * 100)
    totals = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    started = time.monotonic()
    was_training = actor.training
    actor.eval()
    from contextlib import nullcontext
    try:
        with torch.no_grad():
            for row in rows:
                sums = np.zeros(3, dtype=np.float64)
                lo, hi = row['offset'], row['offset'] + row['rows']
                for start in range(lo, hi, chunk):
                    end = min(start+chunk, hi)
                    x = torch.from_numpy(np.array(raw[start:end], copy=True))[None]
                    y = torch.from_numpy(np.array(target[start:end], copy=True))
                    with pacer.block() if pacer is not None else nullcontext():
                        prediction, _ = actor.sequence(x.to(device))
                        expected = y.to(device)[:, actor.group_index]
                        p = prediction[0]
                        action = ((p-expected).square()*weights).sum(dtype=torch.float64)/700
                        excitation = ((torch.sigmoid(5*(p-.5))-torch.sigmoid(5*(expected-.5))).square()*weights).sum(dtype=torch.float64)/700
                        values = (float(action), float(excitation))
                    if not np.isfinite(values).all():
                        raise ValueError('Nonfinite diagnostic loss')
                    sums += (values[0], values[1], end-start)
                for key in ('all', 'source:'+row['source_sha256'], 'stratum:'+row['stratum']):
                    totals[key] += sums
    finally:
        actor.train(was_training)
    return dict(rows=int(totals['all'][2]), episodes=len(rows), elapsed_seconds=time.monotonic()-started,
                metrics={k:dict(action_mse=float(v[0]/v[2]), excitation_mse=float(v[1]/v[2]),
                                loss=float((v[0]+v[1])/v[2]), rows=int(v[2])) for k,v in totals.items()},
                scope='Exact pass over explicitly listed episodes; physical survival not measured.')
