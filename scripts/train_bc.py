"""Large-batch behaviour cloning of CommonStudent (mlp or compiled graph) on the
1.6M-row expert bank split. Same normalisation, group mapping and weighted
action+excitation loss as CommonFit; stateless rows are sampled i.i.d.
Daytime GPU use must run under `python -m human_fly.runtime --gpu-daytime`,
which enables the cooperative CudaPacer used around every update.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from human_fly.common_students import CommonStudent
from human_fly.imitation_baseline import load_data, SPLIT
from human_fly.pacing import CudaPacer


def rows_of(parts):
    return np.concatenate([np.arange(r['offset'], r['offset']+r['rows']) for r in parts])


def loss_terms(actor, xb, yb, weights):
    pred, _ = actor.sequence(xb[None])
    pred = pred[0]
    expected = yb[:, actor.group_index]
    action = ((pred-expected).square()*weights).sum()/(700*len(xb))
    excitation = ((torch.sigmoid(5*(pred-.5))-torch.sigmoid(5*(expected-.5))).square()*weights).sum()/(700*len(xb))
    return action, excitation


class Loader:
    """Training rows cached once in host RAM as clipped normalised float16.

    Random gathers from the 14.7 GB memory map dominated update time. The cache
    holds (raw-mean)/scale clipped to the model's own +/-10 range, so the
    reconstruction raw' = x*scale+mean normalises to the same value up to
    float16 rounding (<= ~0.004 normalised units). Command fields pass unchanged.
    """
    def __init__(self, raw, target, rows, seed, mean, scale, chunk=65536):
        self.mean, self.scale = mean.astype(np.float32), scale.astype(np.float32)
        self.x = np.empty((len(rows), 2304), np.float16)
        self.y = np.empty((len(rows), target.shape[1]), np.float32)
        for s in range(0, len(rows), chunk):
            pick = rows[s:s+chunk]
            block = np.asarray(raw[pick], dtype=np.float32)
            block[:, :2289] = np.clip((block[:, :2289]-self.mean)/self.scale, -10, 10)
            self.x[s:s+len(pick)] = block
            self.y[s:s+len(pick)] = target[pick]
        self.rng = np.random.default_rng(seed)

    def batch(self, n, device):
        pick = self.rng.integers(0, len(self.x), n)
        x = torch.from_numpy(self.x[pick].astype(np.float32))
        x[:, :2289] = x[:, :2289]*torch.from_numpy(self.scale)+torch.from_numpy(self.mean)
        y = torch.from_numpy(self.y[pick])
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def evaluate(actor, raw, target, rows, weights, device, chunk=4096):
    totals = np.zeros(2)
    actor.eval()
    with torch.no_grad():
        for s in range(0, len(rows), chunk):
            pick = rows[s:s+chunk]
            x = torch.from_numpy(np.asarray(raw[pick], dtype=np.float32)).to(device)
            y = torch.from_numpy(np.asarray(target[pick], dtype=np.float32)).to(device)
            a, e = loss_terms(actor, x, y, weights)
            totals += (float(a)*len(pick), float(e)*len(pick))
    actor.train()
    totals /= len(rows)
    return dict(action_mse=totals[0], excitation_mse=totals[1], loss=float(totals.sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', choices=('mlp', 'graph'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--updates', type=int, required=True, help='final cumulative update target')
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--lr-final', type=float, default=1e-5)
    p.add_argument('--seed', type=int, default=81109001)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--eval-rows', type=int, default=65536)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--seconds', type=float, default=1e9, help='stop and checkpoint after this wall time')
    a = p.parse_args()
    device = os.environ.get('HUMAN_FLY_DEVICE', 'cpu')
    torch.set_num_threads(a.threads)
    report, raw, target = load_data()
    train_rows, val_rows = rows_of(report['partitions']['train']), rows_of(report['partitions']['validation'])
    val_subset = np.sort(np.random.default_rng(7).choice(val_rows, min(a.eval_rows, len(val_rows)), replace=False))
    groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
    matrix = None
    if a.kind == 'graph':
        from scipy import sparse
        from human_fly.connectome import PROCESSED
        matrix = sparse.load_npz(PROCESSED/'incoming_l2.npz')
    with np.load(SPLIT/'normalization.npz') as norm:
        actor = CommonStudent(a.kind, groups, norm['mean'], norm['variance'], seed=a.seed, matrix=matrix)
    actor.to(device)
    if device.startswith('cuda'):
        limit = int(os.environ.get('HUMAN_FLY_TORCH_LIMIT_BYTES', '6000000000'))
        torch.cuda.set_per_process_memory_fraction(limit/torch.cuda.get_device_properties(0).total_memory, 0)
    optimizer = torch.optim.Adam(actor.parameters(), lr=a.lr)
    weights = torch.full((700,), 700/(2*600), device=device)
    weights[:100] = 700/(2*100)
    a.out.mkdir(parents=True, exist_ok=True)
    ckpt_path = a.out/'checkpoint.pt'
    t_load = time.monotonic()
    loader = Loader(raw, target, train_rows, a.seed, actor.mean.cpu().numpy(), actor.scale.cpu().numpy())
    print(json.dumps(dict(cached_rows=len(loader.x), cache_seconds=time.monotonic()-t_load)), flush=True)
    updates = 0
    if ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        actor.load_state_dict(saved['learner']['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        updates = saved['updates']
        loader.rng.bit_generator.state = saved['loader_rng']
        print(json.dumps(dict(resumed=updates)), flush=True)
    else:
        (a.out/'config.json').write_text(json.dumps(dict(vars(a), out=str(a.out), device=device,
            split=str(SPLIT), train_rows=len(train_rows), val_rows=len(val_rows)), indent=1))
    pacer = CudaPacer(torch, device)
    log = (a.out/'metrics.jsonl').open('a')
    schedule = lambda u: a.lr_final + .5*(a.lr-a.lr_final)*(1+np.cos(np.pi*min(u, a.updates)/a.updates))

    def save():
        state = dict(learner=dict(config=actor.config, state_dict={k: v.detach().cpu() for k, v in actor.state_dict().items()}),
                     optimizer=optimizer.state_dict(), updates=updates, loader_rng=loader.rng.bit_generator.state, args=vars(a))
        torch.save(state, ckpt_path.with_suffix('.tmp'))
        os.replace(ckpt_path.with_suffix('.tmp'), ckpt_path)

    started, data_time, last = time.monotonic(), 0., time.monotonic()
    while updates < a.updates and time.monotonic()-started < a.seconds:
        t0 = time.monotonic()
        x, y = loader.batch(a.batch, device)
        data_time += time.monotonic()-t0
        for g in optimizer.param_groups:
            g['lr'] = schedule(updates)
        with pacer.block():
            act, exc = loss_terms(actor, x, y, weights)
            loss = act+exc
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        updates += 1
        if updates % a.eval_every == 0 or updates == a.updates:
            val = evaluate(actor, raw, target, val_subset, weights, device)
            row = dict(updates=updates, train_loss=float(loss), val=val, lr=schedule(updates), grad_norm=float(norm),
                       wall=time.monotonic()-started, data_seconds=data_time,
                       vram=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0)
            log.write(json.dumps(row)+'\n'); log.flush()
            print(json.dumps(row), flush=True)
            save()
    save()
    if updates >= a.updates:
        final = evaluate(actor, raw, target, val_rows, weights, device)
        (a.out/'final-validation.json').write_text(json.dumps(dict(updates=updates, full_validation=final), indent=1))
        print(json.dumps(dict(final=final)), flush=True)
    print(json.dumps(dict(pacing=pacer.report(), updates=updates, wall=time.monotonic()-started)), flush=True)


if __name__ == '__main__':
    main()
