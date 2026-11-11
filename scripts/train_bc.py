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
from human_fly.imitation_baseline import SPLIT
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


def read_dropping_cache(path, chunk=1 << 28):
    """Load an .npy into anonymous memory in chunks, dropping each chunk's page
    cache as it goes, so a memory-capped job is not charged for the file twice."""
    src = np.load(path, mmap_mode='r')
    out = np.empty(src.shape, src.dtype)
    flat_src, flat_out = src.reshape(-1), out.reshape(-1)
    step = max(1, chunk//src.dtype.itemsize)
    fd = os.open(path, os.O_RDONLY)
    try:
        for i in range(0, flat_src.size, step):
            flat_out[i:i+step] = flat_src[i:i+step]
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    del src
    return out


class Loader:
    """Training rows from the compact cache (scripts/build_bc_cache.py), held in RAM.

    x is clipped normalised float16; reconstruct raw' = x*scale+mean so the model's
    own normalisation returns the same value up to float16 rounding.
    """
    def __init__(self, cache, seed, mean, scale):
        self.mean, self.scale = torch.from_numpy(mean.astype(np.float32)), torch.from_numpy(scale.astype(np.float32))
        self.x = read_dropping_cache(cache/'train_x.npy')
        self.y = read_dropping_cache(cache/'train_y.npy')
        self.rng = np.random.default_rng(seed)

    def add_extra(self, folders, fraction):
        """Aggregated student-state episodes (scripts/dagger_collect.py npz files).
        May be called more than once; each group keeps its own batch fraction."""
        xs, ys = [], []
        mean, scale = self.mean.numpy(), self.scale.numpy()
        for folder in folders:
            for f in sorted(Path(folder).glob('*.npz')):
                with np.load(f) as d:
                    if len(d['raw']):
                        x = d['raw']  # normalise per file straight to float16 (bounded memory)
                        x[:, :2289] = np.clip((x[:, :2289]-mean)/scale, -10, 10)
                        xs.append(x.astype(np.float16)); ys.append(d['label'].astype(np.float32))
        groups = getattr(self, 'groups', [])
        groups.append((np.concatenate(xs), np.concatenate(ys), fraction))
        self.groups = groups
        del xs, ys
        return len(groups[-1][0])
        return len(self.extra_x)

    def batch(self, n, device):
        groups = getattr(self, 'groups', [])
        counts = [int(round(n*f)) for _, _, f in groups]
        a = self.rng.integers(0, len(self.x), n-sum(counts))
        xs, ys = [self.x[a]], [self.y[a]]
        for (gx, gy, _), k in zip(groups, counts):
            if k:
                b = self.rng.integers(0, len(gx), k)
                xs.append(gx[b]); ys.append(gy[b])
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        x = torch.from_numpy(xs).to(device, non_blocking=True).float()
        x[:, :2289] = x[:, :2289]*self.scale.to(device)+self.mean.to(device)
        y = torch.from_numpy(ys).to(device, non_blocking=True)
        return x, y


def evaluate(actor, raw, target, rows, weights, device, chunk=4096, pacer=None):
    from contextlib import nullcontext
    totals = np.zeros(2)
    actor.eval()
    with torch.no_grad():
        for s in range(0, len(rows), chunk):
            pick = rows[s:s+chunk]
            x = torch.from_numpy(np.asarray(raw[pick], dtype=np.float32)).to(device)
            y = torch.from_numpy(np.asarray(target[pick], dtype=np.float32)).to(device)
            with pacer.block() if pacer is not None else nullcontext():
                a, e = loss_terms(actor, x, y, weights)
                a, e = float(a), float(e)
            totals += (a*len(pick), e*len(pick))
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
    p.add_argument('--extra', nargs='*', default=[])
    p.add_argument('--extra-fraction', type=float, default=.5)
    p.add_argument('--extra2', nargs='*', default=[], help='second extra group (e.g. searched rescues)')
    p.add_argument('--extra2-fraction', type=float, default=.1)
    p.add_argument('--init', default=None, help='initialise weights from a CommonStudent checkpoint')
    p.add_argument('--cache', type=Path, default=Path('/home/mark/tmp/human-fly/claude/bc-cache'))
    p.add_argument('--seconds', type=float, default=1e9, help='stop and checkpoint after this wall time')
    p.add_argument('--deadline', type=float, default=float('inf'), help='absolute stop time, unix seconds (night window; unaffected by queueing)')
    a = p.parse_args()
    device = os.environ.get('HUMAN_FLY_DEVICE', 'cpu')
    torch.set_num_threads(a.threads)
    meta = json.loads((a.cache/'meta.json').read_text())
    assert meta['split'] == str(SPLIT)
    val_x, val_y = np.load(a.cache/'val_x.npy'), np.load(a.cache/'val_y.npy')
    train_rows = np.arange(meta['train_rows'])
    val_rows = np.arange(meta['val_rows_total'])
    groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
    matrix = None
    if a.kind == 'graph':
        from scipy import sparse
        from human_fly.connectome import PROCESSED
        matrix = sparse.load_npz(PROCESSED/'incoming_l2.npz')
    with np.load(SPLIT/'normalization.npz') as norm:
        actor = CommonStudent(a.kind, groups, norm['mean'], norm['variance'], seed=a.seed, matrix=matrix)
    if a.init:
        from scripts.eval_student import load_student
        source = load_student(a.init)
        if source.config['kind'] != a.kind:
            raise ValueError('Initialiser kind differs')
        for name in ('mean', 'scale', 'group_index'):
            if not torch.allclose(source.state_dict()[name].double(), actor.state_dict()[name].double(), rtol=1e-6, atol=0):
                raise ValueError('Initialiser fixed buffer differs: '+name)
        actor.load_state_dict(source.state_dict())
    actor.to(device)
    heartbeat = None
    if device.startswith('cuda'):
        from human_fly.vram_heartbeat import Heartbeat
        heartbeat = Heartbeat(torch)
        limit = int(os.environ.get('HUMAN_FLY_TORCH_LIMIT_BYTES', '6000000000'))
        torch.cuda.set_per_process_memory_fraction(limit/torch.cuda.get_device_properties(0).total_memory, 0)
    optimizer = torch.optim.Adam(actor.parameters(), lr=a.lr)
    weights = torch.full((700,), 700/(2*600), device=device)
    weights[:100] = 700/(2*100)
    a.out.mkdir(parents=True, exist_ok=True)
    ckpt_path = a.out/'checkpoint.pt'
    t_load = time.monotonic()
    loader = Loader(a.cache, a.seed, actor.mean.cpu().numpy(), actor.scale.cpu().numpy())
    extra = loader.add_extra(a.extra, a.extra_fraction) if a.extra else 0
    extra2 = loader.add_extra(a.extra2, a.extra2_fraction) if a.extra2 else 0
    print(json.dumps(dict(cached_rows=len(loader.x), extra_rows=extra, extra2_rows=extra2,
                          cache_seconds=time.monotonic()-t_load)), flush=True)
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
            split=str(SPLIT), train_rows=len(train_rows), val_rows=len(val_rows)), indent=1, default=str))
    pacer = CudaPacer(torch, device)
    log = (a.out/'metrics.jsonl').open('a')
    schedule = lambda u: a.lr_final + .5*(a.lr-a.lr_final)*(1+np.cos(np.pi*min(u, a.updates)/a.updates))

    def save():
        state = dict(learner=dict(config=actor.config, state_dict={k: v.detach().cpu() for k, v in actor.state_dict().items()}),
                     optimizer=optimizer.state_dict(), updates=updates, loader_rng=loader.rng.bit_generator.state, args=vars(a))
        torch.save(state, ckpt_path.with_suffix('.tmp'))
        os.replace(ckpt_path.with_suffix('.tmp'), ckpt_path)

    started, data_time, last = time.monotonic(), 0., time.monotonic()
    while updates < a.updates and time.monotonic()-started < a.seconds and time.time() < a.deadline:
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
            val = evaluate(actor, val_x, val_y, np.arange(len(val_x)), weights, device, pacer=pacer)
            row = dict(updates=updates, train_loss=float(loss), val=val, lr=schedule(updates), grad_norm=float(norm),
                       wall=time.monotonic()-started, data_seconds=data_time,
                       vram=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0)
            log.write(json.dumps(row)+'\n'); log.flush()
            print(json.dumps(row), flush=True)
            save()
    save()
    if updates >= a.updates:
        final = evaluate(actor, val_x, val_y, np.arange(len(val_x)), weights, device, pacer=pacer)
        (a.out/'final-validation.json').write_text(json.dumps(dict(updates=updates, validation_subset=final, rows=len(val_x)), indent=1))
        print(json.dumps(dict(final=final)), flush=True)
    print(json.dumps(dict(pacing=pacer.report(), updates=updates, wall=time.monotonic()-started)), flush=True)
    if heartbeat is not None:
        heartbeat.close()


if __name__ == '__main__':
    main()
