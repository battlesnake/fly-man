"""One-time compact training cache for scripts/train_bc.py.

Writes training rows as clipped normalised float16 (x) plus float32 group targets
(y), and a fixed validation subset in float32, under --out. Reads the 14.7 GB
memory map in sequential chunks and drops its page cache as it goes so the
confined scope never sits at its memory cap.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from human_fly.imitation_baseline import load_data, SPLIT


def drop_cache(array):
    fd = os.open(array.filename, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--val-rows', type=int, default=65536)
    a = p.parse_args()
    report, raw, target = load_data()
    with np.load(SPLIT/'normalization.npz') as norm:
        mean = norm['mean'].astype(np.float32)
        scale = np.sqrt(np.maximum(norm['variance'], 1e-4)).astype(np.float32)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = lambda parts: np.concatenate([np.arange(r['offset'], r['offset']+r['rows']) for r in parts])
    train, val = rows(report['partitions']['train']), rows(report['partitions']['validation'])
    x = np.lib.format.open_memmap(a.out/'train_x.npy', 'w+', np.float16, (len(train), 2304))
    y = np.lib.format.open_memmap(a.out/'train_y.npy', 'w+', np.float32, (len(train), target.shape[1]))
    chunk = 32768
    for s in range(0, len(train), chunk):
        pick = train[s:s+chunk]  # contiguous in the bank
        block = np.asarray(raw[pick[0]:pick[-1]+1], dtype=np.float32)[pick-pick[0]]
        block[:, :2289] = np.clip((block[:, :2289]-mean)/scale, -10, 10)
        x[s:s+len(pick)] = block
        y[s:s+len(pick)] = target[pick[0]:pick[-1]+1][pick-pick[0]]
        drop_cache(raw); drop_cache(target)
    x.flush(); y.flush()
    sub = np.sort(np.random.default_rng(7).choice(val, min(a.val_rows, len(val)), replace=False))
    np.save(a.out/'val_x.npy', np.asarray(raw[sub], dtype=np.float32))
    np.save(a.out/'val_y.npy', np.asarray(target[sub], dtype=np.float32))
    drop_cache(raw)
    (a.out/'meta.json').write_text(json.dumps(dict(split=str(SPLIT), train_rows=len(train), val_rows_total=len(val),
        val_subset=len(sub), x='clipped normalised float16; command fields raw', mean_scale='training-only split normaliser'), indent=1))
    print('done', len(train), len(sub))


if __name__ == '__main__':
    main()
