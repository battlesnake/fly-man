"""Build compact packed Three.js geometry asset from TuragaLab/flybody Drosophila head OBJs."""
from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np

from human_fly.runtime import ROOT

DEFAULT_SRC = Path('/home/mark/tmp/human-fly/sources/flybody-head')
DEFAULT_OUT = ROOT / 'web/viewer/fly-head-mesh.json'

# Maps human-readable material buckets to their flybody OBJ parts and clustering cell sizes (meters).
BUCKET_SPECS = [
    (
        'body',
        0.0028,
        ['head_body.obj', 'antenna_left_body.obj', 'antenna_right_body.obj', 'rostrum_body.obj', 'haustellum_body.obj'],
    ),
    (
        'eyes',
        0.0026,
        ['head_red.obj'],
    ),
    (
        'ocelli',
        0.0018,
        ['head_ocelli.obj'],
    ),
    (
        'bristles',
        0.0018,
        ['head_black.obj', 'antenna_left_black.obj', 'antenna_right_black.obj', 'rostrum_bristle-brown.obj', 'haustellum_black.obj'],
    ),
    (
        'labrum',
        0.0018,
        ['labrum_left_lower.obj', 'labrum_right_lower.obj'],
    ),
]


def parse_obj(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse an OBJ into per-corner unshared-ready positions, UVs, and triangle indices."""
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    faces_v: list[int] = []
    faces_vt: list[int] = []

    with path.open('r', encoding='utf-8', errors='replace') as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('v '):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith('vt '):
                parts = line.split()
                uvs.append([float(parts[1]), float(parts[2])])
            elif line.startswith('f '):
                tokens = line.split()[1:]
                if len(tokens) < 3:
                    continue
                corner_v: list[int] = []
                corner_vt: list[int] = []
                nv = len(verts)
                nvt = len(uvs)
                for tok in tokens:
                    sub = tok.split('/')
                    vi = int(sub[0])
                    vi = vi - 1 if vi > 0 else nv + vi
                    corner_v.append(vi)
                    if len(sub) >= 2 and sub[1]:
                        ti = int(sub[1])
                        ti = ti - 1 if ti > 0 else nvt + ti
                        corner_vt.append(ti)
                    else:
                        corner_vt.append(-1)
                for k in range(1, len(corner_v) - 1):
                    faces_v.extend((corner_v[0], corner_v[k], corner_v[k + 1]))
                    faces_vt.extend((corner_vt[0], corner_vt[k], corner_vt[k + 1]))

    pos = np.asarray(verts, dtype=np.float32) if verts else np.zeros((0, 3), dtype=np.float32)
    uv = np.asarray(uvs, dtype=np.float32) if uvs else np.zeros((0, 2), dtype=np.float32)
    fv = np.asarray(faces_v, dtype=np.int64).reshape(-1, 3)
    fvt = np.asarray(faces_vt, dtype=np.int64).reshape(-1, 3)

    if len(uv) == 0 or np.all(fvt < 0):
        # Spherical UV fallback from raw flybody vertex coordinates.
        center = pos.mean(axis=0, keepdims=True)
        rel = pos - center
        r = np.linalg.norm(rel, axis=1).clip(min=1e-6)
        u = 0.5 + np.arctan2(rel[:, 1], rel[:, 0]) / (2.0 * np.pi)
        v = 0.5 + np.arcsin((rel[:, 2] / r).clip(-1.0, 1.0)) / np.pi
        per_vert_uv = np.stack((u, v), axis=1).astype(np.float32)
        return pos, per_vert_uv, fv

    # Expand to corner-unique arrays via (v_idx, vt_idx) pairs so UV islands are preserved before clustering.
    flat_v = fv.reshape(-1)
    flat_vt = np.where(fvt.reshape(-1) >= 0, fvt.reshape(-1), 0)
    corner_pos = pos[flat_v]
    corner_uv = uv[flat_vt]
    tri_idx = np.arange(len(flat_v), dtype=np.int64).reshape(-1, 3)
    return corner_pos, corner_uv, tri_idx


def flybody_to_head_neck(pos: np.ndarray, scale: float = 0.25) -> np.ndarray:
    """Transform vertices from flybody (-X fwd, +Z up, +Y right) to head_neck (+X fwd, +Y up, +Z right).

    Uses a proper orthogonal rotation matrix R = [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]?
    Check determinant: det([[-1, 0, 0], [0, 0, 1], [0, 1, 0]]) = -1 * (0 - 1) = +1 (preserves winding!).
    """
    xc, yc, zc = -0.80, 0.0, 1.16
    ox, oy, oz = 0.045, 0.185, 0.0
    out = np.empty_like(pos, dtype=np.float32)
    out[:, 0] = -(pos[:, 0] - xc) * scale + ox
    out[:, 1] = (pos[:, 2] - zc) * scale + oy
    out[:, 2] = (pos[:, 1] - yc) * scale + oz
    return out


def cluster_mesh(
    pos: np.ndarray,
    uv: np.ndarray,
    tris: np.ndarray,
    cell: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduce triangle count via spatial grid vertex clustering and drop degenerate triangles."""
    if len(pos) == 0 or len(tris) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 2), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    grid = np.floor(pos / cell).astype(np.int64)
    # Quantize UV lightly (1/16) as well so crisp UV islands aren't averaged across distant wraps.
    uv_grid = np.floor(uv * 16.0).astype(np.int64)
    keys = np.concatenate((grid, uv_grid), axis=1)
    _, inv = np.unique(keys, axis=0, return_inverse=True)

    new_tris = inv[tris]
    valid = (new_tris[:, 0] != new_tris[:, 1]) & (new_tris[:, 1] != new_tris[:, 2]) & (new_tris[:, 2] != new_tris[:, 0])
    new_tris = new_tris[valid]

    n_clust = int(inv.max()) + 1
    counts = np.bincount(inv, minlength=n_clust).astype(np.float32).clip(min=1.0)
    new_pos = np.zeros((n_clust, 3), dtype=np.float32)
    new_uv = np.zeros((n_clust, 2), dtype=np.float32)
    for d in range(3):
        new_pos[:, d] = np.bincount(inv, weights=pos[:, d], minlength=n_clust) / counts
    for d in range(2):
        new_uv[:, d] = np.bincount(inv, weights=uv[:, d], minlength=n_clust) / counts

    # Compact unused clusters after degenerate triangle removal.
    used_verts, compact_inv = np.unique(new_tris.reshape(-1), return_inverse=True)
    new_pos = new_pos[used_verts].astype(np.float32)
    new_uv = new_uv[used_verts].astype(np.float32)
    new_tris = compact_inv.astype(np.uint32).reshape(-1, 3)
    return new_pos, new_uv, new_tris


def build_asset(src_dir: Path, out_path: Path, scale: float) -> dict:
    groups_meta = []
    chunks: list[bytes] = []
    fields: dict[str, dict] = {}
    offset = 0

    def add_field(name: str, arr: np.ndarray, ftype: str):
        nonlocal offset
        raw = np.ascontiguousarray(arr).tobytes()
        fields[name] = dict(offset=offset, length=int(arr.size), type=ftype)
        chunks.append(raw)
        offset += len(raw)

    total_verts = 0
    total_tris = 0
    all_min = np.full(3, np.inf, dtype=np.float32)
    all_max = np.full(3, -np.inf, dtype=np.float32)

    for bucket, cell, filenames in BUCKET_SPECS:
        part_pos, part_uv, part_tris = [], [], []
        v_off = 0
        for fname in filenames:
            fpath = src_dir / fname
            p, u, t = parse_obj(fpath)
            if len(p) == 0 or len(t) == 0:
                continue
            p_t = flybody_to_head_neck(p, scale=scale)
            part_pos.append(p_t)
            part_uv.append(u)
            part_tris.append(t + v_off)
            v_off += len(p_t)

        m_pos = np.concatenate(part_pos, axis=0)
        m_uv = np.concatenate(part_uv, axis=0)
        m_tris = np.concatenate(part_tris, axis=0)
        c_pos, c_uv, c_tris = cluster_mesh(m_pos, m_uv, m_tris, cell=cell)

        p_key = f'{bucket}_pos'
        u_key = f'{bucket}_uv'
        i_key = f'{bucket}_idx'
        add_field(p_key, c_pos.reshape(-1), 'f32')
        add_field(u_key, c_uv.reshape(-1), 'f32')
        add_field(i_key, c_tris.reshape(-1), 'u32')

        groups_meta.append(dict(name=bucket, pos=p_key, uv=u_key, index=i_key))
        total_verts += len(c_pos)
        total_tris += len(c_tris)
        all_min = np.minimum(all_min, c_pos.min(axis=0))
        all_max = np.maximum(all_max, c_pos.max(axis=0))
        print(
            f'bucket={bucket:8s} cell={cell:.4f} verts={len(c_pos):5d} tris={len(c_tris):6d} '
            f'min={np.round(c_pos.min(0), 3).tolist()} max={np.round(c_pos.max(0), 3).tolist()}'
        )

    blob = b''.join(chunks)
    gz = gzip.compress(blob, compresslevel=9)
    payload = dict(
        source='https://github.com/TuragaLab/flybody',
        license='Apache-2.0 (see FLYBODY-LICENSE.txt)',
        groups=groups_meta,
        packed=dict(
            gzip=base64.b64encode(gz).decode('ascii'),
            bytes=len(blob),
            fields=fields,
        ),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(',', ':')))
    print(
        f'WROTE {out_path} ({out_path.stat().st_size / 1024:.1f} KB JSON, '
        f'{len(blob) / 1024:.1f} KB raw) | total verts={total_verts}, tris={total_tris} | '
        f'bbox_min={np.round(all_min, 3).tolist()} bbox_max={np.round(all_max, 3).tolist()}'
    )
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src', type=Path, default=DEFAULT_SRC)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--scale', type=float, default=0.25)
    args = p.parse_args()
    build_asset(args.src, args.out, args.scale)


if __name__ == '__main__':
    main()
