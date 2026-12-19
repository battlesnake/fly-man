"""Fetch and retarget public CMU Subject #128 roll mocap clips (128_09, 128_10, 128_11).

Saves archives & extracted BVH files to `/home/mark/tmp/human-fly/mocap-cmu128/`
and retargeted MS-Human-700 trajectories to `/home/mark/tmp/human-fly/agy/roll_clips_cmu128.npz`.
Also prints per-clip frame/geometry statistics via MuJoCo `mj_forward` to verify
physical roll inversion and `[0.32 m, 1.25 m]` double-bar clearance.
"""
from __future__ import annotations

import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import urllib.error
import urllib.request
import zipfile

import mujoco
import numpy as np

from human_fly.free_mocap import BODY
from human_fly.mocap import read_bvh
from human_fly.mocap_learning import MODEL
from human_fly.retarget import LANDMARKS
from scripts.harvest_omni_moves import retarget_bvh_to_free_root

CMU_COMMIT = '3bc9c75c481ac6e622f3c378369b293d8de9be45'
RAW_BASE = f'https://raw.githubusercontent.com/Shriinivas/cmubvh/{CMU_COMMIT}'
TREE_API = f'https://api.github.com/repos/Shriinivas/cmubvh/git/trees/{CMU_COMMIT}?recursive=1'

ROLL_CLIPS = [
    ('cmu_128_09_roll_under', 'Sequence-113-128/128/Data/128_09.zip', '128_09.bvh'),
    ('cmu_128_10_dive_roll', 'Sequence-113-128/128/Data/128_10.zip', '128_10.bvh'),
    ('cmu_128_11_dive_roll', 'Sequence-113-128/128/Data/128_11.zip', '128_11.bvh'),
]


def _download_bytes(url: str, max_bytes: int = 20_000_000) -> bytes:
    req = urllib.request.Request(url, headers={'User-Agent': 'HumanFly research mocap preparation'})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f'Download exceeds {max_bytes} bytes: {url}')
    return data


def _resolve_urls_from_tree() -> dict[str, str]:
    data = json.loads(_download_bytes(TREE_API, max_bytes=30_000_000).decode('utf-8'))
    out = {}
    for entry in data.get('tree', ()):
        p = str(entry.get('path', ''))
        name = Path(p).name
        if name in ('128_09.zip', '128_10.zip', '128_11.zip', '128_09.bvh', '128_10.bvh', '128_11.bvh'):
            out[name] = f'{RAW_BASE}/{p}'
    return out


def fetch_cmu128_bvhs(mocap_dir: Path) -> dict[str, Path]:
    mocap_dir.mkdir(parents=True, exist_ok=True)
    bvh_paths: dict[str, Path] = {}
    tree_urls: dict[str, str] | None = None

    for cid, rel_path, bvh_name in ROLL_CLIPS:
        out_bvh = mocap_dir / bvh_name
        if out_bvh.exists():
            bvh_paths[cid] = out_bvh
            continue
        zip_name = Path(rel_path).name
        zip_path = mocap_dir / zip_name
        if not zip_path.exists():
            url = f'{RAW_BASE}/{rel_path}'
            try:
                data = _download_bytes(url)
            except urllib.error.HTTPError as err:
                if err.code != 404:
                    raise
                if tree_urls is None:
                    tree_urls = _resolve_urls_from_tree()
                if zip_name in tree_urls:
                    data = _download_bytes(tree_urls[zip_name])
                elif bvh_name in tree_urls:
                    out_bvh.write_bytes(_download_bytes(tree_urls[bvh_name]))
                    bvh_paths[cid] = out_bvh
                    continue
                else:
                    raise RuntimeError(f'Could not find {zip_name} or {bvh_name} in Shriinivas/cmubvh tree') from err
            zip_path.write_bytes(data)

        with zipfile.ZipFile(zip_path) as zf:
            members = [m for m in zf.infolist() if m.filename.lower().endswith('.bvh')]
            if not members:
                raise RuntimeError(f'No .bvh inside {zip_path}')
            out_bvh.write_bytes(zf.read(members[0]))
        bvh_paths[cid] = out_bvh
    return bvh_paths


def _retarget_roll_worker(args_tuple):
    cid, bvh_name, bvh_path_str, model_xml_str, act_template, floor_z, max_seconds = args_tuple
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    import torch
    torch.set_num_threads(1)

    scalar_model = (
        mujoco.MjModel.from_binary_path(model_xml_str)
        if model_xml_str.endswith('.mjb')
        else mujoco.MjModel.from_xml_path(model_xml_str)
    )
    scalar_data = mujoco.MjData(scalar_model)
    free_model = mujoco.MjModel.from_binary_path(str(BODY))
    free_data = mujoco.MjData(free_model)
    pelvis_id = free_model.body('pelvis').id
    marker_ids = [free_model.body(n).id for n in LANDMARKS]
    cdict = retarget_bvh_to_free_root(
        Path(bvh_path_str),
        scalar_model,
        scalar_data,
        free_model,
        free_data,
        marker_ids,
        pelvis_id,
        act_template,
        floor_z,
        max_seconds=max_seconds,
    )
    return cid, bvh_name, dict(
        pose=cdict['pose'].numpy(),
        yaw=cdict['yaw'].numpy(),
        joints=cdict['joints'].numpy(),
        qpos=cdict['qpos'],
        qvel=cdict['qvel'],
    )


def verify_roll_clips(npz_path: Path, model: mujoco.MjModel) -> list[dict]:
    z = np.load(npz_path, allow_pickle=True)
    ranges = json.loads(str(z['ranges'].item() if hasattr(z['ranges'], 'item') else z['ranges']))
    q_all = z['qpos']
    d = mujoco.MjData(model)
    pelvis_id = int(model.body('pelvis').id)
    head_id = int(model.body('head_neck').id)
    toes_r_id = int(model.body('toes_r').id)
    toes_l_id = int(model.body('toes_l').id)
    summaries = []
    for item in ranges:
        s_i, e_i = int(item['start']), int(item['end'])
        pz_l, up_l, hz_l, tz_l = [], [], [], []
        for fi in range(s_i, e_i):
            mujoco.mj_resetData(model, d)
            d.qpos[:] = q_all[fi]
            mujoco.mj_fwdPosition(model, d)
            pz_l.append(float(d.xpos[pelvis_id, 2]))
            up_l.append(float(d.xmat[pelvis_id, 8]))
            hz_l.append(float(d.xpos[head_id, 2]))
            tz_l.append(min(float(d.xpos[toes_r_id, 2]), float(d.xpos[toes_l_id, 2])))
        pz_arr = np.asarray(pz_l)
        up_arr = np.asarray(up_l)
        hz_arr = np.asarray(hz_l)
        low_mask = pz_arr < 0.70
        row = dict(
            clip=item['clip'],
            bvh=item['bvh'],
            frames=e_i - s_i,
            duration_s=round((e_i - s_i) * 0.02, 2),
            min_pelvis_z=round(float(pz_arr.min()), 3),
            max_pelvis_z=round(float(pz_arr.max()), 3),
            min_upright=round(float(up_arr.min()), 3),
            roll_trough_frames=int(low_mask.sum()),
            roll_trough_max_head_z=round(float(hz_arr[low_mask].max()), 3) if low_mask.any() else None,
            min_toe_z=round(float(min(tz_l)), 3),
        )
        summaries.append(row)
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mocap-dir', type=Path, default=Path('/home/mark/tmp/human-fly/mocap-cmu128'))
    p.add_argument('--templates', type=Path, default=Path('/home/mark/tmp/human-fly/agy/omni_rsi_templates_v2.npz'))
    p.add_argument('--out', type=Path, default=Path('/home/mark/tmp/human-fly/agy/roll_clips_cmu128.npz'))
    p.add_argument('--max-seconds', type=float, default=8.0)
    p.add_argument('--workers', type=int, default=3)
    a = p.parse_args()

    bvh_paths = fetch_cmu128_bvhs(a.mocap_dir)
    for cid, _, bvh_name in ROLL_CLIPS:
        raw = read_bvh(str(bvh_paths[cid]))
        print(f'[Fetch] {cid:22s} {bvh_name}: duration={raw.duration:.2f}s', flush=True)

    zt = np.load(a.templates, allow_pickle=False)
    act_template = zt['act'].copy() if zt['act'].ndim == 1 else zt['act'][0].copy()
    free_model = mujoco.MjModel.from_binary_path(str(BODY))
    floor_z = float(free_model.geom_pos[free_model.geom('floor').id, 2])

    tasks = [
        (cid, bvh_name, str(bvh_paths[cid]), str(MODEL), act_template, floor_z, a.max_seconds)
        for cid, _, bvh_name in ROLL_CLIPS
    ]
    pose_l, yaw_l, jnt_l, qp_l, qv_l, meta = [], [], [], [], [], []
    cursor = 0
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for cid, bvh_name, res in ex.map(_retarget_roll_worker, tasks):
            nf = len(res['qpos'])
            pose_l.append(res['pose'])
            yaw_l.append(res['yaw'])
            jnt_l.append(res['joints'])
            qp_l.append(res['qpos'])
            qv_l.append(res['qvel'])
            meta.append(dict(clip=cid, category='roll', bvh=bvh_name, start=cursor, end=cursor + nf))
            cursor += nf

    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out,
        pose=np.concatenate(pose_l, axis=0),
        yaw=np.concatenate(yaw_l, axis=0),
        joints=np.concatenate(jnt_l, axis=0),
        qpos=np.concatenate(qp_l, axis=0),
        qvel=np.concatenate(qv_l, axis=0),
        act=act_template,
        ranges=json.dumps(meta),
    )
    summaries = verify_roll_clips(a.out, free_model)
    for row in summaries:
        print(f'[Roll Clip Verify] {json.dumps(row)}', flush=True)


if __name__ == '__main__':
    main()
