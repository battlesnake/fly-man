"""Build Stage 7A Mocap Bank v3: floor get-up clips, breakfall rolls, run->crouch braking, & stairs.

Fetches public train-split mocap clips from `Shriinivas/cmubvh` (CMU #140, #139, #111, #83, #114)
and ACCAD (`Male1_bvh.zip`, `Male2_bvh.zip`, `Female1_bvh.zip`, CC BY 3.0), enforces the
`configs/mocap-curriculum-v1.json` split guard, retargets to 50 Hz free-root MS-Human-700
trajectories, and writes:
  - `/home/mark/tmp/human-fly/agy/getup_clips_stage7.npz`
  - `/home/mark/tmp/human-fly/agy/stage7_extra_clips.npz`
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import urllib.request
import zipfile

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
import torch

from human_fly.free_mocap import BODY
from human_fly.free_root import transfer
from human_fly.mocap import read_bvh
from human_fly.mocap_learning import MODEL
from human_fly.mocap_orientation import SegmentIK, orientation_targets
from human_fly.reference_features import pose
from human_fly.retarget import LANDMARKS, anatomical_targets
from scripts.retarget_mocap_curriculum import expanded_derivatives

DT = 0.02
CMU_COMMIT = '3bc9c75c481ac6e622f3c378369b293d8de9be45'
RAW_BASE = f'https://raw.githubusercontent.com/Shriinivas/cmubvh/{CMU_COMMIT}'
TREE_API = f'https://api.github.com/repos/Shriinivas/cmubvh/git/trees/{CMU_COMMIT}?recursive=1'

ACCAD_BUNDLES = ('Male1', 'Male2', 'Female1')

GETUP_CMU_WANT = (
    '140_01', '140_02', '140_03', '140_04', '140_05', '140_06', '140_07', '140_08', '140_09',
    '139_16', '139_17', '139_18',
    '111_06', '111_07', '111_08',
)

GETUP_ACCAD_SPECS = [
    ('accad_m1_lie_crouch', 'Male1', 'Male1_A10_LieToCrouch.bvh', False),
    ('accad_m2_lie_crouch', 'Male2', 'Male2_A10_LieToCrouch.bvh', False),
    ('accad_f1_lie_crouch', 'Female1', 'Female1_A10_LieToCrouch.bvh', False),
    ('accad_m2_crouch_ready', 'Male2', 'Male2_D13_CrouchToReady.bvh', False),
    ('accad_m2_rev_crouch_lie', 'Male2', 'Male2_A8_CrouchToLie.bvh', True),
    ('accad_m1_rev_crouch_lie', 'Male1', 'Male1_A8_CrouchToLie.bvh', True),
    ('accad_f1_rev_crouch_lie', 'Female1', 'Female1_A08_CrouchToLie.bvh', True),
]

TRANSITION_ACCAD_SPECS = [
    ('accad_m2_run_crouch', 'crouch_trans', 'Male2', 'Male2_C26_RunToCrouch.bvh'),
    ('accad_m1_run_crouch', 'crouch_trans', 'Male1', 'Male1_C26_RunToCrouch.bvh'),
    ('accad_f1_run_crouch', 'crouch_trans', 'Female1', 'Female1_C26_RunToCrouch.bvh'),
    ('accad_m2_crouch_run', 'crouch_trans', 'Male2', 'Male2_C27_CrouchToRun.bvh'),
    ('accad_m2_walk_crouch', 'crouch_trans', 'Male2', 'Male2_B24_WalkToCrouch.bvh'),
    ('accad_m2_crouch_walk', 'crouch_trans', 'Male2', 'Male2_B25_CrouchToWalk.bvh'),
    ('accad_m2_run_stand', 'brake', 'Male2', 'Male2_C2_RunToStand.bvh'),
    ('accad_f1_run_stand', 'brake', 'Female1', 'Female1_C02_RunToStand.bvh'),
    ('accad_m1_run_stand', 'brake', 'Male1', 'Male1_C02_RunToStand.bvh'),
]


def _download_bytes(url: str, max_bytes: int = 35_000_000) -> bytes:
    req = urllib.request.Request(url, headers={'User-Agent': 'HumanFly Stage7 mocap preparation'})
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f'Download exceeds {max_bytes} bytes: {url}')
    return data


def _resolve_cmu_tree(tree_cache: Path) -> dict[str, str]:
    if tree_cache.exists():
        tree_data = json.loads(tree_cache.read_text())
    else:
        tree_data = json.loads(_download_bytes(TREE_API, max_bytes=30_000_000).decode('utf-8'))
        tree_cache.parent.mkdir(parents=True, exist_ok=True)
        tree_cache.write_text(json.dumps(tree_data))
    out: dict[str, str] = {}
    for entry in tree_data.get('tree', ()):
        p = str(entry.get('path', ''))
        name = Path(p).name
        if name.endswith('.bvh') or name.endswith('.zip'):
            out[name] = f'{RAW_BASE}/{p}'
    return out


def _fetch_cmu_bvh(trial: str, out_dir: Path, tree_urls: dict[str, str]) -> Path | None:
    bvh_path = out_dir / f'{trial}.bvh'
    if bvh_path.exists():
        return bvh_path
    zip_name = f'{trial}.zip'
    bvh_name = f'{trial}.bvh'
    if bvh_name in tree_urls:
        bvh_path.write_bytes(_download_bytes(tree_urls[bvh_name]))
        return bvh_path
    if zip_name in tree_urls:
        zip_path = out_dir / zip_name
        if not zip_path.exists():
            zip_path.write_bytes(_download_bytes(tree_urls[zip_name]))
        with zipfile.ZipFile(zip_path) as zf:
            members = [m for m in zf.infolist() if m.filename.lower().endswith('.bvh')]
            if members:
                bvh_path.write_bytes(zf.read(members[0]))
                return bvh_path
    return None


def _fetch_accad_bundles(mocap_dir: Path) -> dict[str, dict[str, Path]]:
    found: dict[str, dict[str, Path]] = {}
    for name in ACCAD_BUNDLES:
        sub_dir = mocap_dir / f'{name}_bvh'
        zip_path = mocap_dir / f'{name}_bvh.zip'
        if not sub_dir.exists() or not any(sub_dir.glob('*.bvh')):
            if not zip_path.exists():
                url = f'https://accad.osu.edu/sites/accad.osu.edu/files/{name}_bvh.zip'
                print(f'[Fetch ACCAD] {url}', flush=True)
                zip_path.write_bytes(_download_bytes(url))
            sub_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path) as zf:
                for info in zf.infolist():
                    if info.filename.lower().endswith('.bvh'):
                        out_p = sub_dir / Path(info.filename).name
                        if not out_p.exists():
                            out_p.write_bytes(zf.read(info))
        found[name] = {p.name: p for p in sub_dir.glob('*.bvh')}
    return found


def _retarget_worker(args_tuple):
    cid, cat, bvh_name, bvh_path_str, model_xml_str, act_template, floor_z, max_seconds, reverse = args_tuple
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    try:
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

        raw = read_bvh(str(bvh_path_str))
        begin = 0.0
        end = min(max_seconds, raw.duration)
        motion = raw.resample(dt=0.04, start=begin, stop=end)
        names, targets, mapping = anatomical_targets(motion, scalar_model)
        rot_names, rotations = orientation_targets(motion, scalar_model, mapping)
        weights = [3.0 if n == 'pelvis' else 1.5 if 'toes' in n else 1.0 for n in names]
        ik = SegmentIK(scalar_model, names, rot_names, weights)
        q = ik.coordinates.expand(scalar_model.key_qpos[0, ik.coordinates.independent])[0]
        poses = []
        for i, target in enumerate(targets):
            ik.rotation_targets = rotations[i]
            q, _ = ik.solve(target, q, max_evaluations=60 if i == 0 else 25)
            poses.append(q)
        poses = np.asarray(poses)
        if reverse:
            poses = poses[::-1].copy()

        def foot_gap(q_vec):
            ik.positions(q_vec)
            return min(
                ik.data.geom_xpos[g, 2]
                - abs(ik.data.geom_xmat[g].reshape(3, 3)[2, 2]) * scalar_model.geom_size[g, 1]
                - scalar_model.geom_size[g, 0]
                for g in ik.foot_geoms
            )

        before = np.asarray([foot_gap(q_vec) for q_vec in poses])
        offset = float(np.quantile(before, 0.05) + 0.0005)
        poses[:, 1] -= offset

        times_40ms = np.arange(len(poses)) * 0.04
        grid_50hz = np.arange(0.0, times_40ms[-1] + 1e-9, DT)
        c = ik.coordinates
        spline = PchipInterpolator(times_40ms, poses[:, c.independent], axis=0)
        qva = [expanded_derivatives(c, spline(t), spline(t, 1), spline(t, 2)) for t in grid_50hz]
        qs = np.asarray([v[0] for v in qva])
        vs = np.asarray([v[1] for v in qva])

        markers, xmats, vels, joints, qpos_free, qvel_free, pzs, ups = [], [], [], [], [], [], [], []
        for k in range(len(grid_50hz)):
            mujoco.mj_resetData(scalar_model, scalar_data)
            scalar_data.qpos[:] = qs[k]
            scalar_data.qvel[:] = vs[k]
            mujoco.mj_forward(scalar_model, scalar_data)
            mujoco.mj_resetData(free_model, free_data)
            transfer(scalar_model, scalar_data, free_model, free_data)
            free_data.act[:] = act_template
            mujoco.mj_forward(free_model, free_data)
            markers.append(free_data.xpos[marker_ids].copy())
            xmats.append(free_data.xmat[pelvis_id].copy())
            vels.append(free_data.qvel[:3].copy())
            joints.append(free_data.qpos[7:].copy().astype(np.float32))
            qpos_free.append(free_data.qpos.copy())
            qvel_free.append(free_data.qvel.copy())
            pzs.append(float(free_data.xpos[pelvis_id, 2]))
            ups.append(float(free_data.xmat[pelvis_id, 7]))

        yaw, feats = pose(
            torch.tensor(np.asarray(markers)).float(),
            torch.tensor(np.asarray(xmats)).float(),
            torch.tensor(np.asarray(vels)).float(),
            floor_z,
        )
        res = dict(
            pose=feats.numpy(),
            yaw=yaw.numpy(),
            joints=np.asarray(joints, dtype=np.float32),
            qpos=np.asarray(qpos_free, dtype=np.float64),
            qvel=np.asarray(qvel_free, dtype=np.float64),
            pzs=np.asarray(pzs, dtype=np.float64),
            ups=np.asarray(ups, dtype=np.float64),
        )
        return cid, cat, bvh_name, res, None
    except Exception as exc:
        return cid, cat, bvh_name, None, f'{type(exc).__name__}: {exc}'


def _save_bank(out_path: Path, entries: list[tuple[str, str, str, dict]], act_template: np.ndarray) -> list[dict]:
    pose_l, yaw_l, jnt_l, qp_l, qv_l, meta = [], [], [], [], [], []
    cursor = 0
    for cid, cat, bvh_name, res in entries:
        nf = len(res['qpos'])
        pose_l.append(res['pose'])
        yaw_l.append(res['yaw'])
        jnt_l.append(res['joints'])
        qp_l.append(res['qpos'])
        qv_l.append(res['qvel'])
        pzs = res['pzs']
        ups = res['ups']
        meta.append(dict(
            clip=cid,
            category=cat,
            bvh=bvh_name,
            start=cursor,
            end=cursor + nf,
            frames=nf,
            start_pz=round(float(pzs[0]), 3),
            end_pz=round(float(pzs[-1]), 3),
            min_pz=round(float(pzs.min()), 3),
            max_pz=round(float(pzs.max()), 3),
            start_up=round(float(ups[0]), 3),
            end_up=round(float(ups[-1]), 3),
        ))
        cursor += nf
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        pose=np.concatenate(pose_l, axis=0),
        yaw=np.concatenate(yaw_l, axis=0),
        joints=np.concatenate(jnt_l, axis=0),
        qpos=np.concatenate(qp_l, axis=0),
        qvel=np.concatenate(qv_l, axis=0),
        act=act_template,
        ranges=json.dumps(meta),
    )
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mocap-dir', type=Path, default=Path('/home/mark/tmp/human-fly/mocap-stage7'))
    p.add_argument('--templates', type=Path, default=Path('/home/mark/tmp/human-fly/agy/omni_rsi_templates_v2.npz'))
    p.add_argument('--out-getup', type=Path, default=Path('/home/mark/tmp/human-fly/agy/getup_clips_stage7.npz'))
    p.add_argument('--out-extra', type=Path, default=Path('/home/mark/tmp/human-fly/agy/stage7_extra_clips.npz'))
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()

    decl = json.loads(Path('configs/mocap-curriculum-v1.json').read_text())
    dev_sources = {c['source'] for c in decl['clips'] if c['split'] != 'train'}

    a.mocap_dir.mkdir(parents=True, exist_ok=True)
    cmu_dir = a.mocap_dir / 'cmu'
    cmu_dir.mkdir(parents=True, exist_ok=True)
    tree_urls = _resolve_cmu_tree(a.mocap_dir / 'cmubvh_tree.json')
    accad = _fetch_accad_bundles(a.mocap_dir)

    zt = np.load(a.templates, allow_pickle=False)
    act_template = zt['act'].copy() if zt['act'].ndim == 1 else zt['act'][0].copy()
    free_model = mujoco.MjModel.from_binary_path(str(BODY))
    floor_z = float(free_model.geom_pos[free_model.geom('floor').id, 2])

    getup_tasks = []
    for trial in GETUP_CMU_WANT:
        bvh_name = f'{trial}.bvh'
        if bvh_name in dev_sources:
            continue
        p_bvh = _fetch_cmu_bvh(trial, cmu_dir, tree_urls)
        if p_bvh is not None:
            getup_tasks.append((f'cmu_{trial}_getup', 'getup', bvh_name, str(p_bvh), str(MODEL), act_template, floor_z, 9.0, False))
        else:
            print(f'[Warn] CMU getup trial unavailable in cmubvh: {trial}', flush=True)

    for cid, grp, fname, rev in GETUP_ACCAD_SPECS:
        if fname in dev_sources:
            raise ValueError(f'Split violation: {fname}')
        p_bvh = accad.get(grp, {}).get(fname)
        if p_bvh is not None:
            getup_tasks.append((cid, 'getup', fname, str(p_bvh), str(MODEL), act_template, floor_z, 9.0, rev))
        else:
            print(f'[Warn] ACCAD getup file missing: {grp}/{fname}', flush=True)

    # Extra transition + stairs + CMU 111_21 roll clips
    extra_tasks = []
    for cid, cat, grp, fname in TRANSITION_ACCAD_SPECS:
        if fname in dev_sources:
            raise ValueError(f'Split violation: {fname}')
        p_bvh = accad.get(grp, {}).get(fname)
        if p_bvh is not None:
            extra_tasks.append((cid, cat, fname, str(p_bvh), str(MODEL), act_template, floor_z, 5.5, False))
        else:
            print(f'[Warn] ACCAD extra file missing: {grp}/{fname}', flush=True)

    stair_candidates = sorted(
        k[:-4] for k in tree_urls
        if k.endswith('.bvh') and (k.startswith('83_') or k.startswith('114_'))
    )[:10]
    for trial in stair_candidates + ['111_21']:
        bvh_name = f'{trial}.bvh'
        if bvh_name in dev_sources:
            continue
        p_bvh = _fetch_cmu_bvh(trial, cmu_dir, tree_urls)
        if p_bvh is not None:
            cat = 'roll' if trial == '111_21' else 'stairs'
            extra_tasks.append((f'cmu_{trial}_{cat}', cat, bvh_name, str(p_bvh), str(MODEL), act_template, floor_z, 6.0, False))

    print(f'[Retarget] getup_tasks={len(getup_tasks)} extra_tasks={len(extra_tasks)} workers={a.workers}', flush=True)
    kept_getup = []
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for cid, cat, bvh_name, res, err in ex.map(_retarget_worker, getup_tasks):
            if res is None:
                print(f'[Getup Skip] {cid} ({bvh_name}): {err}', flush=True)
                continue
            pzs, ups = res['pzs'], res['ups']
            if not (np.isfinite(res['qpos']).all() and np.isfinite(res['qvel']).all()):
                print(f'[Getup Skip] {cid}: nonfinite', flush=True)
                continue
            # If clip rises to standing and then goes back down, trim shortly after highest upright standing
            if float(pzs[-1]) < 0.65 and float(pzs.max()) >= 0.72:
                pk = int(np.argmax(pzs))
                sl = min(len(pzs), pk + 20)
                if sl >= 40:
                    res = {k: v[:sl] for k, v in res.items()}
                    pzs, ups = res['pzs'], res['ups']
            if float(pzs.min()) < 0.50 and float(pzs.max()) >= 0.72 and len(pzs) >= 40:
                kept_getup.append((cid, cat, bvh_name, res))
                print(f'[Getup OK]   {cid:26s} frames={len(pzs):3d} start_pz={pzs[0]:.3f}->end_pz={pzs[-1]:.3f} (min={pzs.min():.3f}, max={pzs.max():.3f}, up={ups[0]:.2f}->{ups[-1]:.2f})', flush=True)
            else:
                print(f'[Getup Drop] {cid:26s} frames={len(pzs):3d} min_pz={pzs.min():.3f} max_pz={pzs.max():.3f} end_pz={pzs[-1]:.3f}', flush=True)

    kept_extra = []
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for cid, cat, bvh_name, res, err in ex.map(_retarget_worker, extra_tasks):
            if res is None:
                print(f'[Extra Skip] {cid} ({bvh_name}): {err}', flush=True)
                continue
            if not (np.isfinite(res['qpos']).all() and np.isfinite(res['qvel']).all()) or len(res['qpos']) < 30:
                continue
            kept_extra.append((cid, cat, bvh_name, res))
            pzs = res['pzs']
            print(f'[Extra OK]   {cid:26s} ({cat:12s}) frames={len(pzs):3d} pz={pzs[0]:.3f}->{pzs[-1]:.3f}', flush=True)

    if not kept_getup:
        raise RuntimeError('No valid get-up clips retargeted!')
    meta_g = _save_bank(a.out_getup, kept_getup, act_template)
    print(f'[Saved] {a.out_getup}: clips={len(meta_g)} frames={sum(m["frames"] for m in meta_g)}', flush=True)

    if kept_extra:
        meta_e = _save_bank(a.out_extra, kept_extra, act_template)
        print(f'[Saved] {a.out_extra}: clips={len(meta_e)} frames={sum(m["frames"] for m in meta_e)}', flush=True)


if __name__ == '__main__':
    main()
