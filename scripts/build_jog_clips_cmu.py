"""Fetch and retarget public CMU straight-line jogging clips (1.60–2.75 m/s).

Saves archives & extracted BVH files to `/home/mark/tmp/human-fly/mocap-cmu-jog/`
and verified MS-Human-700 jogging trajectories to `/home/mark/tmp/human-fly/agy/jog_clips_cmu.npz`.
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
import urllib.request
import zipfile

import mujoco
import numpy as np

from human_fly.free_mocap import BODY
from human_fly.mocap import read_bvh
from human_fly.mocap_learning import MODEL
from human_fly.muscle_mapper import extract_skeleton_structure
from human_fly.retarget import LANDMARKS
from scripts.harvest_omni_moves import retarget_bvh_to_free_root

CMU_COMMIT = '3bc9c75c481ac6e622f3c378369b293d8de9be45'
RAW_BASE = f'https://raw.githubusercontent.com/Shriinivas/cmubvh/{CMU_COMMIT}'
TREE_API = f'https://api.github.com/repos/Shriinivas/cmubvh/git/trees/{CMU_COMMIT}?recursive=1'

CANDIDATE_JOG_IDS = [
    '02_03', '16_35', '16_36', '16_37', '16_38', '16_39', '16_40',
    '16_42', '16_43', '16_44', '16_51', '16_52', '35_17', '35_18',
]
BACKUP_JOG_IDS = (
    ['09_04', '09_05', '09_06']
    + [f'16_{i:02d}' for i in range(37, 59) if f'16_{i:02d}' not in CANDIDATE_JOG_IDS]
    + [f'35_{i:02d}' for i in range(22, 27)]
    + ['38_03', '38_04', '143_01']
)


def _download_bytes(url: str, max_bytes: int = 30_000_000) -> bytes:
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
        if name.lower().endswith(('.zip', '.bvh')):
            out[name] = f'{RAW_BASE}/{p}'
    return out


def fetch_cmu_bvhs(clip_ids: list[str], mocap_dir: Path, tree_urls: dict[str, str] | None = None) -> tuple[dict[str, Path], dict[str, str]]:
    mocap_dir.mkdir(parents=True, exist_ok=True)
    if tree_urls is None:
        tree_urls = _resolve_urls_from_tree()
    bvh_paths: dict[str, Path] = {}
    for cid in clip_ids:
        bvh_name = f'{cid}.bvh'
        out_bvh = mocap_dir / bvh_name
        if out_bvh.exists():
            bvh_paths[cid] = out_bvh
            continue
        zip_name = f'{cid}.zip'
        zip_path = mocap_dir / zip_name
        if zip_name in tree_urls:
            if not zip_path.exists():
                zip_path.write_bytes(_download_bytes(tree_urls[zip_name]))
            with zipfile.ZipFile(zip_path) as zf:
                members = [m for m in zf.infolist() if m.filename.lower().endswith('.bvh')]
                if not members:
                    continue
                out_bvh.write_bytes(zf.read(members[0]))
            bvh_paths[cid] = out_bvh
        elif bvh_name in tree_urls:
            out_bvh.write_bytes(_download_bytes(tree_urls[bvh_name]))
            bvh_paths[cid] = out_bvh
    return bvh_paths, tree_urls


def _retarget_worker(args_tuple):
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


def _measure_clip_metrics(
    qpos: np.ndarray,
    qvel: np.ndarray,
    model: mujoco.MjModel,
    ids: dict[str, int],
    fl_z: float,
) -> tuple[dict, np.ndarray]:
    d = mujoco.MjData(model)
    n = len(qpos)
    vfs, vls, wys, yaws, flights, elbs, abd_r, abd_l = [], [], [], [], [], [], [], []
    for fi in range(n):
        mujoco.mj_resetData(model, d)
        d.qpos[:] = qpos[fi]
        d.qvel[:] = qvel[fi]
        mujoco.mj_forward(model, d)
        R = d.xmat[ids['pelvis']].reshape(3, 3)
        hx, hy = float(R[0, 0]), float(R[1, 0])
        hn = float(np.hypot(hx, hy)) + 1e-9
        ch, sh = hx / hn, hy / hn
        vf = ch * float(d.qvel[0]) + sh * float(d.qvel[1])
        vl = -sh * float(d.qvel[0]) + ch * float(d.qvel[1])
        vfs.append(vf)
        vls.append(abs(vl))
        wys.append(abs(float(d.qvel[5])))
        yaws.append(float(np.arctan2(hy, hx)))
        r_off = min(float(d.xpos[ids['toes_r'], 2]) - fl_z, float(d.xpos[ids['calcn_r'], 2]) - fl_z) > 0.042
        l_off = min(float(d.xpos[ids['toes_l'], 2]) - fl_z, float(d.xpos[ids['calcn_l'], 2]) - fl_z) > 0.042
        flights.append(1.0 if (r_off and l_off) else 0.0)
        elbs.append(0.5 * (float(d.qpos[ids['elb_r']]) + float(d.qpos[ids['elb_l']])))
        vr = d.xpos[ids['uln_r']] - d.xpos[ids['hum_r']]
        vl_arm = d.xpos[ids['uln_l']] - d.xpos[ids['hum_l']]
        out_r = -(-sh * float(vr[0]) + ch * float(vr[1]))
        out_l = -sh * float(vl_arm[0]) + ch * float(vl_arm[1])
        abd_r.append(float(np.degrees(np.arctan2(out_r, max(0.05, -float(vr[2]))))))
        abd_l.append(float(np.degrees(np.arctan2(out_l, max(0.05, -float(vl_arm[2]))))))
    vf_arr = np.asarray(vfs, dtype=np.float64)
    disp = float(np.hypot(qpos[-1, 0] - qpos[0, 0], qpos[-1, 1] - qpos[0, 1]))
    path_len = float(np.sum(np.hypot(np.diff(qpos[:, 0]), np.diff(qpos[:, 1])))) if n > 1 else 0.0
    straightness = disp / max(1e-6, path_len)
    path_ang = float(np.arctan2(qpos[-1, 1] - qpos[0, 1], qpos[-1, 0] - qpos[0, 0]))
    yaw_arr = np.asarray(yaws, dtype=np.float64)
    hdg_err_deg = float(np.degrees(np.abs(np.arctan2(np.sin(yaw_arr - path_ang), np.cos(yaw_arr - path_ang))).mean()))
    sh_span = max(
        float(np.percentile(abd_r, 95) - np.percentile(abd_r, 5)),
        float(np.percentile(abd_l, 95) - np.percentile(abd_l, 5)),
    )
    metrics = dict(
        frames=n,
        duration_s=round(n * 0.02, 2),
        vf_mean=round(float(vf_arr.mean()), 3),
        vf_p50=round(float(np.median(vf_arr)), 3),
        vf_max=round(float(vf_arr.max()), 3),
        vl_abs_mean=round(float(np.mean(vls)), 3),
        wy_abs_mean=round(float(np.mean(wys)), 3),
        straightness=round(straightness, 4),
        hdg_err_deg=round(hdg_err_deg, 1),
        flight_frac=round(float(np.mean(flights)), 3),
        elb_mean=round(float(np.mean(elbs)), 3),
        sh_abd_span=round(sh_span, 1),
    )
    return metrics, vf_arr


def _longest_jog_window(vf_arr: np.ndarray, lo: float = 1.45, hi: float = 2.85, min_len: int = 40) -> tuple[int, int] | None:
    mask = (vf_arr >= lo) & (vf_arr <= hi)
    best_s, best_e = 0, 0
    cur_s = None
    for i, ok in enumerate(mask):
        if ok and cur_s is None:
            cur_s = i
        elif not ok and cur_s is not None:
            if (i - cur_s) > (best_e - best_s):
                best_s, best_e = cur_s, i
            cur_s = None
    if cur_s is not None and (len(mask) - cur_s) > (best_e - best_s):
        best_s, best_e = cur_s, len(mask)
    if (best_e - best_s) >= min_len:
        return best_s, best_e
    return None


def _passes_jog_filter(m: dict) -> bool:
    return (
        1.65 <= m['vf_mean'] <= 2.70
        and m['flight_frac'] >= 0.14
        and m['elb_mean'] >= 1.15
        and m['straightness'] >= 0.96
        and m['hdg_err_deg'] <= 25.0
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mocap-dir', type=Path, default=Path('/home/mark/tmp/human-fly/mocap-cmu-jog'))
    p.add_argument('--templates', type=Path, default=Path('/home/mark/tmp/human-fly/agy/omni_rsi_templates_v2.npz'))
    p.add_argument('--out', type=Path, default=Path('/home/mark/tmp/human-fly/agy/jog_clips_cmu.npz'))
    p.add_argument('--max-seconds', type=float, default=8.0)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()

    zt = np.load(a.templates, allow_pickle=False)
    act_template = zt['act'].copy() if zt['act'].ndim == 1 else zt['act'][0].copy()
    free_model = mujoco.MjModel.from_binary_path(str(BODY))
    fl_z = float(free_model.geom_pos[free_model.geom('floor').id, 2])
    st = extract_skeleton_structure(free_model)
    ids = dict(
        pelvis=int(free_model.body('pelvis').id),
        toes_r=int(free_model.body('toes_r').id),
        calcn_r=int(free_model.body('calcn_r').id),
        toes_l=int(free_model.body('toes_l').id),
        calcn_l=int(free_model.body('calcn_l').id),
        hum_r=int(free_model.body('humerus_r').id),
        hum_l=int(free_model.body('humerus_l').id),
        uln_r=int(free_model.body('ulna_r').id),
        uln_l=int(free_model.body('ulna_l').id),
        elb_r=int(st.indep_qpos_idx[st.indep_names.index('elbow_flexion_r')]),
        elb_l=int(st.indep_qpos_idx[st.indep_names.index('elbow_flexion_l')]),
    )

    bvh_paths, tree_urls = fetch_cmu_bvhs(CANDIDATE_JOG_IDS, a.mocap_dir)
    kept_pose, kept_yaw, kept_jnt, kept_qp, kept_qv, meta = [], [], [], [], [], []
    cursor = 0

    def _process_batch(paths_map: dict[str, Path]):
        nonlocal cursor
        if not paths_map:
            return
        tasks = [
            (cid, f'{cid}.bvh', str(paths_map[cid]), str(MODEL), act_template, fl_z, a.max_seconds)
            for cid in paths_map
        ]
        with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
            for cid, bvh_name, res in ex.map(_retarget_worker, tasks):
                raw = read_bvh(str(paths_map[cid]))
                m_full, vf_arr = _measure_clip_metrics(res['qpos'], res['qvel'], free_model, ids, fl_z)
                print(f'[Jog Candidate] {cid} ({raw.duration:.2f}s) full={json.dumps(m_full)}', flush=True)
                seg_slice = None
                m_use = m_full
                if _passes_jog_filter(m_full):
                    seg_slice = slice(0, len(res['qpos']))
                else:
                    win = _longest_jog_window(vf_arr, lo=1.45, hi=2.85, min_len=40)
                    if win is not None:
                        s_w, e_w = win
                        m_win, _ = _measure_clip_metrics(res['qpos'][s_w:e_w], res['qvel'][s_w:e_w], free_model, ids, fl_z)
                        print(f'[Jog Trim]      {cid}[{s_w}:{e_w}] win={json.dumps(m_win)}', flush=True)
                        if _passes_jog_filter(m_win):
                            seg_slice = slice(s_w, e_w)
                            m_use = m_win
                if seg_slice is None:
                    continue
                q_seg = res['qpos'][seg_slice]
                nf = len(q_seg)
                kept_pose.append(res['pose'][seg_slice])
                kept_yaw.append(res['yaw'][seg_slice])
                kept_jnt.append(res['joints'][seg_slice])
                kept_qp.append(q_seg)
                kept_qv.append(res['qvel'][seg_slice])
                meta.append(dict(
                    clip=f'cmu_{cid}_jog',
                    category='jog',
                    bvh=bvh_name,
                    start=cursor,
                    end=cursor + nf,
                    **m_use,
                ))
                cursor += nf

    _process_batch(bvh_paths)
    if len(meta) < 2 or cursor < 120:
        print(f'[Jog Fallback] Only {len(meta)} clips ({cursor} frames) kept; checking backup CMU IDs...', flush=True)
        bvh_backup, _ = fetch_cmu_bvhs(BACKUP_JOG_IDS, a.mocap_dir, tree_urls=tree_urls)
        _process_batch(bvh_backup)

    if len(meta) < 2 or cursor < 80:
        raise RuntimeError(f'Insufficient clean jog clips kept: clips={len(meta)}, frames={cursor}')

    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out,
        pose=np.concatenate(kept_pose, axis=0),
        yaw=np.concatenate(kept_yaw, axis=0),
        joints=np.concatenate(kept_jnt, axis=0),
        qpos=np.concatenate(kept_qp, axis=0),
        qvel=np.concatenate(kept_qv, axis=0),
        act=act_template,
        ranges=json.dumps(meta),
    )
    print(f'[Jog Output] Saved {len(meta)} clips ({cursor} total frames) to {a.out}', flush=True)
    for row in meta:
        print(f'[Jog Kept]   {json.dumps(row)}', flush=True)


if __name__ == '__main__':
    main()
