"""Expand `omni_clip_bank.npz` with train-split dance, sport, and martial-arts BVHs,
and build `omni_rsi_templates_v2.npz` (64 walking + 64 diverse dance/sport/MA RSI starts).

Strict split guard: refuses any development/non-train BVH listed in configs/mocap-curriculum-v1.json.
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

import numpy as np

from human_fly.mocap_learning import MODEL
from scripts.harvest_omni_moves import _retarget_worker

EXTRA_BVH_SPECS = [
    # Dance & dynamic turns (train split only)
    ('dance_steps', 'dance', 'cmu-05_11/05_11.bvh'),
    ('leap_walk', 'dance', 'Female1_bvh/Female1_B18_WalkToLeapToWalk.bvh'),
    ('turn_around_180', 'dance', 'Female1_bvh/Female1_B15_WalkTurnAround180.bvh'),
    ('run_turn_135', 'dance', 'Female1_bvh/Female1_C16_RunTurnRight135.bvh'),
    # Sport agility
    ('basketball_shuffle', 'sport', 'cmu-06_01/06_01.bvh'),
    ('run_change_dir', 'sport', 'Male2_bvh/Male2_C17_RunChangeDirection.bvh'),
    ('run_jump_walk', 'sport', 'Male2_bvh/Male2_C19_RunToJumpToWalk.bvh'),
    # Martial arts ducks, 180-deg turns, bounce, crouch, high blocks, jabs
    ('ma_duck_left', 'martial_arts', 'Male2_bvh/Male2_E21_DuckLeft.bvh'),
    ('ma_duck_right', 'martial_arts', 'Male2_bvh/Male2_E22_DuckRight.bvh'),
    ('ma_turn_right_180', 'martial_arts', 'Male2_bvh/Male2_E1_TurnAroundRight.bvh'),
    ('ma_turn_left_180', 'martial_arts', 'Male2_bvh/Male2_E2_TurnAroundLeft.bvh'),
    ('ma_bounce', 'martial_arts', 'Male2_bvh/Male2_E8_Bounce.bvh'),
    ('ma_crouch_ready', 'martial_arts', 'Male2_bvh/Male2_D13_CrouchToReady.bvh'),
    ('ma_block_left_high', 'martial_arts', 'Male2_bvh/Male2_E11_BlockLeftHigh.bvh'),
    ('ma_block_right_high', 'martial_arts', 'Male2_bvh/Male2_E13_BlockRightHigh.bvh'),
    ('ma_jab_left', 'martial_arts', 'Male2_bvh/Male2_E1_JabLeft.bvh'),
    ('ma_jab_right', 'martial_arts', 'Male2_bvh/Male2_E2_JabRight.bvh'),
]


def _safe_retarget_worker(args_tuple):
    cid, cat, bvh_rel, bvh_path_str, model_xml_str, act_template, floor_z = args_tuple
    try:
        _, bvh_name, res = _retarget_worker((cid, Path(bvh_rel).name, bvh_path_str, model_xml_str, act_template, floor_z))
        return cid, cat, bvh_rel, bvh_name, res, None
    except Exception as exc:
        return cid, cat, bvh_rel, Path(bvh_rel).name, None, f'{type(exc).__name__}: {exc}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mocap-root', type=Path, default=Path('/home/mark/tmp/human-fly/mocap-20261104'))
    p.add_argument('--base-bank', type=Path, default=Path('/home/mark/tmp/human-fly/agy/omni_clip_bank.npz'))
    p.add_argument('--base-templates', type=Path, default=Path('/home/mark/tmp/human-fly/agy/omni_templates80.npz'))
    p.add_argument('--out-bank', type=Path, default=Path('/home/mark/tmp/human-fly/agy/omni_clip_bank_v2.npz'))
    p.add_argument('--out-templates', type=Path, default=Path('/home/mark/tmp/human-fly/agy/omni_rsi_templates_v2.npz'))
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--seed', type=int, default=20261213)
    a = p.parse_args()

    decl = json.loads(Path('configs/mocap-curriculum-v1.json').read_text())
    dev_sources = {c['source'] for c in decl['clips'] if c['split'] != 'train'}

    z_base = np.load(a.base_bank, allow_pickle=False)
    base_ranges = json.loads(str(z_base['ranges']))
    for m in base_ranges:
        m.setdefault('category', 'locomotion_omni')
    existing_bvh_names = {m['bvh'] for m in base_ranges}

    z_tpl = np.load(a.base_templates, allow_pickle=False)
    act_template = z_tpl['act'].copy() if z_tpl['act'].ndim == 1 else z_tpl['act'][0].copy()
    walk_qpos = z_tpl['qpos'][:64].copy()
    walk_qvel = z_tpl['qvel'][:64].copy()
    floor_z = float(np.min(z_base['qpos'][:, 2]) * 0.0)  # floor body z is 0.0; verify from omni_templates80/bank
    # Exact floor_z from clip-bank/bank.npz if available, else 0.0
    cb_path = Path('/home/mark/tmp/human-fly/claude/clip-bank/bank.npz')
    if cb_path.exists():
        floor_z = float(np.load(cb_path, allow_pickle=False)['floor'])

    tasks = []
    for cid, cat, bvh_rel in EXTRA_BVH_SPECS:
        bvh_name = Path(bvh_rel).name
        if bvh_name in dev_sources:
            raise RuntimeError(f'Forbidden non-train BVH clip: {cid} ({bvh_name})')
        if bvh_name in existing_bvh_names:
            raise RuntimeError(f'Duplicate BVH clip already in base bank: {cid} ({bvh_name})')
        bp = a.mocap_root / bvh_rel
        if not bp.exists():
            raise FileNotFoundError(f'Missing BVH file: {bp}')
        tasks.append((cid, cat, bvh_rel, str(bp), str(MODEL), act_template, floor_z))

    pose_l = [z_base['pose'].copy()]
    yaw_l = [z_base['yaw'].copy()]
    jnt_l = [z_base['joints'].copy()]
    qp_l = [z_base['qpos'].copy()]
    qv_l = [z_base['qvel'].copy()]
    meta = list(base_ranges)
    cursor = int(len(z_base['qpos']))

    new_clips = []
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for cid, cat, bvh_rel, bvh_name, res, err in ex.map(_safe_retarget_worker, tasks):
            if err is not None:
                print(f'SKIP {cid:22s} ({cat:12s} | {bvh_name}): {err}', flush=True)
                continue
            nf = len(res['qpos'])
            pose_l.append(res['pose'])
            yaw_l.append(res['yaw'])
            jnt_l.append(res['joints'])
            qp_l.append(res['qpos'])
            qv_l.append(res['qvel'])
            meta.append(dict(clip=cid, category=cat, bvh=bvh_name, start=cursor, end=cursor + nf))
            new_clips.append((cid, cat, res['qpos'], res['qvel']))
            cursor += nf
            print(f'OK   {cid:22s} ({cat:12s} | {bvh_name}): {nf} frames ({nf * 0.02:.2f}s)', flush=True)

    if len(new_clips) < 12:
        raise RuntimeError(f'Too few new clips retargeted ({len(new_clips)} < 12)')
    ok_ids = {cid for cid, _, _, _ in new_clips}
    for req in ('dance_steps', 'basketball_shuffle'):
        if req not in ok_ids:
            raise RuntimeError(f'Required clip failed retargeting: {req}')

    a.out_bank.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out_bank,
        pose=np.concatenate(pose_l, axis=0),
        yaw=np.concatenate(yaw_l, axis=0),
        joints=np.concatenate(jnt_l, axis=0),
        qpos=np.concatenate(qp_l, axis=0),
        qvel=np.concatenate(qv_l, axis=0),
        ranges=json.dumps(meta),
    )

    # Sample 64 upright/off-axis RSI frames evenly across all newly added dance/sport/MA clips (z >= 0.72 m)
    rng = np.random.default_rng(a.seed)
    rsi_qp, rsi_qv = [], []
    # 1 frame per round-robin clip until we have 64 upright frames
    candidates = []
    for cid, cat, qp, qv in new_clips:
        valid = np.flatnonzero(qp[:, 2] >= 0.72)
        if len(valid) == 0:
            continue
        candidates.append((cid, cat, qp, qv, valid))
    while len(rsi_qp) < 64:
        for cid, cat, qp, qv, valid in candidates:
            fi = int(rng.choice(valid))
            rsi_qp.append(qp[fi])
            rsi_qv.append(qv[fi])
            if len(rsi_qp) >= 64:
                break

    rsi_qp_arr = np.asarray(rsi_qp[:64], dtype=np.float64)
    rsi_qv_arr = np.asarray(rsi_qv[:64], dtype=np.float64)
    np.savez_compressed(
        a.out_templates,
        qpos=np.concatenate((walk_qpos, rsi_qp_arr), axis=0),
        qvel=np.concatenate((walk_qvel, rsi_qv_arr), axis=0),
        act=act_template.astype(np.float64),
    )

    cats = {}
    for m in meta:
        c = m['category']
        cats[c] = cats.get(c, 0) + 1
    print(f'\nWrote {a.out_bank}: total_clips={len(meta)}, total_frames={cursor}, categories={cats}', flush=True)
    print(f'Wrote {a.out_templates}: walk=64 + rsi_dance_sport_ma=64 -> shape={walk_qpos.shape[0] + rsi_qp_arr.shape[0]}', flush=True)


if __name__ == '__main__':
    main()
