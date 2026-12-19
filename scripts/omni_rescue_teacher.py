"""Closed-loop Reactive Omni-Clip Search Teacher built on FlyWire tracker-01774.

Uses ReferenceStudent (tracker-01774.pt + graph-bal2x) over 24 retargeted Male2
human recovery clips (omni_clip_bank.npz) paired with best_j (CommonStudent) for
nominal forward walking and post-recovery handoff.

Modes:
  --mode probe-v2      Read-only ceiling diagnostic on the 20 v2 selection mixed cases.
  --mode harvest-train Harvest surviving training-mirror mixed recoveries + best_j
                       back/lateral anchors into an .npz dataset for sver=10 distillation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from human_fly.common_evaluation import DT, HORIZON, failure_outcome, schedule
from human_fly.common_students import TEMPORAL_MEM_DIM, causal_delta_step
from human_fly.disturbances import FallMonitor
from human_fly.free_mocap import BODY, PREPARED, physical_state
from human_fly.mocap_learning import rate_command
from human_fly.reference_features import FUTURE, ReferenceStudent, policy_features, pose
from human_fly.retarget import LANDMARKS
from scripts.gpu_dapg import load_graph_student
from scripts.review_sampler import training_case

KEY_RECOVERY_CLIPS = (
    'quick_retreat',
    'retreat',
    'walk_back_stop_fwd',
    'run_back_stop_fwd',
    'stand_to_run_back',
    'rev_teacher_walk',
    'turn_left_90',
    'turn_right_90',
    'ma_sidestep_left',
    'ma_sidestep_right',
    'dodge_left',
    'dodge_right',
)


def _bestj_pre_tanh_and_next_mem(student, raw_t: torch.Tensor, hidden_t: torch.Tensor):
    x = student.normalize(raw_t)
    d_feat, next_mem = causal_delta_step(x, hidden_t)
    readout = student.core.graph_features(x, temporal=d_feat)
    u = student.core.base_commands_pre_tanh(x, readout)
    return u, d_feat, next_mem


def _step_mujoco_batch(args):
    model, sims, idxs, acts, body_id, thoracic_id, pelvis_id = args
    for k, i in enumerate(idxs):
        s = sims[i]
        tc = round((s['d'].time - s['t0']) / DT)
        if s['ff'] is not None or not (0 <= tc < len(s['sf'])):
            bid, frc = thoracic_id, np.zeros(3)
        else:
            bid, frc = body_id[s['sb'][tc]], s['sf'][tc]
        s['d'].xfrc_applied[:] = 0.0
        s['d'].xfrc_applied[bid, :3] = frc
        s['d'].ctrl[:] = 1.0 / (1.0 + np.exp(-5.0 * (np.clip(acts[k], -1.0, 1.0) - 0.5)))
        mujoco.mj_step(model, s['d'], nstep=10)
        mujoco.mj_getState(model, s['d'], s['buf'], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_setState(model, s['v'], s['buf'], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_fwdPosition(model, s['v'])
        mujoco.mj_fwdVelocity(model, s['v'])
        s['mon'].sample()
        s['tick'] += 1
        if s['ff'] is None and (s['mon'].first is not None or s['v'].xpos[pelvis_id, 2] < 0.4):
            s['ff'] = float(s['d'].time - s['t0'])
            s['fft'] = s['tick']


class ClipBankGPU:
    def __init__(self, path: Path, dev: torch.device):
        with np.load(path) as z:
            self.pose = torch.from_numpy(z['pose'].astype(np.float32)).to(dev)
            self.yaw = torch.from_numpy(z['yaw'].astype(np.float32)).to(dev)
            self.joints = torch.from_numpy(z['joints'].astype(np.float32)).to(dev)
            ranges = json.loads(str(z['ranges']))
        self.clips = {}
        self.clip_names = []
        for r in ranges:
            nm = r['clip']
            st, en = int(r['start']), int(r['end'])
            self.clips[nm] = dict(name=nm, start=st, end=en, length=en - st)
            self.clip_names.append(nm)
        self.specs = [(nm, 45) for nm in self.clip_names] + [
            (nm, 75) for nm in KEY_RECOVERY_CLIPS if nm in self.clips
        ]


def _make_branch(model, d_src, hidden_src, tick_src, t0_src, sf, sb, body_id):
    pelvis_id = body_id['pelvis']
    d = mujoco.MjData(model)
    v = mujoco.MjData(model)
    buf = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(model, d_src, buf, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_setState(model, d, buf, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_fwdPosition(model, d)
    mujoco.mj_fwdVelocity(model, d)
    mujoco.mj_setState(model, v, buf, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_fwdPosition(model, v)
    mujoco.mj_fwdVelocity(model, v)
    mon = FallMonitor(SimpleNamespace(model=model, data=v, pelvis_id=pelvis_id))
    mon.sample()
    return dict(
        d=d, v=v, buf=buf, mon=mon, sf=sf, sb=sb, t0=t0_src,
        tick=tick_src, ff=None, fft=None, hidden=hidden_src.clone(),
    )


def _snapshot_state(model, s):
    buf = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(model, s['d'], buf, mujoco.mjtState.mjSTATE_INTEGRATION)
    return dict(buf=buf, tick=s['tick'], hidden=s['hidden'].clone())


def _restore_state(model, s, snap, pelvis_id):
    mujoco.mj_setState(model, s['d'], snap['buf'], mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_fwdPosition(model, s['d'])
    mujoco.mj_fwdVelocity(model, s['d'])
    mujoco.mj_setState(model, s['v'], snap['buf'], mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_fwdPosition(model, s['v'])
    mujoco.mj_fwdVelocity(model, s['v'])
    s['mon'] = FallMonitor(SimpleNamespace(model=model, data=s['v'], pelvis_id=pelvis_id))
    s['mon'].sample()
    s['tick'] = snap['tick']
    s['ff'] = None
    s['fft'] = None
    s['hidden'] = snap['hidden'].clone()


def _probe_bestj_lookahead(
    model, main_s, best_j, key_ids, cmd, body_id, gi, dev, lookahead=150, yaw_thresh_deg=35.0,
):
    pelvis_id = body_id['pelvis']
    thoracic_id = body_id['thoracic1']
    b = _make_branch(model, main_s['d'], main_s['hidden'], main_s['tick'], main_s['t0'], main_s['sf'], main_s['sb'], body_id)
    n_ticks = min(lookahead, HORIZON - b['tick'])
    max_yaw_rad = 0.0
    for _ in range(n_ticks):
        raw_np = np.r_[physical_state(model, b['v'], key_ids), cmd].astype(np.float32)
        raw_t = torch.from_numpy(raw_np)[None].to(dev)
        with torch.inference_mode():
            u, _, b['hidden'] = _bestj_pre_tanh_and_next_mem(best_j, raw_t, b['hidden'])
            act_np = torch.tanh(u)[0, gi].detach().cpu().numpy()
        _step_mujoco_batch((model, [b], [0], act_np[None], body_id, thoracic_id, pelvis_id))
        rot = b['v'].xmat[pelvis_id].reshape(3, 3)
        yaw = abs(math.atan2(float(rot[1, 0]), float(rot[0, 0])))
        max_yaw_rad = max(max_yaw_rad, yaw)
        if b['ff'] is not None:
            return False, b['tick'], math.degrees(max_yaw_rad)
    return (math.degrees(max_yaw_rad) < yaw_thresh_deg), b['tick'], math.degrees(max_yaw_rad)


def _search_branches(
    model, snap_branch, main_s, best_j, tracker, bank: ClipBankGPU,
    key_ids, marker_ids, cmd, floor_z, body_id, gi, dev, pool, lookahead=150,
):
    pelvis_id = body_id['pelvis']
    thoracic_id = body_id['thoracic1']
    future_t = torch.tensor(FUTURE, device=dev, dtype=torch.long)

    # Sync temp env to snap_branch to read initial joints and yaw
    tmp = _make_branch(model, main_s['d'], snap_branch['hidden'], snap_branch['tick'], main_s['t0'], main_s['sf'], main_s['sb'], body_id)
    _restore_state(model, tmp, snap_branch, pelvis_id)
    joints0 = torch.from_numpy(tmp['d'].qpos[7:].copy().astype(np.float32)).to(dev)
    rot0 = tmp['v'].xmat[pelvis_id].reshape(3, 3)
    yaw0 = math.atan2(float(rot0[1, 0]), float(rot0[0, 0]))

    nb = len(bank.specs)
    branches = []
    meta = []
    for clip_nm, t_track in bank.specs:
        c = bank.clips[clip_nm]
        margin = max(20, t_track + 12)
        search_end = max(1, c['length'] - margin)
        clip_j = bank.joints[c['start']:c['start'] + search_end]
        f0 = int(torch.argmin((clip_j - joints0[None]).square().sum(dim=1)))
        yaw_off = yaw0 - float(bank.yaw[c['start'] + f0])
        branches.append(
            _make_branch(
                model, tmp['d'], snap_branch['hidden'], snap_branch['tick'],
                main_s['t0'], main_s['sf'], main_s['sb'], body_id,
            )
        )
        meta.append(dict(
            clip=clip_nm, t_track=t_track, start=c['start'], end=c['end'],
            f0=f0, yaw_off=yaw_off, up_sum=0.0, n_steps=0, final_yaw=yaw0, final_verr=9.9,
        ))

    n_ticks = min(lookahead, HORIZON - snap_branch['tick'])
    active = list(range(nb))
    with torch.inference_mode():
        for t_rel in range(n_ticks):
            if not active:
                break
            obs_batch = torch.from_numpy(
                np.stack([np.r_[physical_state(model, branches[i]['v'], key_ids), cmd].astype(np.float32) for i in active])
            ).to(dev)
            hid_batch = torch.cat([branches[i]['hidden'] for i in active], dim=0)
            u_bj, _, next_hids = _bestj_pre_tanh_and_next_mem(best_j, obs_batch, hid_batch)

            trk_pos = [k for k, i in enumerate(active) if t_rel < meta[i]['t_track']]
            u_cmd = u_bj.clone()
            if trk_pos:
                trk_idx = [active[k] for k in trk_pos]
                markers_t = torch.from_numpy(np.stack([branches[i]['v'].xpos[marker_ids] for i in trk_idx]).astype(np.float32)).to(dev)
                xmat_t = torch.from_numpy(np.stack([branches[i]['v'].xmat[pelvis_id] for i in trk_idx]).astype(np.float32)).to(dev)
                vel_t = torch.from_numpy(np.stack([branches[i]['d'].qvel[:3] for i in trk_idx]).astype(np.float32)).to(dev)
                qj_t = torch.from_numpy(np.stack([branches[i]['d'].qpos[7:] for i in trk_idx]).astype(np.float32)).to(dev)
                sim_yaw, sim_pose = pose(markers_t, xmat_t, vel_t, floor_z)
                rows_list = []
                yoff_list = []
                for i in trk_idx:
                    m = meta[i]
                    r_idx = torch.clamp(m['start'] + m['f0'] + t_rel + future_t, max=m['end'] - 1)
                    rows_list.append(r_idx)
                    yoff_list.append(m['yaw_off'])
                rows_t = torch.stack(rows_list, dim=0)
                yoff_t = torch.tensor(yoff_list, device=dev, dtype=torch.float32)
                ref = policy_features(bank.pose, bank.yaw, bank.joints, rows_t, sim_yaw - yoff_t, sim_pose, qj_t)
                u_trk = tracker.pre_tanh(obs_batch[trk_pos], ref)
                u_cmd[trk_pos] = u_trk

            for k, i in enumerate(active):
                branches[i]['hidden'] = next_hids[k:k + 1]
                m = meta[i]
                rot = branches[i]['v'].xmat[pelvis_id].reshape(3, 3)
                m['up_sum'] += float(rot[2, 2])
                m['n_steps'] += 1
                m['final_yaw'] = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
                vx, vy = float(branches[i]['d'].qvel[0]), float(branches[i]['d'].qvel[1])
                m['final_verr'] = math.hypot(vx - 1.0, vy)

            act_np = torch.tanh(u_cmd)[:, gi].detach().cpu().numpy()
            chunks = []
            nw = 8
            step_sz = max(1, (len(active) + nw - 1) // nw)
            for s0 in range(0, len(active), step_sz):
                sub = list(range(s0, min(len(active), s0 + step_sz)))
                chunks.append((model, branches, [active[k] for k in sub], act_np[sub], body_id, thoracic_id, pelvis_id))
            list(pool.map(_step_mujoco_batch, chunks))
            active = [i for i in active if branches[i]['ff'] is None]

    best_idx = 0
    best_score = None
    for i in range(nb):
        b = branches[i]
        m = meta[i]
        surv = (b['ff'] is None)
        mean_up = m['up_sum'] / max(1, m['n_steps'])
        sc = (int(surv), m['n_steps'], mean_up - 0.4 * abs(m['final_yaw']) - 0.15 * m['final_verr'])
        if best_score is None or sc > best_score:
            best_score = sc
            best_idx = i

    bm = meta[best_idx]
    bb = branches[best_idx]
    return dict(
        survived=(bb['ff'] is None),
        clip=bm['clip'],
        t_track=bm['t_track'],
        start=bm['start'],
        end=bm['end'],
        f0=bm['f0'],
        yaw_off=bm['yaw_off'],
        score=best_score,
    )


def solve_episode(
    model, case, init_state, best_j, tracker, bank: ClipBankGPU,
    key_ids, marker_ids, cmd, floor_z, body_id, gi, dev, pool, record_frames=False,
):
    pelvis_id = body_id['pelvis']
    thoracic_id = body_id['thoracic1']
    future_t = torch.tensor(FUTURE, device=dev, dtype=torch.long)
    sf, sb = schedule(case)

    d, v = mujoco.MjData(model), mujoco.MjData(model)
    buf = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_resetData(model, d)
    if isinstance(init_state, dict):
        d.qpos[:] = init_state['qpos']
        d.qvel[:] = init_state['qvel']
        d.act[:] = init_state['act']
        d.xfrc_applied[:] = 0.0
        mujoco.mj_forward(model, d)
    else:
        mujoco.mj_setState(model, d, init_state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(model, d)
    mujoco.mj_getState(model, d, buf, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_setState(model, v, buf, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_fwdPosition(model, v)
    mujoco.mj_fwdVelocity(model, v)
    mon = FallMonitor(SimpleNamespace(model=model, data=v, pelvis_id=pelvis_id))
    mon.sample()

    main_s = dict(
        d=d, v=v, buf=buf, mon=mon, sf=sf, sb=sb, t0=float(d.time),
        tick=0, ff=None, fft=None, hidden=torch.zeros((1, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32),
    )

    min_fx, max_sp, max_xo, max_yaw = 999.0, 0.0, -999.0, 0.0
    def _track_geom():
        nonlocal min_fx, max_sp, max_xo, max_yaw
        if main_s['fft'] is not None:
            return
        xp = main_s['v'].xpos
        pv = xp[pelvis_id]
        rot = main_s['v'].xmat[pelvis_id].reshape(3, 3)
        ch, sh = float(rot[0, 0]), float(rot[1, 0])
        hn = max(1e-6, (ch * ch + sh * sh) ** 0.5)
        ch /= hn
        sh /= hn
        max_yaw = max(max_yaw, abs(float(np.degrees(np.arctan2(sh, ch)))))
        for k_nm in ('toes_r', 'toes_l', 'calcn_r', 'calcn_l'):
            ft = xp[body_id[k_nm]]
            min_fx = min(min_fx, ch * float(ft[0] - pv[0]) + sh * float(ft[1] - pv[1]))
        hr, hl = xp[body_id['proximal_row_r']], xp[body_id['proximal_row_l']]
        max_sp = max(max_sp, -(-sh * float(hr[0] - pv[0]) + ch * float(hr[1] - pv[1])) + (-sh * float(hl[0] - pv[0]) + ch * float(hl[1] - pv[1])))
        cr, cl = xp[body_id['calcn_r']], xp[body_id['calcn_l']]
        max_xo = max(max_xo, (-sh * float(cr[0] - pv[0]) + ch * float(cr[1] - pv[1])) - (-sh * float(cl[0] - pv[0]) + ch * float(cl[1] - pv[1])))

    def _step_bestj_one():
        raw_np = np.r_[physical_state(model, main_s['v'], key_ids), cmd].astype(np.float32)
        raw_t = torch.from_numpy(raw_np)[None].to(dev)
        with torch.inference_mode():
            u_bj, d_feat, next_hid = _bestj_pre_tanh_and_next_mem(best_j, raw_t, main_s['hidden'])
            act_np = torch.tanh(u_bj)[0, gi].detach().cpu().numpy()
        main_s['hidden'] = next_hid
        _step_mujoco_batch((model, [main_s], [0], act_np[None], body_id, thoracic_id, pelvis_id))
        _track_geom()
        return raw_np, d_feat[0].detach().cpu().numpy(), u_bj[0].detach().cpu().numpy()

    def _step_tracker_one(win, t_rel):
        raw_np = np.r_[physical_state(model, main_s['v'], key_ids), cmd].astype(np.float32)
        raw_t = torch.from_numpy(raw_np)[None].to(dev)
        with torch.inference_mode():
            u_bj, d_feat, next_hid = _bestj_pre_tanh_and_next_mem(best_j, raw_t, main_s['hidden'])
            markers_t = torch.from_numpy(main_s['v'].xpos[marker_ids][None].astype(np.float32)).to(dev)
            xmat_t = torch.from_numpy(main_s['v'].xmat[pelvis_id][None].astype(np.float32)).to(dev)
            vel_t = torch.from_numpy(main_s['d'].qvel[:3][None].astype(np.float32)).to(dev)
            qj_t = torch.from_numpy(main_s['d'].qpos[7:][None].astype(np.float32)).to(dev)
            sim_yaw, sim_pose = pose(markers_t, xmat_t, vel_t, floor_z)
            rows_t = torch.clamp(win['start'] + win['f0'] + t_rel + future_t, max=win['end'] - 1)[None]
            ref = policy_features(
                bank.pose, bank.yaw, bank.joints, rows_t,
                sim_yaw - float(win['yaw_off']), sim_pose, qj_t,
            )
            u_trk = tracker.pre_tanh(raw_t, ref)
            act_np = torch.tanh(u_trk)[0, gi].detach().cpu().numpy()
        main_s['hidden'] = next_hid
        _step_mujoco_batch((model, [main_s], [0], act_np[None], body_id, thoracic_id, pelvis_id))
        _track_geom()
        return raw_np, d_feat[0].detach().cpu().numpy(), u_trk[0].detach().cpu().numpy(), u_bj[0].detach().cpu().numpy()

    pulses = sorted(case.get('pulses', []), key=lambda p: int(p['start_tick']))
    pulse_ticks = [int(p['start_tick']) for p in pulses]
    pulse_idx = 0
    branch_logs = []
    recorded = []
    last_safe_snap = _snapshot_state(model, main_s)
    last_branch_tick = 0

    while main_s['ff'] is None and main_s['tick'] < HORIZON:
        cur_t = main_s['tick']
        while pulse_idx < len(pulse_ticks) and pulse_ticks[pulse_idx] < cur_t:
            pulse_idx += 1

        trigger_search = False
        is_pulse = (pulse_idx < len(pulse_ticks) and cur_t == pulse_ticks[pulse_idx])
        if is_pulse:
            ok_bj, _, _ = _probe_bestj_lookahead(model, main_s, best_j, key_ids, cmd, body_id, gi, dev, lookahead=150)
            if ok_bj:
                pulse_idx += 1
                last_safe_snap = _snapshot_state(model, main_s)
            else:
                # Roll forward 6 ticks into pulse onset before branching
                for _ in range(min(6, HORIZON - main_s['tick'])):
                    _step_bestj_one()
                    if main_s['ff'] is not None:
                        break
                pulse_idx += 1
                if main_s['ff'] is None and main_s['tick'] < HORIZON:
                    snap_b = _snapshot_state(model, main_s)
                    trigger_search = True
                else:
                    break
        else:
            if cur_t - last_safe_snap['tick'] >= 20:
                last_safe_snap = _snapshot_state(model, main_s)
            _step_bestj_one()
            # Late fall between pulses: rewind up to 35 ticks to trigger rescue search
            if main_s['ff'] is not None and main_s['tick'] > last_branch_tick + 12:
                rewind_t = max(last_branch_tick + 1, main_s['tick'] - 35)
                if last_safe_snap['tick'] <= rewind_t and main_s['tick'] - last_safe_snap['tick'] <= 55:
                    _restore_state(model, main_s, last_safe_snap, pelvis_id)
                    snap_b = _snapshot_state(model, main_s)
                    trigger_search = True

        if not trigger_search:
            continue

        last_branch_tick = snap_b['tick']
        win = _search_branches(
            model, snap_b, main_s, best_j, tracker, bank,
            key_ids, marker_ids, cmd, floor_z, body_id, gi, dev, pool, lookahead=150,
        )
        branch_logs.append(dict(tick=snap_b['tick'], clip=win['clip'], t_track=win['t_track'], surv150=win['survived']))

        next_p = None
        for pt in pulse_ticks:
            if pt > snap_b['tick']:
                next_p = pt
                break
        t_exec = win['t_track']
        if next_p is not None and next_p - snap_b['tick'] < t_exec:
            t_exec = max(1, next_p - snap_b['tick'])
        t_exec = min(t_exec, HORIZON - snap_b['tick'])

        branch_recs = []
        for t_rel in range(t_exec):
            if main_s['ff'] is not None or main_s['tick'] >= HORIZON:
                break
            r_np, d_np, u_t, u_b = _step_tracker_one(win, t_rel)
            if record_frames and main_s['ff'] is None:
                branch_recs.append((r_np, d_np, u_t, u_b))

        # Record post-tracking handoff ticks [t_exec .. t_exec + 25] under best_j (unless next pulse stops early)
        handoff_len = min(25, HORIZON - main_s['tick'])
        if next_p is not None:
            handoff_len = min(handoff_len, max(0, next_p - main_s['tick']))
        for _ in range(handoff_len):
            if main_s['ff'] is not None or main_s['tick'] >= HORIZON:
                break
            r_np, d_np, u_b = _step_bestj_one()
            if record_frames and main_s['ff'] is None:
                branch_recs.append((r_np, d_np, u_b, u_b))

        if record_frames and win['survived'] and main_s['ff'] is None and branch_recs:
            recorded.extend(branch_recs)
        last_safe_snap = _snapshot_state(model, main_s)

    out = failure_outcome(main_s['ff'], None, main_s['tick'] * DT, HORIZON * DT)
    t_end = HORIZON * DT if main_s['ff'] is None else float(main_s['ff'])
    return dict(
        id=case['id'], condition=case['condition'], survived=(not out['event']),
        reason=out['reason'], t_end=round(t_end, 2),
        foot_x=round(min_fx, 3), span=round(max_sp, 3), xover=round(max_xo, 3), yaw=round(max_yaw, 1),
        branches=branch_logs,
    ), recorded


def _run_anchor_episode(model, case, init_tpl, best_j, key_ids, cmd, body_id, gi, dev):
    pelvis_id = body_id['pelvis']
    thoracic_id = body_id['thoracic1']
    sf, sb = schedule(case)
    d, v = mujoco.MjData(model), mujoco.MjData(model)
    buf = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_resetData(model, d)
    d.qpos[:] = init_tpl['qpos']
    d.qvel[:] = init_tpl['qvel']
    d.act[:] = init_tpl['act']
    d.xfrc_applied[:] = 0.0
    mujoco.mj_forward(model, d)
    mujoco.mj_getState(model, d, buf, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_setState(model, v, buf, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_fwdPosition(model, v)
    mujoco.mj_fwdVelocity(model, v)
    mon = FallMonitor(SimpleNamespace(model=model, data=v, pelvis_id=pelvis_id))
    mon.sample()
    s = dict(d=d, v=v, buf=buf, mon=mon, sf=sf, sb=sb, t0=float(d.time), tick=0, ff=None, fft=None)
    hid = torch.zeros((1, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)
    pulse_ticks = [int(p['start_tick']) for p in case.get('pulses', [])]
    recs = []
    for t in range(HORIZON):
        raw_np = np.r_[physical_state(model, v, key_ids), cmd].astype(np.float32)
        raw_t = torch.from_numpy(raw_np)[None].to(dev)
        with torch.inference_mode():
            u_bj, d_feat, hid = _bestj_pre_tanh_and_next_mem(best_j, raw_t, hid)
            g = getattr(best_j.core, '_last_sk_gate', None)
            g_val = float(g[0, 0]) if g is not None else 0.0
            act_np = torch.tanh(u_bj)[0, gi].detach().cpu().numpy()
        near_pulse = any(-5 <= (t - pt) <= 180 for pt in pulse_ticks)
        if g_val > 0.01 or near_pulse:
            recs.append((raw_np, d_feat[0].detach().cpu().numpy(), u_bj[0].detach().cpu().numpy()))
        _step_mujoco_batch((model, [s], [0], act_np[None], body_id, thoracic_id, pelvis_id))
        if s['ff'] is not None:
            return False, []
    return True, recs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('probe-v2', 'harvest-train'), required=True)
    p.add_argument('--best-j', type=Path, default=Path('/home/mark/hf/best_j.pt'))
    p.add_argument('--tracker', type=Path, default=Path('/home/mark/hf/tracker/tracker-01774.pt'))
    p.add_argument('--tracker-init', type=Path, default=Path('/home/mark/hf/artifacts/claude/bc/graph-bal2x/checkpoint.pt'))
    p.add_argument('--clip-bank', type=Path, default=Path('/home/mark/hf/omni_clip_bank.npz'))
    p.add_argument('--templates-npz', type=Path, default=Path('/home/mark/hf/walk_templates64.npz'))
    p.add_argument('--cases-json', type=Path, default=Path('/home/mark/hf/artifacts/verification/common-native-review-v2-20261127/cases.json'))
    p.add_argument('--selection-report', type=Path, default=Path('/home/mark/hf/artifacts/claude/eval/l4-v3-i090-v2-selection/report.json'))
    p.add_argument('--init-states-npz', type=Path, default=Path('/home/mark/hf/v2_selection_init_states.npz'))
    p.add_argument('--n-mixed', type=int, default=140)
    p.add_argument('--n-anchor', type=int, default=36)
    p.add_argument('--out-npz', type=Path, default=Path('/home/mark/hf/omni_rescue_train.npz'))
    p.add_argument('--out-json', type=Path, default=None)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=20261201)
    a = p.parse_args()

    torch.set_num_threads(2)
    cuda = a.device.startswith('cuda')
    dev = torch.device(a.device if cuda else 'cpu')
    arith = 'dense' if cuda else 'sparse'

    best_j = load_graph_student(str(a.best_j), arithmetic=arith).to(dev).eval()
    saved_t = torch.load(a.tracker, map_location='cpu', weights_only=False)
    base_t = load_graph_student(str(a.tracker_init), arithmetic=arith)
    tracker = ReferenceStudent(base_t, ref_mean=saved_t.get('ref_mean'), ref_scale=saved_t.get('ref_scale'))
    tracker.load_state_dict(saved_t['tracker'])
    tracker = tracker.to(dev).eval()

    model = mujoco.MjModel.from_binary_path(str(BODY))
    d_tmp = mujoco.MjData(model)
    mujoco.mj_resetData(model, d_tmp)
    mujoco.mj_forward(model, d_tmp)
    floor_z = float(d_tmp.geom_xpos[model.geom('floor').id, 2])
    body_id = {model.body(i).name: i for i in range(model.nbody)}
    marker_ids = [model.body(n).id for n in LANDMARKS]
    cmd = rate_command('walk_forward', (1.0, 0.0), 1.0)
    key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
    gi = best_j.group_index.to(dev)
    bank = ClipBankGPU(a.clip_bank, dev)

    with ThreadPoolExecutor(max_workers=8) as pool:
        if a.mode == 'probe-v2':
            sel_ids = {r['id'] for r in json.loads(a.selection_report.read_text())['rows']}
            all_c = json.loads(a.cases_json.read_text())['cases']
            cases = [c for c in all_c if c['id'] in sel_ids and c['condition'] == 'mixed']
            with np.load(a.init_states_npz) as z:
                key_ids = z['key_body_ids'].tolist()
                states = {k: z[k].copy() for k in z.files if k != 'key_body_ids'}

            rows = []
            clip_hist = {}
            for idx, c in enumerate(cases, 1):
                st = states[f"{c['source_seed']}_{c['source_index']}"]
                res, _ = solve_episode(
                    model, c, st, best_j, tracker, bank,
                    key_ids, marker_ids, cmd, floor_z, body_id, gi, dev, pool, record_frames=False,
                )
                rows.append(res)
                for b in res['branches']:
                    clip_hist[b['clip']] = clip_hist.get(b['clip'], 0) + 1
                print(
                    f"[{idx:2d}/{len(cases)}] {res['id']}: {'SURV' if res['survived'] else 'FALL':4s} "
                    f"t={res['t_end']:5.2f}s foot_x={res['foot_x']:+.3f}m span={res['span']:.3f}m "
                    f"xo={res['xover']:+.3f}m yaw={res['yaw']:5.1f}deg branches={len(res['branches'])}",
                    flush=True,
                )

            surv = sum(r['survived'] for r in rows)
            summary = dict(
                mode='probe-v2',
                survived=surv,
                n=len(rows),
                mean_t=round(float(np.mean([r['t_end'] for r in rows])), 3),
                mean_foot_x=round(float(np.mean([r['foot_x'] for r in rows])), 3),
                mean_span=round(float(np.mean([r['span'] for r in rows])), 3),
                mean_xover=round(float(np.mean([r['xover'] for r in rows])), 3),
                mean_yaw=round(float(np.mean([r['yaw'] for r in rows])), 1),
                clip_hist=dict(sorted(clip_hist.items(), key=lambda kv: -kv[1])),
                rows=rows,
            )
            print('PROBE_V2_SUMMARY:', json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2), flush=True)
            if a.out_json is not None:
                a.out_json.parent.mkdir(parents=True, exist_ok=True)
                a.out_json.write_text(json.dumps(summary, indent=2))
            return

        # harvest-train: strictly TRAIN_SOURCES (review_sampler.training_case)
        rng = np.random.default_rng(a.seed)
        with np.load(a.templates_npz) as zt:
            n_tpl = len(zt['qpos'])
            tpls = [
                dict(
                    qpos=zt['qpos'][k].copy(),
                    qvel=zt['qvel'][k].copy(),
                    act=(zt['act'][k].copy() if zt['act'].ndim == 2 else zt['act'].copy()),
                )
                for k in range(n_tpl)
            ]

        all_raw, all_temp, all_utgt, all_resc, all_ep = [], [], [], [], []
        ep_counter = 0
        mixed_surv = 0
        clip_hist = {}
        for idx in range(a.n_mixed):
            tc = training_case(rng, 'mixed')
            tc['id'] = f'train-mixed-{idx:04d}'
            st = tpls[int(rng.integers(n_tpl))]
            res, recs = solve_episode(
                model, tc, st, best_j, tracker, bank,
                key_ids, marker_ids, cmd, floor_z, body_id, gi, dev, pool, record_frames=True,
            )
            mixed_surv += int(res['survived'])
            for b in res['branches']:
                clip_hist[b['clip']] = clip_hist.get(b['clip'], 0) + 1
            if recs:
                for r_np, d_np, u_t, _ in recs:
                    all_raw.append(r_np)
                    all_temp.append(d_np)
                    all_utgt.append(u_t)
                    all_resc.append(True)
                    all_ep.append(ep_counter)
                ep_counter += 1
            if (idx + 1) % 10 == 0 or (idx + 1) == a.n_mixed:
                print(
                    f"harvest mixed [{idx+1:3d}/{a.n_mixed}]: surv={mixed_surv}/{idx+1} "
                    f"frames={len(all_raw)} eps_with_recs={ep_counter}",
                    flush=True,
                )

        anc_surv = 0
        for idx in range(a.n_anchor):
            cond = 'back' if idx % 2 == 0 else 'lateral'
            tc = training_case(rng, cond)
            tc['id'] = f'train-anc-{idx:04d}'
            st = tpls[int(rng.integers(n_tpl))]
            ok, recs = _run_anchor_episode(model, tc, st, best_j, key_ids, cmd, body_id, gi, dev)
            anc_surv += int(ok)
            if ok and recs:
                for r_np, d_np, u_b in recs:
                    all_raw.append(r_np)
                    all_temp.append(d_np)
                    all_utgt.append(u_b)
                    all_resc.append(False)
                    all_ep.append(ep_counter)
                ep_counter += 1
        print(
            f"harvest anchor [{a.n_anchor}/{a.n_anchor}]: surv={anc_surv}/{a.n_anchor} total_frames={len(all_raw)}",
            flush=True,
        )

        a.out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            a.out_npz,
            raw=np.asarray(all_raw, dtype=np.float32),
            temporal=np.asarray(all_temp, dtype=np.float32),
            u_target=np.asarray(all_utgt, dtype=np.float32),
            is_rescue=np.asarray(all_resc, dtype=np.bool_),
            ep_id=np.asarray(all_ep, dtype=np.int32),
            meta=json.dumps(dict(
                n_mixed=a.n_mixed, mixed_surv=mixed_surv,
                n_anchor=a.n_anchor, anc_surv=anc_surv,
                total_frames=len(all_raw), clip_hist=clip_hist,
            )),
        )
        print('Saved harvest dataset ->', a.out_npz, flush=True)


if __name__ == '__main__':
    main()
