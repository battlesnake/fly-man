"""Sweep BiomechTeacherWorld configurations on TRAINING-source mirrors of the
development disturbance matrix (including mixed, back, lateral, wind, calm).

Never touches development sources (40-49): shifts source_seed by -30 onto 10-39.
Can skip saving bulky traces.npz (--lean) to preserve disk space (51 GB free).
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from human_fly.biomech_teacher import BiomechConfig

CASES = Path('artifacts/verification/common-native-review-20261106/cases.json')
_W = {}


PRESETS = {
    # Exact baseline control matching Track A's 0.6:0.6:0.05 teacher
    'ctrl_ktime05': BiomechConfig(
        k_fwd=0.60, k_lat=0.60, k_fwd_back=0.60, cap_fwd=0.0, cap_lat=0.0,
        k_angmom=0.0, vel_source='pelvis',
        k_tf=0.05, db_fwd=0.0, k_tl=0.0, db_lat=9.0, k_tb=0.0, db_back=9.0,
        max_lead=0.10, allow_neg_lead=True,
        yaw_max=0.0, window_base=0.20, window_vel=0.0, smooth_vref=False,
    ),
    # Ablation 1: Deadbanded bidirectional swing-quickening + dynamic phase window (no yaw rotation)
    'v2_deadband_time': BiomechConfig(
        k_fwd=0.65, k_lat=0.65, k_fwd_back=0.60, cap_fwd=0.60, cap_lat=0.55,
        k_angmom=0.0, vel_source='pelvis',
        k_tf=0.09, db_fwd=0.15, k_tl=0.07, db_lat=0.22, k_tb=0.06, db_back=0.45,
        max_lead=0.15, allow_neg_lead=False,
        yaw_max=0.0, window_base=0.22, window_vel=0.12, smooth_vref=True,
    ),
    # Ablation 2: Adds exact SO(2) heading-adaptive frame for shoulder jabs & spins
    'v2_yaw_frame': BiomechConfig(
        k_fwd=0.65, k_lat=0.65, k_fwd_back=0.60, cap_fwd=0.60, cap_lat=0.55,
        k_angmom=0.0, vel_source='pelvis',
        k_tf=0.09, db_fwd=0.15, k_tl=0.07, db_lat=0.22, k_tb=0.06, db_back=0.45,
        max_lead=0.15, allow_neg_lead=False,
        yaw_max=0.22, yaw_prio=2.0, window_base=0.22, window_vel=0.12, smooth_vref=True,
    ),
    # Ablation 3: Full Biomechanics v2 (SO(2) yaw frame + whole-body COM + centroidal angular momentum)
    'v2_full_centroidal': BiomechConfig(
        k_fwd=0.68, k_lat=0.68, k_fwd_back=0.60, cap_fwd=0.60, cap_lat=0.55,
        k_angmom=0.20, vel_source='com',
        k_tf=0.09, db_fwd=0.15, k_tl=0.07, db_lat=0.22, k_tb=0.06, db_back=0.45,
        max_lead=0.15, allow_neg_lead=False,
        yaw_max=0.22, yaw_prio=2.0, window_base=0.22, window_vel=0.12, smooth_vref=True,
    ),
    # Synthesis: Lateral COM+roll centroidal + uncapped forward pelvis capture
    'v2_hybrid': BiomechConfig(
        k_fwd=0.65, k_lat=0.68, k_fwd_back=0.60, cap_fwd=0.0, cap_lat=0.55,
        k_angmom=0.20, k_angmom_fwd=0.0, vel_source='com', vel_source_fwd='pelvis',
        k_tf=0.08, db_fwd=0.12, k_tl=0.07, db_lat=0.22, k_tb=0.06, db_back=0.45,
        max_lead=0.14, allow_neg_lead=False,
        yaw_max=0.0, yaw_deadband=0.26, yaw_slew=0.025,
        window_base=0.22, window_vel=0.12, smooth_vref=True,
    ),
    # Unified smooth state-continuous law: exact v2_full_centroidal for efwd <= 0.30 (20/20 wind, 17/20 lateral),
    # smooth transition into v2_deadband_time pelvis tracking for efwd >= 0.60 (15/20 back), plus slewed SO(2) yaw (>16 deg)
    'v2_unified': BiomechConfig(
        k_fwd=0.66, k_lat=0.68, k_fwd_back=0.60, cap_fwd=0.60, cap_lat=0.55,
        k_angmom=0.20, vel_source='com', sprint_blend=True,
        k_tf=0.09, db_fwd=0.15, k_tl=0.07, db_lat=0.22, k_tb=0.06, db_back=0.45,
        max_lead=0.15, allow_neg_lead=False,
        yaw_max=0.0, yaw_deadband=0.28, yaw_slew=0.025,
        window_base=0.22, window_vel=0.12, smooth_vref=True,
    ),
    # --- BiomechTeacher v3 ablations ---
    # v3a: Stumble-gated omnidirectional SO(2) yaw frame (locks onto spun heading during humerus blasts, returns gently to +X)
    'v3_omni_yaw': BiomechConfig(
        k_fwd=0.68, k_lat=0.70, k_fwd_back=0.72, cap_fwd=0.72, cap_lat=0.62,
        k_angmom=0.20, vel_source='com', sprint_blend=True,
        k_tf=0.09, db_fwd=0.15, k_tl=0.07, db_lat=0.22, k_tb=0.07, db_back=0.40,
        max_lead=0.16, allow_neg_lead=False,
        omni_yaw=True, yaw_fast_slew=0.09, yaw_ret_slew=0.016,
        window_base=0.22, window_vel=0.14, smooth_vref=True,
    ),
    # v3b: Deadbanded sprint cadence scaling (speeds up swing & phase prediction up to 1.85x on >60 Ns shoves)
    'v3_cadence': BiomechConfig(
        k_fwd=0.68, k_lat=0.70, k_fwd_back=0.72, cap_fwd=0.72, cap_lat=0.62,
        k_angmom=0.20, vel_source='com', sprint_blend=True,
        k_tf=0.09, db_fwd=0.15, k_tl=0.07, db_lat=0.22, k_tb=0.07, db_back=0.40,
        max_lead=0.16, allow_neg_lead=False,
        omni_yaw=True, yaw_fast_slew=0.09, yaw_ret_slew=0.016,
        k_rate=0.55, db_rate_fwd=0.35, db_rate_lat=0.35, max_rate=1.85,
        window_base=0.22, window_vel=0.14, smooth_vref=True,
    ),
    # v3c: Direct kinematically-consistent swing-hip abduction/crossover + flexion/extension + mj_kinematics relative_ref
    'v3_swing_pose': BiomechConfig(
        k_fwd=0.68, k_lat=0.70, k_fwd_back=0.72, cap_fwd=0.72, cap_lat=0.62,
        k_angmom=0.20, vel_source='com', sprint_blend=True,
        k_tf=0.09, db_fwd=0.15, k_tl=0.07, db_lat=0.22, k_tb=0.07, db_back=0.40,
        max_lead=0.16, allow_neg_lead=False,
        omni_yaw=True, yaw_fast_slew=0.09, yaw_ret_slew=0.016,
        k_hip_add=0.28, k_hip_flex=0.22, db_pose_lat=0.20, db_pose_fwd=0.25,
        window_base=0.22, window_vel=0.14, smooth_vref=True,
    ),
    # v3d: Backward-stepping reference time-reversal on front shoves (efwd < -0.65)
    'v3_rev_step': BiomechConfig(
        k_fwd=0.68, k_lat=0.70, k_fwd_back=0.75, cap_fwd=0.75, cap_lat=0.62,
        k_angmom=0.20, vel_source='com', sprint_blend=True,
        k_tf=0.09, db_fwd=0.15, k_tl=0.07, db_lat=0.22, k_tb=0.07, db_back=0.40,
        max_lead=0.16, allow_neg_lead=False,
        omni_yaw=True, yaw_fast_slew=0.09, yaw_ret_slew=0.016,
        rev_gain=1.6, db_rev=0.65,
        window_base=0.22, window_vel=0.14, smooth_vref=True,
    ),
    # v3e: Unified BiomechTeacher v3 (omni_yaw + deadbanded sprint cadence + consistent swing-leg pose + backward step)
    'v3_full': BiomechConfig(
        k_fwd=0.68, k_lat=0.70, k_fwd_back=0.75, cap_fwd=0.75, cap_lat=0.62,
        k_angmom=0.20, vel_source='com', sprint_blend=True,
        k_tf=0.09, db_fwd=0.15, k_tl=0.07, db_lat=0.22, k_tb=0.07, db_back=0.40,
        max_lead=0.16, allow_neg_lead=False,
        omni_yaw=True, yaw_fast_slew=0.09, yaw_ret_slew=0.016,
        k_rate=0.50, db_rate_fwd=0.35, db_rate_lat=0.35, max_rate=1.85,
        rev_gain=1.5, db_rev=0.65,
        k_hip_add=0.26, k_hip_flex=0.20, db_pose_lat=0.20, db_pose_fwd=0.25,
        window_base=0.22, window_vel=0.14, smooth_vref=True,
    ),
}


def init():
    import torch
    torch.set_num_threads(1)


def run_lean(world, case):
    """Fast, zero-disk-bloat native evaluation matching record_teacher_case exactly."""
    from human_fly.common_evaluation import DT, HORIZON, should_continue
    from human_fly.common_teacher_review import teacher_command, teacher_outcome
    from human_fly.mocap_learning import InvalidPhysics

    started = time.monotonic()
    world.set_case(case)
    p0 = world.view.xpos[world.marker_ids[0]].copy()
    p_last = p0.copy()
    first_fall_tick, invalid, chart_event, last_action = None, None, None, None
    tick = 0
    while should_continue(tick, first_fall_tick, HORIZON):
        action, event, _ = teacher_command(world, last_action, first_fall_tick, tick * DT)
        if event is not None and chart_event is None:
            chart_event = event
        if action is None:
            break
        if action.shape != (700,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1.000001:
            invalid = dict(reason='teacher_nonfinite_or_out_of_bounds', time=tick * DT)
            break
        try:
            world.step(action)
        except InvalidPhysics:
            invalid = dict(reason='native_numerical_guard', time=tick * DT)
            break
        last_action = action.copy()
        tick += 1
        if first_fall_tick is None:
            p_last = world.view.xpos[world.marker_ids[0]].copy()
        if first_fall_tick is None and world.first_failure is not None:
            first_fall_tick = tick
    observed = float(world.data.time - world.rollout_start)
    outcome = teacher_outcome(world.first_failure, invalid, chart_event, observed, HORIZON * DT)
    return dict(
        outcome=outcome,
        progress=float(p_last[0] - p0[0]),
        lateral=float(p_last[1] - p0[1]),
        seconds=time.monotonic() - started,
    )


def worker_job(job):
    preset_name, cfg_dict, case = job
    if 'world' not in _W:
        from human_fly.biomech_teacher import BiomechTeacherWorld
        _W['world'] = BiomechTeacherWorld()
    _W['world'].cfg = BiomechConfig(**cfg_dict)
    res = run_lean(_W['world'], case)
    fp_ok = None
    if case['condition'] == 'mixed' and len(case.get('pulses', ())) >= 2:
        onset2 = case['pulses'][1]['start_tick'] * 0.02
        fp_ok = bool(not res['outcome']['event'] or res['outcome']['time'] >= onset2 - 1e-9)
    return dict(
        preset=preset_name,
        id=case['id'],
        pair=case['pair'],
        condition=case['condition'],
        outcome=res['outcome'],
        first_pulse_ok=fp_ok,
        progress=round(res['progress'], 3),
        lateral=round(res['lateral'], 3),
        seconds=round(res['seconds'], 2),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cases', type=Path, default=CASES)
    p.add_argument('--presets', default='ctrl_ktime05,v2_deadband_time,v2_yaw_frame,v2_full_centroidal')
    p.add_argument('--conditions', default='wind,lateral,back,mixed')
    p.add_argument('--pair-start', type=int, default=0)
    p.add_argument('--pairs', type=int, default=30)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()

    cases = json.loads(a.cases.read_text())['cases']
    wanted_conds = a.conditions.split(',')
    chosen = []
    for c in cases:
        if c['condition'] in wanted_conds and a.pair_start <= c['pair'] < a.pairs:
            mc = dict(c, source_seed=c['source_seed'] - 30, id='train-' + c['id'])
            assert 10 <= mc['source_seed'] < 40
            chosen.append(mc)

    a.out.mkdir(parents=True, exist_ok=True)
    log_path = a.out / 'rows.jsonl'
    done = set()
    if log_path.exists():
        for line in log_path.open():
            if line.strip():
                r = json.loads(line)
                done.add((r['preset'], r['id']))

    jobs = []
    for name in a.presets.split(','):
        cfg = PRESETS[name]
        for c in chosen:
            if (name, c['id']) not in done:
                jobs.append((name, vars(cfg), c))

    print(f'Running {len(jobs)} jobs across {a.workers} workers...', flush=True)
    with mp.get_context('spawn').Pool(a.workers, initializer=init) as pool, log_path.open('a') as f:
        for idx, r in enumerate(pool.imap_unordered(worker_job, jobs, chunksize=2), 1):
            f.write(json.dumps(r) + '\n')
            f.flush()
            if idx % 20 == 0 or idx == len(jobs):
                print(json.dumps(dict(done=idx, total=len(jobs), last=r['preset'], cond=r['condition'], t=r['outcome']['time'])), flush=True)

    rows = [json.loads(l) for l in log_path.open() if l.strip()]
    summary = {}
    for r in rows:
        s = summary.setdefault(r['preset'], {}).setdefault(
            r['condition'], dict(n=0, survivors=0, first_pulse_ok=0, time=0.0, progress=0.0)
        )
        s['n'] += 1
        s['survivors'] += int(not r['outcome']['event'])
        if r.get('first_pulse_ok') is not None:
            s['first_pulse_ok'] += int(bool(r['first_pulse_ok']))
        s['time'] += r['outcome']['time']
        s['progress'] += r['progress']
    for k in summary:
        for c in summary[k]:
            s = summary[k][c]
            if c != 'mixed':
                s.pop('first_pulse_ok', None)
            s['mean_time'] = round(s.pop('time') / s['n'], 2)
            s['mean_progress'] = round(s.pop('progress') / s['n'], 2)
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
