"""Predeclared force-cue criteria, separate from unchanged legacy verdicts."""
from statistics import mean


def admission(screen,calm_exact):
    old=screen['baseline']['sequence-0.1'];new=screen['candidate']['sequence-0.1']
    alive=lambda r:r['trials']-r['falls']-r['invalid']
    gates={'calm_gate':screen['calm_gate'],'motion_gate':screen['motion_gate'],
        'calm_trajectories_exact':calm_exact,'tiny_valid':new['invalid']==0,
        'tiny_nonregression':alive(new)>=alive(old) and new['mean_pre_fall_seconds']>=old['mean_pre_fall_seconds']-.25}
    return {'gates':gates,'admitted':all(gates.values()),'legacy_screening_passed':screen['screening_passed']}


def review(comparison,calm_exact):
    rows=comparison['comparisons']
    if set(rows)!={'calm','sequence-0.1','sequence-1.0','shoulder-right-jab','back-shove'}:
        raise ValueError('Force-cue review requires all five predeclared scenarios')
    recovered=lambda d,who:sum(p[f'{who}_recovery']=='recovered_through_observation_horizon' for p in d['pairs'])
    strong={name:{'baseline_recovered':recovered(rows[name],'baseline'),'candidate_recovered':recovered(rows[name],'candidate'),
        'gain':rows[name]['candidate_survivors']>rows[name]['baseline_survivors']
            and rows[name]['mean_paired_prefall_gain_seconds']>0
            and recovered(rows[name],'candidate')>recovered(rows[name],'baseline')}
        for name in ('shoulder-right-jab','back-shove')}
    motion={s:{who:{key:mean(p[f'{who}_motion'][key] for p in d['pairs'])
        for key in ('mean_forward_speed','stable_fraction')} for who in ('baseline','candidate')}
        for s,d in rows.items()}
    gates={'valid':all(d['candidate_invalid']==0 for d in rows.values()),
        'calm_trajectories_exact':calm_exact,
        'all_scenarios_nonregressing':all(d['candidate_survivors']>=d['baseline_survivors']
            and d['mean_paired_prefall_gain_seconds']>=-.25 for d in rows.values()),
        'motion_preserved':all(.75<=d['candidate']['mean_forward_speed']<=1.25
            and d['candidate']['stable_fraction']>=d['baseline']['stable_fraction']-.05 for d in motion.values()),
        'strong_recovery_improved':any(d['gain'] for d in strong.values())}
    return {'gates':gates,'qualified':all(gates.values()),'strong_recovery':strong,'motion':motion}


def calm_identity(old,new,seeds):
    import numpy as np
    result={}
    for seed in seeds:
        with np.load(old/'calm'/f'seed-{seed}'/'traces.npz') as a,np.load(new/'calm'/f'seed-{seed}'/'traces.npz') as b:
            result[str(seed)]={k:bool(np.array_equal(a[k],b[k])) for k in ('qpos','qvel','act','policy_action','state_time')}
    return result,all(all(r.values()) for r in result.values())
