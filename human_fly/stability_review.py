"""Physical gates for the declared always-active native stability experiment."""
from statistics import mean


def admission(screen):
    calm=screen['candidate']['calm'];old=screen['baseline']['calm']
    alive=lambda row:row['trials']-row['falls']-row['invalid']
    motion=screen['motion']
    gates={'valid':all(row['invalid']==0 for row in screen['candidate'].values()),
        'calm_survivors':alive(calm)>=5,
        'calm_duration':calm['mean_pre_fall_seconds']>=.95*old['mean_pre_fall_seconds'],
        'calm_stability':motion['calm']['candidate']['mean_episode_stable_fraction']>=motion['calm']['baseline']['mean_episode_stable_fraction']-.05,
        'tiny_survival_preserved':alive(screen['candidate']['sequence-0.1'])>=alive(screen['baseline']['sequence-0.1']),
        'task_speed':all(.75<=row['candidate']['mean_episode_forward_speed']<=1.25 for row in motion.values())}
    return {'admitted':all(gates.values()),'gates':gates,'physical_screen':screen,
        'scope':'Separately declared stability admission; exact calm trajectory identity is not required.'}


def review(comparison):
    rows=comparison['comparisons']
    if set(rows)!={'calm','sequence-0.1','sequence-1.0','shoulder-right-jab','back-shove'}:
        raise ValueError('Stability review requires five complete scenarios')
    calm=rows['calm']
    recovered=lambda scenario,who:sum(p[who+'_recovery']=='recovered_through_observation_horizon' for p in rows[scenario]['pairs'])
    strong={name:{who+'_recovered':recovered(name,who) for who in ('baseline','candidate')}
        for name in ('back-shove','shoulder-right-jab')}
    back=strong['back-shove'];lateral=strong['shoulder-right-jab']
    strong_gain=(back['candidate_recovered']>back['baseline_recovered'] and rows['back-shove']['candidate_survivors']>rows['back-shove']['baseline_survivors']) or (
        rows['shoulder-right-jab']['candidate_survivors']>=2 and lateral['candidate_recovered']>=2)
    duration=lambda who:mean(p[who+'_prefall_seconds'] for p in calm['pairs'])
    band=lambda who:mean(p[who+'_motion']['stable_fraction'] for p in calm['pairs'])
    gates={'valid':all(row['candidate_invalid']==0 for row in rows.values()),
        'calm_survivors':calm['candidate_survivors']>=9,
        'calm_duration':duration('candidate')>=.95*duration('baseline'),
        'calm_stability':band('candidate')>=band('baseline')-.05,
        'nonregressing_survivors':all(rows[name]['candidate_survivors']>=rows[name]['baseline_survivors'] for name in ('sequence-0.1','sequence-1.0','back-shove')),
        'strong_recovery_improved':strong_gain}
    return {**comparison,'qualified':all(gates.values()),'gates':gates,'strong_recovery':strong,
        'nearby_state_diagnostic_pending':True,
        'scope':'Physical development relative to supervised initializer; nearby-state gate and inspectable recordings still required.'}
