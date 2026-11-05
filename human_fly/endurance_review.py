"""Additional, prospectively declared long-horizon development gates."""
import math
from statistics import mean

SCENARIOS = ("calm", "back-shove")
SEEDS = tuple(range(110, 120))


def summarize(rows):
    expected = {(scenario, seed) for scenario in SCENARIOS for seed in SEEDS}
    if len(rows) != len(expected) or {(r['scenario'], r['seed']) for r in rows} != expected:
        raise ValueError('Endurance review requires all twenty unique declared trials')
    summary = {}
    for scenario in SCENARIOS:
        selected = [r for r in rows if r['scenario'] == scenario]
        if not all(math.isfinite(r[key]) for r in selected for key in
                   ('pre_fall_seconds', 'final_stable_tail_seconds', 'mean_forward_speed_mps')):
            raise ValueError('Nonfinite endurance measurement')
        for r in selected:
            survived = not r['physical_fall'] and not r['invalid_transition'] and r['pre_fall_seconds'] >= 30.-1e-8
            if bool(r['survived_30s']) != bool(survived):
                raise ValueError('Survival label contradicts physical outcome')
        summary[scenario] = {
            'trials': len(selected),
            'survived_30s': sum(r['survived_30s'] for r in selected),
            'survivors_with_two_second_stable_tail': sum(
                r['survived_30s'] and r['final_stable_tail_seconds'] >= 2.-1e-8 for r in selected),
            'invalid': sum(r['invalid_transition'] is not None for r in selected),
            'mean_episode_forward_speed_mps': mean(r['mean_forward_speed_mps'] for r in selected),
        }
    return summary


def decide(candidate_rows, reference_rows):
    candidate, baseline = summarize(candidate_rows), summarize(reference_rows)
    # Pin the already completed reference counts; don't silently weaken a gate
    # if an unrelated report or an incomplete reference dataset is supplied.
    for scenario, survival, tail in (('calm', 7, 5), ('back-shove', 6, 4)):
        if (baseline[scenario]['survived_30s'], baseline[scenario]['survivors_with_two_second_stable_tail'],
                baseline[scenario]['invalid']) != (survival, tail, 0):
            raise ValueError('Reference differs from the prospectively declared endurance baseline')
    gates = {
        'valid': all(r['invalid'] == 0 for r in candidate.values()),
        'survival_preserved': all(candidate[s]['survived_30s'] >= baseline[s]['survived_30s'] for s in SCENARIOS),
        'stable_tail_preserved': all(candidate[s]['survivors_with_two_second_stable_tail'] >=
                                     baseline[s]['survivors_with_two_second_stable_tail'] for s in SCENARIOS),
        'task_speed': all(.75 <= r['mean_episode_forward_speed_mps'] <= 1.25 for r in candidate.values()),
    }
    return {'passed': all(gates.values()), 'gates': gates, 'candidate': candidate, 'baseline': baseline,
            'scope': 'Additional 30-second development gates; shared physical and nearby-state gates remain required. No final-test claim.'}
