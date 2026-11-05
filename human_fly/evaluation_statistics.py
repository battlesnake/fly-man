"""Small-sample summaries; descriptive evidence, not controller promotion."""
from math import sqrt


def wilson(successes, trials, z=1.959963984540054):
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError('Require 0 <= successes <= positive trials')
    p = successes / trials
    denominator = 1 + z*z/trials
    center = (p + z*z/(2*trials))/denominator
    half = z/denominator*sqrt(p*(1-p)/trials + z*z/(4*trials*trials))
    return max(0., center-half), min(1., center+half)


def survival_curve(observations, horizon):
    """Kaplan-Meier/RMST: (time, event), ties process events before censoring."""
    if horizon <= 0 or not observations:
        raise ValueError('Require observations and positive horizon')
    rows = [(float(t), bool(event)) for t, event in observations]
    if any(t < 0 or t > horizon for t, _ in rows):
        raise ValueError('Observation outside common horizon')
    risk = len(rows); survival = 1.; previous = 0.; area = 0.; curve = []
    for t in sorted({t for t, _ in rows}):
        area += (t-previous)*survival
        events = sum(time == t and event for time, event in rows)
        censored = sum(time == t and not event for time, event in rows)
        before = risk
        survival *= 1-events/risk
        risk -= events+censored
        curve.append(dict(time=t, at_risk=before, events=events, censored=censored, survival=survival))
        previous = t
    area += (horizon-previous)*survival
    return dict(curve=curve, restricted_mean_seconds=area, horizon=horizon,
                events=sum(event for _, event in rows), censored=sum(not event for _, event in rows))
