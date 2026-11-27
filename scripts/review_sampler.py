"""Training disturbances drawn by the common review matrix's rules, and the base trainer's tripwire.

The pulse rules are those of human_fly.common_evaluation.cases() (lines 22-37), with a fresh rng per
episode instead of the matrix's fixed seeds; the force schedule is common_evaluation.schedule() itself
(wind: OU, sigma 5 N, cap 15 N, ticks 25-1399). tests/test_review_sampler.py checks that pulses() with the
matrix's own seeds reproduces every v1 case. Start states (source 10-39, index 50..300) are the trainer's.
Seeds are drawn from [1e9, 2e9), clear of the v1 (6110xxxx) and v2 (6112xxxx) matrix seeds.
"""
import math

import numpy as np

CONDITIONS = ('calm', 'wind', 'lateral', 'back', 'mixed')
DEFAULT_MIX = 'calm:0.2,wind:0.3,lateral:0.25,back:0.2,mixed:0.05'


def parse_mix(text):
    """'calm:0.2,wind:0.3,...' -> probabilities over CONDITIONS (absent conditions get 0)."""
    weights = dict.fromkeys(CONDITIONS, 0.)
    for part in text.split(','):
        name, _, value = part.partition(':')
        if name not in weights or not value:
            raise ValueError(f'--mix entry {part!r}: expected <condition>:<weight>, condition in {CONDITIONS}')
        weights[name] = float(value)
    p = np.array([weights[c] for c in CONDITIONS])
    if (p < 0).any() or p.sum() <= 0:
        raise ValueError(f'--mix needs non-negative weights with a positive sum: {text}')
    return p/p.sum()


def pulses(condition, noise, parity):
    """common_evaluation.cases() pulse rules; parity plays case_id % 2 (lateral push direction)."""
    out = []
    if condition in ('lateral', 'back', 'mixed'):
        start = int(noise.integers(100, 151))
        for _ in range(5 if condition == 'mixed' else 1):
            if condition == 'lateral':
                duration = int(noise.integers(5, 11))
                force = [0., (-1. if parity else 1.)*float(noise.uniform(20, 140)), 0.]
            elif condition == 'back':
                duration = int(noise.integers(30, 61))
                force = [float(noise.uniform(30, 90)), 0., 0.]
            else:
                duration = int(noise.integers(5, 41))
                angle, strength = float(noise.uniform(-np.pi, np.pi)), float(noise.uniform(30, 180))
                force = [strength*np.cos(angle), strength*np.sin(angle), 0.]
            body = 'thoracic1' if condition == 'back' else str(noise.choice(('humerus_r', 'humerus_l', 'thoracic1')))
            out.append(dict(start_tick=start, duration_ticks=duration, body=body, force=force))
            start += duration + int(noise.integers(100, 201))
    return out


def training_case(rng, condition):
    """A review-rule case with a fresh seed (no start state: the trainer picks a template)."""
    seed = int(rng.integers(10**9, 2*10**9))
    return dict(id=f'train-{condition}-{seed}', condition=condition, rng_seed=seed,
                pulses=pulses(condition, np.random.default_rng(seed), int(rng.integers(2))))


def episode(rng, mix, offset=0):
    """(condition, force [L, 3], body names [L]) with L = HORIZON + FALL_TAIL; offset > 0 drops the
    schedule's first `offset` ticks (a staggered first episode starts part-way through its schedule)."""
    from human_fly.common_evaluation import schedule
    condition = str(rng.choice(CONDITIONS, p=mix))
    force, bodies = schedule(training_case(rng, condition))
    if offset:
        force = np.concatenate((force[offset:], np.zeros((offset, 3))))
        bodies = list(bodies[offset:])+['thoracic1']*offset
    return condition, force, bodies


class Tripwire:
    """Rolling fell fractions of the calm and wind episodes (staggered first episodes excluded), over the latest
    iterations that hold at least `episodes` episodes of that kind (a kind with too few episodes yet is left out).

    Episodes are counted when they end. Falls end early and survivors only at the horizon, so after a (re)start the
    counts lean towards falls until the episode ends are in a steady state: the trainer adds nothing in its first
    ceil(horizon/steps) iterations (review 27 Nov: with a 50-iteration warm-up a stationary wind rate of 0.40
    against a 0.6 limit tripped in 6 of 8 simulated starts).

    rate(): the larger of calm_rate/calm_limit and wind_rate/wind_limit (None while neither window is full), the
    figure saves.jsonl records for rollback targets. tripped(): a full window's fell count exceeds limit*n by more
    than z binomial standard deviations at the limit, so sampling noise at a true rate near the limit does not trip
    it (simulated 600-iteration runs at true calm 0.10 / wind 0.45 against 0.15 / 0.6, 100-episode windows checked
    every iteration: the plain rate > limit rule tripped 7 of 8, z 2.5 none; a collapse to calm 0.4 / wind 0.85
    tripped z 2.5 within 36-57 iterations)."""

    def __init__(self, calm_limit, wind_limit, episodes, z=2.5):
        self.limits, self.episodes, self.z, self.history = dict(calm=calm_limit, wind=wind_limit), episodes, z, []

    def add(self, counts):
        """counts: {condition: (episodes, fell)} of one iteration."""
        self.history.append({k: tuple(counts.get(k, (0, 0))) for k in self.limits})

    def window(self, kind):
        """(fell, episodes) of the latest iterations holding at least `episodes` episodes, else (None, seen)."""
        seen = bad = 0
        for row in reversed(self.history):
            seen += row[kind][0]; bad += row[kind][1]
            if seen >= self.episodes:
                return bad, seen
        return None, seen

    def score(self, kind):
        """(fell fraction, z = (fell - limit*n)/sqrt(n*limit*(1-limit))) of a full window, else (None, None)."""
        bad, seen = self.window(kind)
        if bad is None:
            return None, None
        limit = self.limits[kind]
        return bad/seen, (bad-limit*seen)/math.sqrt(seen*limit*(1-limit))

    def rate(self):
        ratios, detail = [], {}
        for kind, limit in self.limits.items():
            r, z = self.score(kind)
            detail[kind] = dict(rate=None if r is None else round(r, 4), episodes=self.window(kind)[1],
                                z=None if z is None else round(z, 2))
            if r is not None:
                ratios.append(r/limit)
        return (max(ratios) if ratios else None), detail

    def tripped(self):
        return any(z is not None and z > self.z for z in (self.score(k)[1] for k in self.limits))
