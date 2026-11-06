"""Structural candidates from legacy pre-action arrays, not an RL data admission.

No reward construction, success relabeling, model calls, or simulator operations.
An online collector should instead save the actual final next observation.
"""
import numpy as np


def classify(times, input_count, held, *, first_fall=None, complete=True, invalid=None):
    if not complete or invalid is not None:
        raise ValueError('Incomplete/numerically invalid episodes require a separate audit')
    times = np.asarray(times, dtype=np.float64)
    held = np.asarray(held)
    if not isinstance(input_count, (int, np.integer)) or input_count < 1:
        raise ValueError('Expected at least one completed physical decision')
    if times.shape != (input_count+1,) or held.shape != (input_count,) or held.dtype != np.bool_:
        raise ValueError('Expected N pre-action inputs, N held flags and N+1 physical times')
    if not np.isfinite(times).all() or abs(times[0]) > 1e-8 or not np.allclose(np.diff(times), .02, rtol=0, atol=1e-8):
        raise ValueError('Physical time must advance exactly one declared control interval')
    fall_index = None
    if first_fall is not None:
        matches = np.flatnonzero(np.isclose(times, first_fall, rtol=0, atol=1e-8))
        if not np.isfinite(first_fall) or len(matches) != 1 or matches[0] == 0:
            raise ValueError('Fall must identify one recorded post-action physical state')
        fall_index = int(matches[0])
    if np.any(held[:fall_index] if fall_index is not None else held):
        raise ValueError('Held commands before physical termination need a separate audit')
    reasons, candidates, terminal = [], [], []
    for i in range(input_count):
        if fall_index is not None and i >= fall_index:
            reasons.append('post-fall-tail')
        elif i+1 >= input_count:
            reasons.append('missing-next-input')
        else:
            ended = i+1 == fall_index
            reasons.append('candidate-terminal' if ended else 'candidate-continuing')
            candidates.append(i)
            terminal.append(ended)
    return dict(candidate_indices=candidates, terminal=terminal,
        bootstrap=[not t for t in terminal], reason_by_decision=reasons,
        physical_fall_state_index=fall_index,
        scope='Structural candidates only; rewards, data coverage and learner admission remain unqualified')
