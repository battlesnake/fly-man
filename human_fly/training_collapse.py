"""Opt-in task termination, separate from native physical-fall evaluation."""
import math

TRAINING_COLLAPSE_VERSION='low-tilted-training-collapse-v1'


def training_collapse(state):
    height=float(state['pelvis_height']);upright=float(state['upright_cosine'])
    if not math.isfinite(height) or not math.isfinite(upright):
        raise ValueError('Nonfinite collapse measurements cannot be accepted')
    if height<.35 and upright<.5:
        return {'version':TRAINING_COLLAPSE_VERSION,'pelvis_height_m':height,
            'upright_cosine':upright,'criterion':'pelvis height <0.35 m and trunk upright cosine <0.5',
            'scope':'Training-only early termination; native physical-fall and recovery scores are unchanged.'}
    return None
