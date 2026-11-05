"""Explicit correction-window sampling without changing the teacher targets."""
import numpy as np
import torch


def mixture_count(batch, fraction):
    if batch < 1 or not np.isfinite(fraction) or not 0 <= fraction < 1:
        raise ValueError('Require a positive batch and correction fraction in [0,1)')
    count = int(round(batch*fraction))
    if fraction and not 0 < count < batch:
        raise ValueError('The batch must contain both original and correction rows')
    return count


def verify_split(original, validation, correction, correction_validation):
    fit = {r['seed'] for r in [*original, *correction]}
    held = {r['seed'] for r in [*validation, *correction_validation]}
    if fit & held:
        raise ValueError('Fitting and validation episode seeds overlap')


def sample_batch(x, y, correction_x, correction_y, batch, correction_count, generator):
    original_count = batch-correction_count
    index = torch.randint(len(x), (original_count,), generator=generator)
    bx, by = x[index], y[index]
    if correction_count:
        ci = torch.randint(len(correction_x), (correction_count,), generator=generator)
        bx, by = torch.cat([bx, correction_x[ci]]), torch.cat([by, correction_y[ci]])
    return bx, by
