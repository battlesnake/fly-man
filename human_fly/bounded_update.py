"""Optional post-update empirical policy-distance guard; not active in pilot v1."""
import copy
import math

import torch


def fixed_gaussian_kl(old_mean, new_mean, std):
    if old_mean.shape != new_mean.shape or old_mean.ndim != 2 or not math.isfinite(std) or std <= 0:
        raise ValueError('Expected matched batch-by-command means and positive std')
    return ((new_mean-old_mean)/std).square().sum(-1).mean()/2


def bounded_optimizer_step(parameters, optimizer, measure, limit=.02, attempts=12):
    """Retry Adam/SGD from identical parameters, moments and precomputed gradients.

    Accepted moments are one step from the original optimizer state. A rejected
    candidate does not consume an optimizer step. The bound covers measure's
    observed states only, not unseen states or physical stability.
    """
    if not math.isfinite(limit) or limit <= 0 or attempts < 1:
        raise ValueError('Invalid bound')
    parameters = list(parameters)
    before = [p.detach().clone() for p in parameters]
    opt_before = copy.deepcopy(optimizer.state_dict())
    rates = [group['lr'] for group in optimizer.param_groups]
    def restore():
        with torch.no_grad():
            for p, old in zip(parameters, before): p.copy_(old)
        optimizer.load_state_dict(copy.deepcopy(opt_before))
    try:
        for attempt in range(attempts):
            restore()
            scale = 2.**(-attempt)
            for group, rate in zip(optimizer.param_groups, rates): group['lr'] = rate*scale
            optimizer.step()
            with torch.no_grad(): distance = float(measure())
            if math.isfinite(distance) and 0 <= distance <= limit:
                for group, rate in zip(optimizer.param_groups, rates): group['lr'] = rate
                return {'accepted': True, 'attempts': attempt+1, 'distance': distance, 'step_scale': scale}
        restore()
        return {'accepted': False, 'attempts': attempts, 'distance': distance, 'step_scale': 0.}
    except BaseException:
        restore()
        raise
