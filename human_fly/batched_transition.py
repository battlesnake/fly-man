"""Capture actual post-step values before selective environment resets.

CPU-tested orchestration for a future batched collector, not GPU admission.
The value callback is stateless and side-effect free. Recurrent actor memory is
carried separately, with world on axis0; a recurrent critic needs another adapter.
Invalid numerical states refuse before reset, rather than becoming synthetic falls.
"""
from dataclasses import dataclass
import torch


@dataclass
class TransitionBatch:
    actual_next_observation: torch.Tensor
    next_value: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    observation_for_next_action: torch.Tensor
    memory_for_next_action: torch.Tensor | None
    episode_ticks: torch.Tensor
    episode_ids: torch.Tensor


@torch.no_grad()
def finish_step(actual_next_observation, reward, terminated, truncated, *,
                completed_ticks, episode_ids, value_fn, reset_fn, memory=None):
    """Order: snapshot → final-state value → reset done worlds → clear their memory.

    reset_fn receives unique world indices and must reset only those physical
    worlds, returning their fresh observations in the same order. It may mutate
    simulator-backed input tensors. No resets are attempted on invalid input.
    A reset callback failure propagates; callers must preserve/audit partial work.
    """
    obs=actual_next_observation
    if obs.ndim!=2 or not all(obs.shape) or not obs.is_floating_point():
        raise ValueError('Require nonempty world/feature observations')
    n=len(obs); device=obs.device
    for value in (reward,terminated,truncated,completed_ticks,episode_ids):
        if value.shape!=(n,) or value.device!=device:
            raise ValueError('Mismatched world axes or devices')
    if (terminated.dtype!=torch.bool or truncated.dtype!=torch.bool
            or completed_ticks.dtype!=torch.int64 or episode_ids.dtype!=torch.int64
            or not reward.is_floating_point() or (terminated&truncated).any()
            or (completed_ticks<1).any() or (episode_ids<0).any()
            or not torch.isfinite(obs).all() or not torch.isfinite(reward).all()):
        raise ValueError('Invalid physical transition; do not reset automatically')
    if memory is not None and (memory.ndim<2 or len(memory)!=n or memory.device!=device
            or not memory.is_floating_point() or not torch.isfinite(memory).all()):
        raise ValueError('Memory must have a leading world axis and finite values')
    # All recorded fields own storage before a simulator reset can overwrite views.
    final=obs.detach().clone(); rewards=reward.detach().clone()
    term=terminated.clone(); trunc=truncated.clone()
    ticks=completed_ticks.clone(); ids=episode_ids.clone()
    carry=None if memory is None else memory.detach().clone()
    values=value_fn(final.clone())
    if (not isinstance(values,torch.Tensor) or values.shape!=(n,) or values.device!=device
            or not values.is_floating_point() or not torch.isfinite(values).all()):
        raise ValueError('Invalid pre-reset value prediction')
    bootstrap=values.detach().clone()
    bootstrap[term]=0  # True terminals have no bootstrap; timeouts retain values.
    next_obs=final.clone(); done=term|trunc
    indices=torch.nonzero(done,as_tuple=False).flatten()
    if len(indices):
        replacement=reset_fn(indices.clone())
        if (not isinstance(replacement,torch.Tensor) or replacement.shape!=(len(indices),obs.shape[1])
                or replacement.device!=device or replacement.dtype!=obs.dtype
                or not torch.isfinite(replacement).all()):
            raise ValueError('Invalid reset output; audit partially reset worlds')
        next_obs[indices]=replacement
        if carry is not None: carry[indices]=0
        ticks[indices]=0
        ids[indices]+=1
    return TransitionBatch(final,bootstrap,rewards,term,trunc,next_obs,carry,ticks,ids)
