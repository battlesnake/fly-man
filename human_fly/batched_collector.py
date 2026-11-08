"""Bounded rollout orchestration; CPU synthetic qualification only.

Backend.step must return actual post-step data BEFORE reset. Backend.reset must
reset only requested worlds. Policy returns action, log probability, value and
optional updated actor memory. The bootstrap critic is stateless. Callbacks own
their simulator/model storage; the budget below bounds retained rollout tensors,
not total process/device memory. A failure must abort and preserve partial work;
this collector never retries a physical step or reset.
"""
from dataclasses import dataclass

import torch

from human_fly.batched_task import advantages
from human_fly.batched_transition import finish_step


@dataclass
class Frontier:
    observation: torch.Tensor
    ticks: torch.Tensor
    episode_ids: torch.Tensor
    memory: torch.Tensor | None = None


@dataclass
class PolicyOutput:
    action: torch.Tensor
    log_prob: torch.Tensor
    value: torch.Tensor
    memory: torch.Tensor | None = None


@dataclass
class Rollout:
    data: dict[str, torch.Tensor]
    frontier: Frontier
    retained_bytes: int


def _validate_frontier(state):
    obs = state.observation
    if (obs.ndim != 2 or not all(obs.shape) or not obs.is_floating_point()
            or not torch.isfinite(obs).all()):
        raise ValueError('Invalid collector observation')
    for x in (state.ticks, state.episode_ids):
        if (x.shape != (len(obs),) or x.dtype != torch.int64
                or x.device != obs.device or (x < 0).any()):
            raise ValueError('Invalid collector episode identity')
    memory = state.memory
    if memory is not None and (memory.ndim < 2 or len(memory) != len(obs)
            or memory.device != obs.device or memory.dtype != obs.dtype
            or not torch.isfinite(memory).all()):
        raise ValueError('Invalid collector memory')


def storage_plan(state, steps, action_size):
    """Exact returned tensor payload, including final frontier and GAE/returns.

Excludes callback allocations, transient clones, allocator overhead and model or
simulator state. Runtime aggregate monitoring is independently required on GPU.
"""
    _validate_frontier(state)
    if (type(steps) is not int or steps < 1
            or type(action_size) is not int or action_size < 1):
        raise ValueError('Positive rollout dimensions required')
    obs = state.observation
    n, d = obs.shape
    memory_elements = 0 if state.memory is None else state.memory.numel()
    # obs/action, reward/value/next_value/log_prob/advantage/return; two bools,
    # two int64 identities, optional input actor memory; plus final frontier.
    per_step = (n * (d + action_size + 6) + memory_elements) * obs.element_size()
    per_step += n * (2 + 2 * 8)
    final = (obs.numel() + memory_elements) * obs.element_size() + n * 2 * 8
    return steps * per_step + final


@torch.no_grad()
def collect(state, *, steps, action_size, max_retained_bytes, policy, value_fn,
            backend, gamma=.99, lam=.95):
    """Collect [time, world] data; chunk boundaries do not reset worlds/memory.

The backend may expose mutable simulator views. Record action-time fields before
calling step, and compute final-state values before calling reset. Policy and
critic callbacks must be side-effect free; state copies prevent accidental writes
through views from corrupting the caller's frontier. An environment that advances
and then fails must be audited externally, never retried from the old frontier.
"""
    required = storage_plan(state, steps, action_size)
    if (type(max_retained_bytes) is not int or max_retained_bytes < required):
        raise ValueError(f'Rollout requires {required} retained bytes')
    if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError('Invalid GAE parameters')
    obs = state.observation.detach().clone()
    ticks = state.ticks.clone()
    ids = state.episode_ids.clone()
    memory = None if state.memory is None else state.memory.detach().clone()
    n = len(obs)
    data = {'observation': obs.new_empty((steps, *obs.shape)),
            'action': obs.new_empty((steps, n, action_size))}
    for name in ('reward', 'value', 'next_value', 'log_prob'):
        data[name] = obs.new_empty((steps, n))
    for name in ('terminated', 'truncated'):
        data[name] = torch.empty((steps, n), dtype=torch.bool, device=obs.device)
    for name in ('ticks', 'episode_ids'):
        data[name] = torch.empty((steps, n), dtype=torch.int64, device=obs.device)
    if memory is not None:
        data['memory'] = memory.new_empty((steps, *memory.shape))

    for t in range(steps):
        data['observation'][t].copy_(obs)
        data['ticks'][t].copy_(ticks)
        data['episode_ids'][t].copy_(ids)
        if memory is not None:
            data['memory'][t].copy_(memory)
        prediction = policy(obs.clone(), None if memory is None else memory.clone())
        if not isinstance(prediction, PolicyOutput):
            raise ValueError('Invalid policy output')
        for name, shape in (('action', (n, action_size)), ('log_prob', (n,)), ('value', (n,))):
            x = getattr(prediction, name)
            if (not isinstance(x, torch.Tensor) or x.shape != shape
                    or x.device != obs.device or x.dtype != obs.dtype
                    or not torch.isfinite(x).all()):
                raise ValueError(f'Invalid policy {name}')
            data[name][t].copy_(x)
        carry = prediction.memory
        if memory is None:
            if carry is not None:
                raise ValueError('Policy introduced undeclared memory')
        elif (not isinstance(carry, torch.Tensor) or carry.shape != memory.shape
                or carry.device != memory.device or carry.dtype != memory.dtype
                or not torch.isfinite(carry).all()):
            raise ValueError('Invalid policy memory')
        # Clone BEFORE step: action and memory can alias simulator-backed inputs.
        carry = None if carry is None else carry.detach().clone()
        next_obs, reward, term, trunc = backend.step(data['action'][t].clone())
        if (next_obs.shape != obs.shape or next_obs.dtype != obs.dtype
                or reward.dtype != obs.dtype):
            raise ValueError('Backend changed collector layout; audit advanced worlds')
        transition = finish_step(next_obs, reward, term, trunc,
            completed_ticks=ticks + 1, episode_ids=ids, value_fn=value_fn,
            reset_fn=backend.reset, memory=carry)
        for name in ('reward', 'next_value', 'terminated', 'truncated'):
            data[name][t].copy_(getattr(transition, name))
        obs = transition.observation_for_next_action
        memory = transition.memory_for_next_action
        ticks, ids = transition.episode_ticks, transition.episode_ids
    data['advantage'], data['return'] = advantages(data['reward'], data['value'],
        data['next_value'], data['terminated'], data['truncated'], gamma, lam)
    return Rollout(data, Frontier(obs, ticks, ids, memory), required)
