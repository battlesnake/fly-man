"""Sequence PPO with explicit rollout/cursor snapshots and episode-aware GAE."""
import copy
import math

import torch

from human_fly.recurrent_connectome import squash_score

SETTINGS = dict(rollout=256, window=64, burnin=16, epochs=4, gamma=.999,
                gae_lambda=.95, clip=.2, learning_rate=.0001,
                value_coefficient=.5, entropy_coefficient=.001, max_grad_norm=.5)


def advantages(reward, value, next_value, terminated, truncated, gamma=.999, lam=.95):
    if any(t.shape != reward.shape for t in (value, next_value, terminated, truncated)) or reward.ndim != 1:
        raise ValueError('GAE requires matching one-dimensional executed rows')
    if terminated.dtype != torch.bool or truncated.dtype != torch.bool or (terminated & truncated).any():
        raise ValueError('Ambiguous termination/truncation masks')
    result = torch.zeros_like(reward)
    carry = reward.new_zeros(())
    for i in range(len(reward)-1, -1, -1):
        delta = reward[i] + gamma * next_value[i] * (~terminated[i]) - value[i]
        carry = delta + gamma*lam*(~(terminated[i] | truncated[i]))*carry
        result[i] = carry
    return result, result + value


def clipped_surrogate(log_prob, old_log_prob, advantage, clip):
    log_ratio = log_prob - old_log_prob
    ratio = log_ratio.exp()
    if not torch.isfinite(ratio).all():
        raise FloatingPointError('Nonfinite PPO importance ratio; no silent clamp')
    return -torch.minimum(ratio*advantage, ratio.clamp(1-clip, 1+clip)*advantage).mean(), ratio


class SequencePPO:
    """One physical trajectory stream. Saved hidden states are behavior states.

    Training recomputes up to16 prefix steps before each64-step loss window.
    Prefixes cannot reconstruct history before the rollout; that truncation is
    explicit. Reset flags cut the state graph only at actual new episodes.
    """
    def __init__(self, model, *, seed=71107503, settings=None):
        self.model = model
        self.settings = dict(SETTINGS if settings is None else settings)
        s = self.settings
        if s['rollout'] % s['window'] or min(s['window'], s['epochs']) <= 0 or not 0 <= s['burnin'] <= s['window']:
            raise ValueError('Invalid sequence schedule')
        self.optimizer = torch.optim.Adam(model.parameters(), lr=s['learning_rate'], eps=1e-5)
        self.shuffle = torch.Generator().manual_seed(seed)
        self.rows, self.prepared, self.order, self.cursor = [], None, [], 0
        self.updates = self.rollouts = 0

    def append(self, *, raw, hidden, reset, pre_tanh, log_prob, value, reward,
               next_value, terminated, truncated):
        if self.prepared is not None or len(self.rows) >= self.settings['rollout']:
            raise ValueError('Finish pending optimization before collecting another rollout')
        def saved(x): return torch.as_tensor(x).detach().cpu().clone()
        row = dict(raw=saved(raw), hidden=saved(hidden), reset=bool(reset),
                   pre_tanh=saved(pre_tanh), log_prob=float(log_prob), value=float(value),
                   reward=float(reward), next_value=float(next_value),
                   terminated=bool(terminated), truncated=bool(truncated))
        if row['raw'].shape != (2304,) or row['hidden'].shape != (self.model.core.n,) or row['pre_tanh'].shape != (138,):
            raise ValueError('Invalid recurrent rollout dimensions')
        if not all(torch.isfinite(row[k]).all() for k in ('raw', 'hidden', 'pre_tanh')) or not all(math.isfinite(row[k]) for k in ('log_prob', 'value', 'reward', 'next_value')):
            raise ValueError('Nonfinite recurrent rollout')
        if row['terminated'] and row['truncated']:
            raise ValueError('A transition cannot terminate and truncate simultaneously')
        self.rows.append(row)

    @property
    def pending(self):
        return len(self.rows) == self.settings['rollout']

    def prepare(self):
        if not self.pending or self.prepared is not None:
            raise ValueError('Require one complete, unprepared rollout')
        batch = {k: torch.stack([r[k] for r in self.rows]) if torch.is_tensor(self.rows[0][k]) else
                 torch.tensor([r[k] for r in self.rows]) for k in self.rows[0]}
        s = self.settings
        adv, returns = advantages(batch['reward'], batch['value'], batch['next_value'],
                                  batch['terminated'], batch['truncated'], s['gamma'], s['gae_lambda'])
        batch['advantage'] = (adv - adv.mean())/(adv.std(unbiased=False) + 1e-8)
        batch['returns'] = returns
        self.prepared = batch
        count = s['rollout']//s['window']
        self.order = [int(i) for _ in range(s['epochs']) for i in torch.randperm(count, generator=self.shuffle)]
        self.cursor = 0

    def update_one(self):
        if self.prepared is None: self.prepare()
        b, s = self.prepared, self.settings
        start = self.order[self.cursor]*s['window']
        end = start+s['window']
        prefix = max(0, start-s['burnin'])
        h = b['hidden'][prefix:prefix+1].clone()
        with torch.no_grad():
            for i in range(prefix, start):
                _, _, _, h = self.model.step(b['raw'][i:i+1], h, b['reset'][i:i+1])
        h = h.detach()
        scores, values, entropies = [], [], []
        for i in range(start, end):
            mean, log_std, value, h = self.model.step(b['raw'][i:i+1], h, b['reset'][i:i+1])
            scores.append(squash_score(mean, log_std, b['pre_tanh'][i:i+1])[0])
            values.append(value[0])
            # Analytic pre-squash Gaussian entropy, explicitly not tanh entropy.
            entropies.append((log_std+.5*math.log(2*math.pi*math.e)).sum(-1)[0])
        score, value = torch.stack(scores), torch.stack(values)
        policy_loss, ratio = clipped_surrogate(score, b['log_prob'][start:end], b['advantage'][start:end], s['clip'])
        value_loss = .5*(value-b['returns'][start:end]).square().mean()
        entropy = torch.stack(entropies).mean()
        loss = policy_loss+s['value_coefficient']*value_loss-s['entropy_coefficient']*entropy
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite sequence loss')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), s['max_grad_norm'], error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        self.cursor += 1
        result = dict(update=self.updates, policy_loss=float(policy_loss.detach()), value_loss=float(value_loss.detach()),
                      gaussian_entropy=float(entropy.detach()), grad_norm=float(grad),
                      approximate_kl=float(((ratio-1)-(score-b['log_prob'][start:end])).mean().detach()),
                      clip_fraction=float(((ratio-1).abs()>s['clip']).float().mean().detach()))
        if self.cursor == len(self.order):
            self.rollouts += 1
            self.rows, self.prepared, self.order, self.cursor = [], None, [], 0
        return result

    def snapshot(self):
        return copy.deepcopy(dict(version='sequence-ppo-v1', config=self.model.config,
            state_dict=self.model.state_dict(), optimizer=self.optimizer.state_dict(), settings=self.settings,
            shuffle=self.shuffle.get_state(), rows=self.rows, prepared=self.prepared,
            order=self.order, cursor=self.cursor, updates=self.updates, rollouts=self.rollouts))

    def restore(self, saved):
        if saved['version'] != 'sequence-ppo-v1' or saved['settings'] != self.settings:
            raise ValueError('Changed recurrent learning method')
        self.model.load_checked(saved)
        self.optimizer.load_state_dict(saved['optimizer'])
        self.shuffle.set_state(saved['shuffle'])
        self.rows = copy.deepcopy(saved['rows'])
        self.prepared = copy.deepcopy(saved['prepared'])
        self.order = list(saved['order'])
        self.cursor, self.updates, self.rollouts = saved['cursor'], saved['updates'], saved['rollouts']
        per_rollout = self.settings['epochs']*self.settings['rollout']//self.settings['window']
        if self.updates != self.rollouts*per_rollout + self.cursor or not 0 <= len(self.rows) <= self.settings['rollout']:
            raise ValueError('Invalid recurrent optimization counters')
        if (self.prepared is None and (self.cursor or self.order)) or (self.prepared is not None and
            (not self.pending or not 0 <= self.cursor < len(self.order) or len(self.order) != per_rollout)):
            raise ValueError('Invalid partial rollout/update cursor')
