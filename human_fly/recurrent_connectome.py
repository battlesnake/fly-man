"""Full sparse, persistent connectome dynamics; fresh engineering architecture.

All anatomical edges participate on each microstep. Neither observations nor
commands bypass the neural state to the motor heads. This is not a biological
neuron model. Sparse anatomical weights are fixed; interfaces and node dynamics
are learned. Explicit state makes episode resets and checkpoint ownership visible.
"""
import math

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F

from human_fly.common_students import wiring_digest
from human_fly.graph_policy import csr_tensor, FixedSparseMultiply, select_interfaces
from human_fly.sequence_bank import group_mapping

VERSION = 'full-recurrent-connectome-v1'


def incoming_l1(matrix):
    matrix = matrix.tocsr().astype(np.float32).copy()
    if matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix.data).all():
        raise ValueError('Require a finite square anatomical operator')
    matrix.sum_duplicates()
    matrix.sort_indices()
    total = np.asarray(abs(matrix).sum(axis=1)).ravel()
    scale = np.zeros_like(total)
    np.divide(1., total, out=scale, where=total > 0)
    result = sparse.diags(scale).dot(matrix).tocsr()
    result.sort_indices()
    if result.nnz != matrix.nnz:
        raise ValueError('Normalization must preserve every nonzero anatomical edge')
    return result


class RecurrentConnectome(nn.Module):
    def __init__(self, matrix, observation_dim, *, inputs=1024, outputs=512,
                 interface_seed=20261029, seed=71107501, microsteps=2,
                 input_nodes=None, output_nodes=None, dense_test=False):
        super().__init__()
        if microsteps != 2:
            raise ValueError('This declared method uses two 10ms microsteps')
        if dense_test and matrix.shape[0] > 256:
            raise ValueError('Dense reference is restricted to synthetic tiny graphs')
        if input_nodes is None and output_nodes is None:
            input_nodes, output_nodes = select_interfaces(matrix, inputs, outputs, 2, interface_seed)
        elif input_nodes is None or output_nodes is None:
            raise ValueError('Supply both interfaces')
        ins, outs = np.asarray(input_nodes, dtype=np.int64), np.asarray(output_nodes, dtype=np.int64)
        n = matrix.shape[0]
        for nodes in (ins, outs):
            if nodes.ndim != 1 or not len(nodes) or len(set(nodes)) != len(nodes) or np.any((nodes < 0) | (nodes >= n)):
                raise ValueError('Invalid neural interface')
        if np.intersect1d(ins, outs).size:
            raise ValueError('Input and motor readout nodes must be disjoint')
        normalized = incoming_l1(matrix)
        self.config = dict(version=VERSION, nodes=n, edges=normalized.nnz,
            source_wiring=wiring_digest(matrix), normalized_wiring=wiring_digest(normalized),
            normalization='incoming-absolute-sum', observation_dim=observation_dim,
            inputs=ins.tolist(), outputs=outs.tolist(), interface_seed=interface_seed,
            seed=seed, microsteps=microsteps, dt=.02, gain_bounds=[.2, 1.2],
            tau_bounds=[.02, 5.], bias_bound=.1, initial_taus=[.04, .2, 1., 4.])
        self.n, self.microsteps, self.dense_test = n, microsteps, dense_test
        self.register_buffer('input_nodes', torch.from_numpy(ins.copy()))
        self.register_buffer('output_nodes', torch.from_numpy(outs.copy()))
        self.register_buffer('operator', torch.from_numpy(normalized.toarray()) if dense_test else csr_tensor(normalized), persistent=False)
        self.register_buffer('transposed', self.operator.T.contiguous() if dense_test else csr_tensor(normalized.T), persistent=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.encoder = nn.Linear(observation_dim, len(ins))
        self.raw_gain = nn.Parameter(torch.full((n,), math.log(.7/.3)))  # initial gain .9
        self.raw_bias = nn.Parameter(torch.zeros(n))
        tau = np.resize(np.array([.04, .2, 1., 4.]), n)
        np.random.default_rng(seed + 2).shuffle(tau)
        p = torch.from_numpy(((tau - .02)/4.98).astype(np.float32))
        self.raw_tau = nn.Parameter(torch.logit(p))

    def initial_state(self, batch=1):
        return self.raw_gain.new_zeros((batch, self.n))

    def step(self, observation, hidden, reset=None):
        if observation.ndim != 2 or observation.shape[1] != self.config['observation_dim']:
            raise ValueError('Invalid recurrent observation shape')
        if hidden.shape != (observation.shape[0], self.n):
            raise ValueError('Invalid persistent neural state shape')
        if not torch.isfinite(observation).all() or not torch.isfinite(hidden).all() or (hidden.abs() > 1.00001).any():
            raise ValueError('Nonfinite or unbounded recurrent input/state')
        if reset is not None:
            if reset.dtype != torch.bool or reset.shape != (observation.shape[0],):
                raise ValueError('Require one boolean new-episode reset per batch item')
            hidden = hidden * (~reset[:, None]).to(hidden.dtype)
        drive = hidden.new_zeros(hidden.shape).index_copy(1, self.input_nodes, self.encoder(observation).tanh())
        gain = .2 + self.raw_gain.sigmoid()
        bias = .1 * self.raw_bias.tanh()
        tau = .02 + 4.98 * self.raw_tau.sigmoid()
        leak = -torch.expm1(-.01 / tau)
        for _ in range(self.microsteps):
            message = (self.operator @ hidden.T if self.dense_test else
                       FixedSparseMultiply.apply(hidden.T, self.operator, self.transposed)).T
            candidate = torch.tanh(gain * message + drive + bias)
            hidden = hidden + leak * (candidate - hidden)
        return hidden[:, self.output_nodes], hidden

    def sequence(self, observation, hidden, reset):
        if observation.ndim != 3 or reset.shape != observation.shape[:2]:
            raise ValueError('Require time,batch,features and matching resets')
        outputs = []
        for x, r in zip(observation, reset):
            y, hidden = self.step(x, hidden, r)
            outputs.append(y)
        return torch.stack(outputs), hidden


def squash_score(mean, log_std, pre_tanh):
    if mean.shape != log_std.shape or pre_tanh.shape != mean.shape:
        raise ValueError('Action distribution shapes differ')
    z = (pre_tanh - mean) * torch.exp(-log_std)
    gaussian = -.5*z.square() - log_std - .5*math.log(2*math.pi)
    jacobian = 2*(math.log(2.) - pre_tanh - F.softplus(-2*pre_tanh))
    return (gaussian - jacobian).sum(-1)


class RecurrentActorCritic(nn.Module):
    def __init__(self, matrix, groups, mean, variance, *, seed=71107501, **core_options):
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.float32).clone()
        variance = torch.as_tensor(variance, dtype=torch.float32).clone()
        if mean.shape != (2289,) or variance.shape != (2289,) or not torch.isfinite(mean).all() or not torch.isfinite(variance).all() or (variance < 0).any():
            raise ValueError('Require unchanged finite training-only normalization')
        _, mapping = group_mapping(groups)
        self.register_buffer('mean', mean)
        self.register_buffer('scale', variance.clamp_min(1e-4).sqrt())
        self.register_buffer('group_index', torch.from_numpy(mapping).long())
        self.core = RecurrentConnectome(matrix, 2304, seed=seed, **core_options)
        width = len(self.core.output_nodes)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 1)
            self.motor = nn.Linear(width, 138)
            nn.init.orthogonal_(self.motor.weight, .01)
            nn.init.zeros_(self.motor.bias)
            self.dispersion = nn.Linear(width, 138)
            nn.init.zeros_(self.dispersion.weight)
            nn.init.constant_(self.dispersion.bias, -2.)
            self.value = nn.Sequential(nn.Linear(width, 128), nn.Tanh(), nn.Linear(128, 1))
        self.config = dict(version=VERSION, core=self.core.config, groups=groups,
                           log_std_bounds=[-5., 1.], initial_log_std=-2., value_width=128)

    def step(self, raw, hidden, reset=None):
        physical = ((raw[:, :2289] - self.mean)/self.scale).clamp(-10, 10)
        x = torch.cat((physical, raw[:, 2289:]), dim=-1)
        readout, hidden = self.core.step(x, hidden, reset)
        readout = F.layer_norm(readout, (readout.shape[-1],))
        return self.motor(readout), self.dispersion(readout).clamp(-5, 1), self.value(readout).squeeze(-1), hidden

    def sample(self, raw, hidden, generator, reset=None):
        mean, log_std, value, hidden = self.step(raw, hidden, reset)
        if generator is None:
            raise ValueError('Require an explicit restorable behavior RNG')
        noise = torch.randn(mean.shape, generator=generator, device=mean.device, dtype=mean.dtype)
        pre = mean + log_std.exp()*noise
        group = pre.tanh()
        return dict(group=group, action=group[:, self.group_index], pre_tanh=pre,
                    log_prob=squash_score(mean, log_std, pre), value=value, hidden=hidden)

    def load_checked(self, saved):
        if saved['config'] != self.config:
            raise ValueError('Changed recurrent architecture, wiring or interface')
        current = self.state_dict()
        for key in ('mean', 'scale', 'group_index', 'core.input_nodes', 'core.output_nodes'):
            if not torch.equal(current[key].cpu(), saved['state_dict'][key].cpu()):
                raise ValueError(f'Changed fixed recurrent buffer: {key}')
        self.load_state_dict(saved['state_dict'], strict=True)
