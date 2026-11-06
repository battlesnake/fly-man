"""Fresh stochastic graph interface for task learning; not a trained controller."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from human_fly.common_students import CommonStudent

VERSION = 'task-graph-stochastic-v1'


def squashed_sample(mean, log_std, generator):
    """Reparameterize and score independent group commands before muscle expansion."""
    if mean.ndim != 2 or mean.shape != log_std.shape or mean.shape[-1] != 138:
        raise ValueError('Expected batch by 138 independent command distributions')
    if not torch.isfinite(mean).all() or not torch.isfinite(log_std).all():
        raise ValueError('Nonfinite command distribution')
    if generator is None:
        raise ValueError('Supply an explicit restorable sampling RNG')
    noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
    pre_tanh = mean + log_std.exp()*noise
    # This expression remains finite when tanh rounds to +/-1. No inverse tanh.
    log_jacobian = 2*(math.log(2.)-pre_tanh-F.softplus(-2*pre_tanh))
    gaussian = -.5*noise.square()-log_std-.5*math.log(2*math.pi)
    log_prob = (gaussian-log_jacobian).sum(-1, keepdim=True)
    return dict(group=torch.tanh(pre_tanh), pre_tanh=pre_tanh, log_prob=log_prob)


class TaskGraphActor(nn.Module):
    """Both distribution heads use graph readout; fixed current-body input/mapping.

    No old actor state is loaded by construction. The mean uses the existing
    decoder's *logits*, rather than its already squashed group commands. The
    separate standard-deviation head has its own isolated fresh initialization.
    Bounds/initial dispersion are interface settings, not a production schedule.
    """
    def __init__(self, groups, mean, variance, *, matrix, seed,
                 graph_arithmetic='sparse', graph_inputs=1024, graph_outputs=512,
                 graph_interface_seed=20261029, log_std_bounds=(-5.,1.), initial_log_std=-2.):
        super().__init__()
        low, high = map(float, log_std_bounds)
        if not -20 <= low < high <= 2 or not low < initial_log_std < high:
            raise ValueError('Invalid bounded initial command dispersion')
        self.features = CommonStudent('graph', groups, mean, variance, seed=seed,
            matrix=matrix,graph_arithmetic=graph_arithmetic,graph_inputs=graph_inputs,
            graph_outputs=graph_outputs,graph_interface_seed=graph_interface_seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+1)
            self.log_std_head = nn.Linear(graph_outputs,138)
            nn.init.zeros_(self.log_std_head.weight)
            nn.init.constant_(self.log_std_head.bias,initial_log_std)
        self.low, self.high = low, high
        self.config = dict(version=VERSION,features=self.features.config,
            log_std_bounds=[low,high],initial_log_std=float(initial_log_std))

    def distribution(self, raw, *, silence_graph=False):
        if raw.ndim != 2 or raw.shape[-1] != 2304 or not torch.isfinite(raw).all():
            raise ValueError('Expected finite current physical input and command only')
        readout = self.features.core.graph_features(self.features.normalize(raw),silence_readout=silence_graph)
        return self.features.core.decoder(readout), self.log_std_head(readout).clamp(self.low,self.high)

    def sample(self, raw, *, generator, silence_graph=False):
        mean, log_std = self.distribution(raw,silence_graph=silence_graph)
        result = squashed_sample(mean,log_std,generator)
        result.update(action=result['group'][:,self.features.group_index],mean=mean,log_std=log_std)
        return result

    def deterministic(self, raw):
        mean, _ = self.distribution(raw)
        return mean.tanh()[:,self.features.group_index]

    def load_checked(self, saved):
        if saved['config'] != self.config:
            raise ValueError('Changed task actor configuration/wiring')
        expected = self.state_dict()
        for name in ('features.mean','features.scale','features.group_index',
                     'features.core.input_nodes','features.core.output_nodes'):
            if not torch.equal(expected[name].cpu(),saved['state_dict'][name].cpu()):
                raise ValueError(f'Changed task actor fixed buffer: {name}')
        return self.load_state_dict(saved['state_dict'],strict=True)
