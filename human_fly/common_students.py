"""Fresh matched physical-state students; non-graph models are diagnostic controls."""
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from human_fly.graph_policy import ConnectomePolicy
from human_fly.sequence_bank import group_mapping

VERSION = 'common-physical-student-v1'


def wiring_digest(matrix):
    matrix=matrix.tocsr()
    value=hashlib.sha256(str(matrix.shape).encode())
    for data in (matrix.indptr.astype(np.int64),matrix.indices.astype(np.int64),matrix.data.astype(np.float32)):
        value.update(data.tobytes())
    return value.hexdigest()


class DenseCompiledGraph(ConnectomePolicy):
    """Same two-hop signed operators, using dense arithmetic as a GPU candidate.

    This materializes only the two compiled operators, never the full brain
    matrix. It is not qualified until measured output/gradient checks pass.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.backend != 'compiled':
            raise ValueError('Dense arithmetic is restricted to compiled operators')
        for level in range(self.rounds):
            self.register_buffer(f'dense_{level}',getattr(self,f'operator_{level}').to_dense(),persistent=False)

    def graph_features(self, observation, silence_readout=False):
        if observation.ndim!=2 or observation.shape[1]!=self.config['observation_dim']:
            raise ValueError('Wrong physical observation shape')
        if self.balance_feature_version is not None:
            raise ValueError('Common campaign has no privileged balance/load adapter')
        state=torch.tanh(self.encoder(observation)).T
        for level in range(self.rounds):
            nodes=getattr(self,f'nodes_{level}')
            message=getattr(self,f'dense_{level}')@state
            state=torch.tanh((F.softplus(self.raw_gain[nodes])+.1)*message+self.bias[nodes])
        readout=state.T
        if silence_readout:readout=torch.zeros_like(readout)
        return F.layer_norm(readout,(len(self.output_nodes),))


class CommonStudent(nn.Module):
    """2304 raw fields to 700 muscle commands, with a shared exact group mapping.

    The GRU carries state only within an episode. Sequence training may use
    right-padded contiguous windows; losses must mask padding/context frames.
    No timestep, teacher phase, reference target or external-force cue is input.
    """
    def __init__(self, kind, groups, mean, variance, *, seed, matrix=None,
                 graph_arithmetic='sparse', graph_inputs=1024, graph_outputs=512,
                 graph_interface_seed=20261029, mlp_widths=(1024,256), hidden=512):
        super().__init__()
        if kind not in ('graph','mlp','gru'):
            raise ValueError('Unqualified comparison architecture')
        if graph_arithmetic not in ('sparse','dense'):
            raise ValueError('Unknown graph arithmetic')
        _,mapping=group_mapping(groups)
        mean=torch.as_tensor(mean,dtype=torch.float32).clone()
        variance=torch.as_tensor(variance,dtype=torch.float32).clone()
        if mean.shape!=(2289,) or variance.shape!=(2289,) or not torch.isfinite(mean).all() or not torch.isfinite(variance).all() or (variance<0).any():
            raise ValueError('Expected finite training-only physical normalization')
        self.register_buffer('mean',mean)
        self.register_buffer('scale',torch.sqrt(variance.clamp_min(1e-4)))
        self.register_buffer('group_index',torch.from_numpy(mapping).long())
        self.kind=kind
        self.obs_clamp=10.  # not saved: a loader may narrow it (scripts.eval_student.load_student); 10 is the trained value
        self.config=dict(version=VERSION,kind=kind,seed=seed,groups=groups,
            graph_arithmetic=graph_arithmetic,graph_inputs=graph_inputs,graph_outputs=graph_outputs,
            graph_interface_seed=graph_interface_seed,mlp_widths=list(mlp_widths),hidden=hidden,
            wiring_sha256=wiring_digest(matrix) if kind=='graph' and matrix is not None else None)
        # Isolate initialization randomness from the caller's minibatch stream.
        with torch.random.fork_rng(devices=[]):
            # Parameters are created on CPU; do not reseed another CUDA stream.
            torch.random.default_generator.manual_seed(seed)
            if kind=='graph':
                if matrix is None:raise ValueError('Graph wiring must be supplied explicitly')
                cls=DenseCompiledGraph if graph_arithmetic=='dense' else ConnectomePolicy
                self.core=cls(matrix,observation_dim=2304,action_dim=700,
                    inputs=graph_inputs,outputs=graph_outputs,rounds=2,seed=graph_interface_seed,
                    backend='compiled',muscle_groups=groups)
            elif kind=='mlp':
                a,b=mlp_widths
                self.core=nn.Sequential(nn.Linear(2304,a),nn.Tanh(),nn.Linear(a,b),nn.Tanh(),
                                        nn.Linear(b,138),nn.Tanh())
            else:
                self.encoder=nn.Linear(2304,hidden)
                self.recurrence=nn.GRU(hidden,hidden,batch_first=True)
                self.decoder=nn.Linear(hidden,138)

    def normalize(self, raw):
        if raw.shape[-1]!=2304:raise ValueError('No extra actor fields are allowed')
        return torch.cat((torch.clamp((raw[...,:2289]-self.mean)/self.scale,-self.obs_clamp,self.obs_clamp),raw[...,2289:]),dim=-1)

    def sequence(self, raw, state=None, *, silence_graph=False):
        if raw.ndim!=3:raise ValueError('Expected batch/time/physical feature axes')
        x=self.normalize(raw)
        if self.kind=='gru':
            if silence_graph:raise ValueError('Graph intervention requires a graph')
            encoded=torch.tanh(self.encoder(x))
            activity,state=self.recurrence(encoded,state)
            groups=torch.tanh(self.decoder(activity))
            return groups[...,self.group_index],state
        if state is not None:raise ValueError('Stateless controller cannot receive recurrent state')
        flat=x.reshape(-1,2304)
        if self.kind=='graph':
            readout=self.core.graph_features(flat,silence_readout=silence_graph)
            groups=self.core.base_commands(flat,readout)
        else:
            if silence_graph:raise ValueError('Graph intervention requires a graph')
            groups=self.core(flat)
        return groups[...,self.group_index].reshape(raw.shape[0],raw.shape[1],700),None

    def step(self, raw, state=None, *, reset=None, silence_graph=False):
        if raw.ndim!=2:raise ValueError('Expected batch/physical feature axes')
        if state is not None and reset is not None:
            state=state*(~reset.to(device=state.device,dtype=torch.bool))[None,:,None]
        result,state=self.sequence(raw[:,None],state,silence_graph=silence_graph)
        return result[:,0],state


def tensor_differences(expected, actual, prefix='root'):
    """Localize checkpoint continuation failures; never silently loosen equality."""
    differences=[]
    if isinstance(expected,torch.Tensor) and isinstance(actual,torch.Tensor):
        if expected.shape!=actual.shape or expected.dtype!=actual.dtype:
            return [dict(path=prefix,reason='shape_or_dtype',expected_shape=list(expected.shape),
                         actual_shape=list(actual.shape),expected_dtype=str(expected.dtype),actual_dtype=str(actual.dtype))]
        a,b=expected.detach().cpu(),actual.detach().cpu()
        if not torch.equal(a,b):
            error=(a.to(torch.float64)-b.to(torch.float64)).abs()
            differences.append(dict(path=prefix,reason='values',unequal=int((a!=b).sum()),
                                    maximum_absolute_error=float(error.max()),finite=bool(torch.isfinite(error).all())))
    elif isinstance(expected,dict) and isinstance(actual,dict):
        if set(expected)!=set(actual):return [dict(path=prefix,reason='dictionary_keys')]
        for key in expected:differences.extend(tensor_differences(expected[key],actual[key],f'{prefix}.{key}'))
    elif isinstance(expected,(list,tuple)) and isinstance(actual,type(expected)):
        if len(expected)!=len(actual):return [dict(path=prefix,reason='sequence_length')]
        for i,(a,b) in enumerate(zip(expected,actual)):differences.extend(tensor_differences(a,b,f'{prefix}[{i}]'))
    elif type(expected)!=type(actual) or expected!=actual:
        differences.append(dict(path=prefix,reason='scalar',expected=repr(expected),actual=repr(actual)))
    return differences
