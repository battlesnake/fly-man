"""A small-feature, stateless connectome policy pilot, not a biological simulation.

The signed graph is fixed. Learned interfaces and node gains/biases transform
body observations into muscle commands through two rounds of message passing.
"""

import math

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F


def csr_tensor(matrix):
    matrix = matrix.tocsr().astype(np.float32)
    return torch.sparse_csr_tensor(torch.from_numpy(matrix.indptr.copy()),
                                   torch.from_numpy(matrix.indices.copy()),
                                   torch.from_numpy(matrix.data.copy()), size=matrix.shape)


class FixedSparseMultiply(torch.autograd.Function):
    """Cache the transpose because anatomical weights do not need gradients."""

    @staticmethod
    def forward(ctx, value, operator, transposed):
        ctx.save_for_backward(transposed)
        return torch.sparse.mm(operator, value)

    @staticmethod
    def backward(ctx, gradient):
        (transposed,) = ctx.saved_tensors
        return torch.sparse.mm(transposed, gradient), None, None


def select_interfaces(matrix, inputs, outputs, rounds, seed):
    rng = np.random.default_rng(seed)
    outgoing = np.bincount(matrix.indices, minlength=matrix.shape[0])
    eligible = np.flatnonzero(outgoing > 0)
    input_nodes = np.sort(rng.choice(eligible, inputs, replace=False))
    binary = sparse.csr_matrix((np.ones_like(matrix.data), matrix.indices, matrix.indptr), shape=matrix.shape)
    reached = np.zeros(matrix.shape[0], dtype=np.float32)
    reached[input_nodes] = 1
    for _ in range(rounds):
        reached = (binary @ reached > 0).astype(np.float32)
    reached[input_nodes] = 0
    eligible = np.flatnonzero(reached)
    if len(eligible) < outputs:
        raise ValueError("Too few reachable, disjoint output neurons")
    output_nodes = np.sort(rng.choice(eligible, outputs, replace=False))
    return input_nodes, output_nodes


class ConnectomePolicy(nn.Module):
    def __init__(self, matrix, observation_dim=748, action_dim=100, inputs=1024,
                 outputs=512, rounds=2, seed=20261029, input_nodes=None, output_nodes=None,
                 backend="full", muscle_groups=None, balance_feature_version=None, coordination_basis=None,
                 mechanical_projection=None):
        super().__init__()
        from human_fly.sensory import validate_balance_version, actor_feature_size, FEATURE_SIZE, READOUT_VERSIONS, STABILITY_READOUT_VERSION, COORDINATE_READOUT_VERSION, MECHANICAL_READOUT_VERSION
        self.balance_feature_version = validate_balance_version(balance_feature_version)
        self.base_observation_dim = observation_dim - actor_feature_size(balance_feature_version)
        if self.base_observation_dim < 1:
            raise ValueError('Balance observations must retain a nonempty base observation')
        if rounds < 1 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Require a square graph and at least one message round")
        if input_nodes is None and output_nodes is None:
            input_nodes, output_nodes = select_interfaces(matrix, inputs, outputs, rounds, seed)
        elif input_nodes is None or output_nodes is None:
            raise ValueError("Supply both interfaces or neither")
        input_nodes, output_nodes = np.asarray(input_nodes), np.asarray(output_nodes)
        if np.intersect1d(input_nodes, output_nodes).size:
            raise ValueError("Interfaces must be disjoint; there is no direct input-to-readout route")
        for nodes in (input_nodes, output_nodes):
            if len(np.unique(nodes)) != len(nodes) or np.any(nodes < 0) or np.any(nodes >= matrix.shape[0]):
                raise ValueError("Invalid interface indices")
        if backend not in ("full", "compiled"):
            raise ValueError("Unknown graph backend")
        self.backend = backend
        self.config = {"observation_dim": observation_dim, "action_dim": action_dim,
                       "inputs": len(input_nodes), "outputs": len(output_nodes),
                       "rounds": rounds, "seed": seed, "backend": backend}
        if balance_feature_version:
            self.config['balance_feature_version'] = balance_feature_version
        self.control_dim = action_dim
        self.muscle_group_index = None
        if muscle_groups is not None:
            if not muscle_groups or any(not group for group in muscle_groups):
                raise ValueError('Muscle groups must be nonempty')
            flattened = [i for group in muscle_groups for i in group]
            if sorted(flattened) != list(range(action_dim)):
                raise ValueError('Muscle groups must partition every physical actuator exactly once')
            indices = np.empty(action_dim,dtype=np.int64)
            for group_id,members in enumerate(muscle_groups):
                indices[members] = group_id
            del self.muscle_group_index
            self.register_buffer('muscle_group_index',torch.from_numpy(indices),persistent=False)
            self.control_dim = len(muscle_groups)
            self.config['muscle_groups'] = [list(group) for group in muscle_groups]
        self.neurons = matrix.shape[0]
        self.rounds = rounds
        if backend == "full":
            self.register_buffer("incoming", csr_tensor(matrix), persistent=False)
            self.register_buffer("transposed", csr_tensor(matrix.T), persistent=False)
        else:
            # Work backwards from the readout, keeping every ancestor whose
            # activity (including learned bias) can affect a requested output.
            levels = [None] * (rounds + 1)
            levels[-1] = output_nodes
            for level in range(rounds - 1, 0, -1):
                levels[level] = np.unique(matrix[levels[level + 1]].indices)
            levels[0] = input_nodes  # Other initial activities are exactly zero.
            self.compiled_shapes = []
            for level in range(rounds):
                operator = matrix[levels[level + 1]][:, levels[level]].tocsr()
                self.register_buffer(f"operator_{level}", csr_tensor(operator), persistent=False)
                self.register_buffer(f"transpose_{level}", csr_tensor(operator.T), persistent=False)
                self.register_buffer(f"nodes_{level}", torch.as_tensor(levels[level + 1], dtype=torch.long), persistent=False)
                self.compiled_shapes.append({"rows": operator.shape[0], "columns": operator.shape[1],
                                             "edges": operator.nnz})
        self.register_buffer("input_nodes", torch.as_tensor(input_nodes, dtype=torch.long))
        self.register_buffer("output_nodes", torch.as_tensor(output_nodes, dtype=torch.long))
        self.encoder = nn.Linear(self.base_observation_dim, len(input_nodes))
        self.balance_encoder = None
        if balance_feature_version and balance_feature_version not in READOUT_VERSIONS:
            self.balance_encoder = nn.Linear(FEATURE_SIZE, len(input_nodes), bias=False)
            nn.init.zeros_(self.balance_encoder.weight)
        self.raw_gain = nn.Parameter(torch.full((self.neurons, 1), math.log(math.expm1(.9))))
        self.bias = nn.Parameter(torch.zeros(self.neurons, 1))
        self.decoder = nn.Linear(len(output_nodes), self.control_dim)
        self.impact_decoder = None
        if balance_feature_version in READOUT_VERSIONS:
            self.impact_decoder = nn.Linear(len(output_nodes), self.control_dim, bias=False)
            nn.init.zeros_(self.impact_decoder.weight)
        self.stability_decoder = None
        if balance_feature_version == STABILITY_READOUT_VERSION:
            self.stability_decoder = nn.Linear(len(output_nodes), self.control_dim, bias=False)
            nn.init.zeros_(self.stability_decoder.weight)
        self.coordinate_decoder = None
        if balance_feature_version in (COORDINATE_READOUT_VERSION,MECHANICAL_READOUT_VERSION):
            basis = torch.as_tensor(coordination_basis, dtype=torch.float32)
            if basis.shape != (self.control_dim, 8) or not torch.isfinite(basis).all():
                raise ValueError('Coordinate policy requires a finite command-by-eight basis')
            if torch.linalg.matrix_rank(basis).item() != 8 or torch.any(basis.square().sum(1)>1.000001):
                raise ValueError('Coordinate basis must have rank eight and row norms at most one')
            self.register_buffer('coordination_basis', basis.clone())
            self.config['coordination_basis'] = basis.tolist()
            self.coordinate_decoder = nn.Linear(len(output_nodes), 8, bias=False)
            nn.init.zeros_(self.coordinate_decoder.weight)
        elif coordination_basis is not None:
            raise ValueError('Only the versioned coordinate actor accepts a coordination basis')
        if balance_feature_version == MECHANICAL_READOUT_VERSION:
            from human_fly.foot_feedback import fixed_projection
            projection=torch.as_tensor(mechanical_projection,dtype=torch.float32)
            expected=torch.from_numpy(fixed_projection(len(input_nodes)))
            if projection.shape!=expected.shape or not torch.equal(projection,expected):
                raise ValueError('Mechanical actor requires the fixed qualified projection')
            self.register_buffer('mechanical_projection',projection.clone())
            self.config['mechanical_projection']=projection.tolist()
        elif mechanical_projection is not None:
            raise ValueError('Mechanical projection requires its separate actor version')

    def load_state_dict(self, state_dict, *args, **kwargs):
        if hasattr(self,'mechanical_projection') and 'mechanical_projection' in state_dict:
            if not torch.equal(state_dict['mechanical_projection'].cpu(),self.mechanical_projection.cpu()):
                raise ValueError('Mechanical projection differs from checkpoint configuration')
        if self.coordinate_decoder is not None and 'coordination_basis' in state_dict:
            if not torch.equal(state_dict['coordination_basis'].cpu(), self.coordination_basis.cpu()):
                raise ValueError('Coordinate basis differs from checkpoint configuration')
        if self.backend == "compiled":
            for name in ("input_nodes", "output_nodes"):
                if name in state_dict and not torch.equal(state_dict[name].cpu(), getattr(self, name).cpu()):
                    raise ValueError("Compile using the checkpoint's exact interface nodes before loading weights")
        return super().load_state_dict(state_dict, *args, **kwargs)

    def graph_features(self, observation, silence_readout=False):
        """Normalized output-neuron activity; no direct body-to-action route."""
        if observation.ndim != 2 or observation.shape[1] != self.config['observation_dim']:
            raise ValueError('Policy observation dimension differs from its checkpoint')
        # Extra sensory columns change the row stride. Keep the original body
        # encoder's input layout identical, including small selected world batches.
        signal = self.encoder(observation[:, :self.base_observation_dim].contiguous())
        if self.balance_encoder is not None:
            signal = signal + self.balance_encoder(observation[:, self.base_observation_dim:])
        encoded = torch.tanh(signal)
        if self.backend == "full":
            state = observation.new_zeros((self.neurons, observation.shape[0]))
            state = state.index_copy(0, self.input_nodes, encoded.T)
            gain = F.softplus(self.raw_gain) + .1
            for _ in range(self.rounds):
                message = FixedSparseMultiply.apply(state, self.incoming, self.transposed)
                state = torch.tanh(gain * message + self.bias)
            readout = state[self.output_nodes].T
        else:
            state = encoded.T
            for level in range(self.rounds):
                nodes = getattr(self, f"nodes_{level}")
                message = FixedSparseMultiply.apply(state, getattr(self, f"operator_{level}"),
                                                     getattr(self, f"transpose_{level}"))
                state = torch.tanh((F.softplus(self.raw_gain[nodes]) + .1) * message + self.bias[nodes])
            readout = state.T
        if silence_readout:
            readout = torch.zeros_like(readout)
        return F.layer_norm(readout, (len(self.output_nodes),))

    def base_commands(self, observation, readout):
        """Original motor path, shared by deterministic and sampled correction."""
        signal = self.decoder(readout)
        if self.impact_decoder is not None:
            gate = observation[:, self.base_observation_dim:self.base_observation_dim+1]
            if not torch.isfinite(gate).all() or torch.any((gate < 0) | (gate > 1)):
                raise ValueError('Readout adapter requires an explicit load trace in [0, 1]')
            signal = signal + gate * self.impact_decoder(readout)
        if self.stability_decoder is not None:
            signal = signal + self.stability_decoder(readout)
        return torch.tanh(signal)

    def coordinate_mean(self, observation, silence_readout=False):
        if self.coordinate_decoder is None:
            raise ValueError('Coordinate means require the versioned coordinate head')
        if hasattr(self,'mechanical_projection'):
            from human_fly.foot_feedback import graph_feedback_features
            if observation.ndim!=2 or observation.shape[1]!=self.config['observation_dim']:
                raise ValueError('Mechanical actor observation dimensions differ from checkpoint')
            features=graph_feedback_features(self,observation[:,self.base_observation_dim+1:],self.mechanical_projection,silence=silence_readout)
        else:
            features=self.graph_features(observation,silence_readout)
        return self.coordinate_decoder(features)

    def apply_coordinates(self, base_commands, raw):
        """Deterministic physical transform; PPO scores raw eight-dimensional draws."""
        if self.coordinate_decoder is None or raw.ndim != 2 or raw.shape != (len(base_commands), 8):
            raise ValueError('Expected one raw eight-coordinate action per observation')
        if base_commands.shape != (len(raw), self.control_dim) or not torch.isfinite(raw).all():
            raise ValueError('Invalid coordinate commands')
        offset = torch.clamp(torch.clamp(raw, -.08, .08) @ self.coordination_basis.T, -.1, .1)
        return torch.clamp(base_commands + offset, -1., 1.)

    def coordinate_actions(self, observation, raw, silence_readout=False):
        readout = self.graph_features(observation, silence_readout)
        return self.apply_coordinates(self.base_commands(observation, readout), raw)

    def latent_actions(self, observation, silence_readout=False):
        readout = self.graph_features(observation, silence_readout)
        base = self.base_commands(observation, readout)
        if self.coordinate_decoder is None:
            return base
        raw=self.coordinate_mean(observation,silence_readout) if hasattr(self,'mechanical_projection') else self.coordinate_decoder(readout)
        return self.apply_coordinates(base,raw)

    def expand_actions(self, actions):
        """Fixed muscle interface; PPO scores the latent commands before expansion."""
        return actions if self.muscle_group_index is None else actions[...,self.muscle_group_index]

    def forward(self, observation, silence_readout=False):
        return self.expand_actions(self.latent_actions(observation,silence_readout))


class MLPPolicy(nn.Module):
    """Ordinary imitation baseline; no claim of matching graph parameter count."""

    def __init__(self, observation_dim=748, action_dim=100):
        super().__init__()
        self.config = {"observation_dim": observation_dim, "action_dim": action_dim}
        self.net = nn.Sequential(nn.Linear(observation_dim, 256), nn.Tanh(),
                                 nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, action_dim), nn.Tanh())

    def forward(self, observation, silence_readout=False):
        features = self.net[:4](observation)
        return self.net[4:](torch.zeros_like(features) if silence_readout else features)
