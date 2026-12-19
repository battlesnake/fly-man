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
                 mechanical_projection=None, temporal_dim=0, skill_dim=0, skill_hidden=128, skill_version=1,
                 s4_skill_dim=0, s4_skill_hidden=256, s4_decoder_hidden=384):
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
        self.temporal_encoder = None
        if temporal_dim:
            if int(temporal_dim) < 1:
                raise ValueError("Invalid temporal_dim")
            self.config["temporal_dim"] = int(temporal_dim)
            self.temporal_encoder = nn.Linear(int(temporal_dim), len(input_nodes), bias=False)
            nn.init.zeros_(self.temporal_encoder.weight)
        self.skill_basis = None
        self.skill_proposer = None
        self.recovery_decoder = None
        self.s4_basis = None
        self.s4_proposer = None
        self.s4_alpha_head = None
        self.recovery_decoder_700 = None
        self.s4_bridge_basis = None
        self.s4_bridge_proposer = None
        self.bridge_decoder_700 = None
        self._last_sk_gate = None
        self._last_rec_gate = None
        self.s4_skill_dim = int(s4_skill_dim)
        if skill_dim:
            if int(skill_dim) < 1 or int(temporal_dim) < 1 or self.base_observation_dim != 2304:
                raise ValueError("skill_dim requires 2304 physical observation and causal_delta_v1 temporal_dim")
            sdim = int(skill_dim)
            shid = int(skill_hidden)
            sver = int(skill_version)
            self.skill_version = sver
            self.config["skill_dim"] = sdim
            self.config["skill_hidden"] = shid
            if sver != 1:
                self.config["skill_version"] = sver
            h_dim = 14 if (4 <= sver <= 7) else 8
            p_in = h_dim + 171 + 33 + int(temporal_dim)
            self.skill_basis = nn.Linear(sdim, len(input_nodes), bias=False)
            nn.init.zeros_(self.skill_basis.weight)
            self.skill_proposer = nn.Sequential(
                nn.LayerNorm(p_in),
                nn.Linear(p_in, shid),
                nn.SiLU(),
                nn.Linear(shid, sdim),
            )
            nn.init.zeros_(self.skill_proposer[-1].weight)
            nn.init.zeros_(self.skill_proposer[-1].bias)
            self.register_buffer("skill_vel6_mean", torch.zeros(6, dtype=torch.float32))
            self.register_buffer("skill_vel6_scale", torch.ones(6, dtype=torch.float32))
            if sver >= 2:
                self.register_buffer("skill_rot6_mean", torch.zeros(6, dtype=torch.float32))
                self.register_buffer("skill_rot6_scale", torch.ones(6, dtype=torch.float32))
            if 4 <= sver <= 7:
                self.register_buffer("skill_feet6_mean", torch.zeros(6, dtype=torch.float32))
                self.register_buffer("skill_feet6_scale", torch.ones(6, dtype=torch.float32))
            self.register_buffer("skill_gate_thresh", torch.tensor(999.0, dtype=torch.float32))
            self.register_buffer("skill_gate_scale", torch.tensor(0.45, dtype=torch.float32))
            self.register_buffer("skill_max_amp", torch.tensor(2.5, dtype=torch.float32))
            if (5 <= sver <= 7) or sver == 9:
                self.recovery_decoder = nn.Linear(len(output_nodes), self.control_dim, bias=(sver != 9))
                nn.init.zeros_(self.recovery_decoder.weight)
                if self.recovery_decoder.bias is not None:
                    nn.init.zeros_(self.recovery_decoder.bias)
            elif sver == 10:
                self.recovery_decoder = nn.Sequential(
                    nn.Linear(len(output_nodes), 256, bias=False),
                    nn.SiLU(),
                    nn.Linear(256, self.control_dim, bias=False),
                )
                nn.init.zeros_(self.recovery_decoder[-1].weight)
            if sver in (11, 12, 13) and int(s4_skill_dim) > 0:
                s4d = int(s4_skill_dim)
                s4h = int(s4_skill_hidden)
                s4dh = int(s4_decoder_hidden)
                self.config["s4_skill_dim"] = s4d
                self.config["s4_skill_hidden"] = s4h
                self.config["s4_decoder_hidden"] = s4dh
                self.s4_basis = nn.Linear(s4d, len(input_nodes), bias=False)
                nn.init.normal_(self.s4_basis.weight, mean=0.0, std=0.05)
                self.s4_proposer = nn.Sequential(
                    nn.LayerNorm(p_in),
                    nn.Linear(p_in, s4h),
                    nn.SiLU(),
                    nn.Linear(s4h, s4h),
                    nn.SiLU(),
                    nn.Linear(s4h, s4d),
                )
                for mod in self.s4_proposer:
                    if isinstance(mod, nn.Linear):
                        nn.init.orthogonal_(mod.weight, gain=1.0)
                        nn.init.zeros_(mod.bias)
                nn.init.orthogonal_(self.s4_proposer[-1].weight, gain=0.05)
                self.recovery_decoder_700 = nn.Sequential(
                    nn.Linear(len(output_nodes), s4dh),
                    nn.SiLU(),
                    nn.Linear(s4dh, action_dim),
                )
                nn.init.orthogonal_(self.recovery_decoder_700[0].weight, gain=1.0)
                nn.init.zeros_(self.recovery_decoder_700[0].bias)
                nn.init.orthogonal_(self.recovery_decoder_700[-1].weight, gain=0.05)
                nn.init.zeros_(self.recovery_decoder_700[-1].bias)
                self.register_buffer("s4_max_amp", torch.tensor(4.5, dtype=torch.float32))
                if sver == 12:
                    self.s4_alpha_head = nn.Sequential(
                        nn.LayerNorm(p_in),
                        nn.Linear(p_in, 128),
                        nn.SiLU(),
                        nn.Linear(128, 1),
                    )
                    nn.init.orthogonal_(self.s4_alpha_head[1].weight, gain=1.0)
                    nn.init.zeros_(self.s4_alpha_head[1].bias)
                    nn.init.orthogonal_(self.s4_alpha_head[-1].weight, gain=0.01)
                    nn.init.constant_(self.s4_alpha_head[-1].bias, 3.0)
                if sver == 13:
                    self.s4_bridge_basis = nn.Linear(s4d, len(input_nodes), bias=False)
                    nn.init.normal_(self.s4_bridge_basis.weight, mean=0.0, std=0.05)
                    self.s4_bridge_proposer = nn.Sequential(
                        nn.LayerNorm(p_in),
                        nn.Linear(p_in, s4h),
                        nn.SiLU(),
                        nn.Linear(s4h, s4h),
                        nn.SiLU(),
                        nn.Linear(s4h, s4d),
                    )
                    for mod in self.s4_bridge_proposer:
                        if isinstance(mod, nn.Linear):
                            nn.init.orthogonal_(mod.weight, gain=1.0)
                            nn.init.zeros_(mod.bias)
                    nn.init.orthogonal_(self.s4_bridge_proposer[-1].weight, gain=0.05)
                    self.bridge_decoder_700 = nn.Sequential(
                        nn.Linear(len(output_nodes), s4dh),
                        nn.SiLU(),
                        nn.Linear(s4dh, action_dim),
                    )
                    nn.init.orthogonal_(self.bridge_decoder_700[0].weight, gain=1.0)
                    nn.init.zeros_(self.bridge_decoder_700[0].bias)
                    nn.init.orthogonal_(self.bridge_decoder_700[-1].weight, gain=0.05)
                    nn.init.zeros_(self.bridge_decoder_700[-1].bias)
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

    def skill_instability(self, observation, temporal):
        base = observation[:, :self.base_observation_dim]
        if temporal is None:
            tdim = self.temporal_encoder.in_features if self.temporal_encoder is not None else 378
            temporal = base.new_zeros((len(base), tdim))
        vel6 = base[:, 86:92] * self.skill_vel6_scale + self.skill_vel6_mean
        dvx = vel6[:, 0] - base[:, 2301]
        dvy = vel6[:, 1] - base[:, 2302]
        v_err = torch.hypot(dvx, dvy)
        omega_rp = torch.hypot(vel6[:, 3], vel6[:, 4])
        de_xy_phys = (temporal[:, 189 + 86:189 + 88] / 2.5) * self.skill_vel6_scale[:2]
        dv_100ms = torch.hypot(de_xy_phys[:, 0], de_xy_phys[:, 1])
        sver = getattr(self, "skill_version", 1)
        if sver >= 2:
            # Physical pelvis rotation[:, :2] = [r00(hx), r01, r10(hy), r11, r20(pitch_z), r21(up_z)]
            rot6 = base[:, 1:7] * self.skill_rot6_scale + self.skill_rot6_mean
            hx, hy = rot6[:, 0], rot6[:, 2]
            hn = torch.hypot(hx, hy).clamp_min(1e-6)
            c, s = hx / hn, hy / hn
            v_err_fwd = c * dvx + s * dvy
            v_err_lat = -s * dvx + c * dvy
            w_roll = c * vel6[:, 3] + s * vel6[:, 4]
            w_pitch = -s * vel6[:, 3] + c * vel6[:, 4]
            pitch_z = rot6[:, 4]
            up_z = rot6[:, 5].clamp(-1.0, 1.0)
            tilt_sin = (1.0 - up_z.square()).clamp_min(0.0).sqrt()
            v_err_use = v_err
            if sver >= 3:
                ema_v_norm = base[:, 86:88] - (temporal[:, 189 + 86:189 + 88] / 2.5)
                ema_v = ema_v_norm * self.skill_vel6_scale[:2] + self.skill_vel6_mean[:2]
                v_err_ema = torch.hypot(ema_v[:, 0] - base[:, 2301], ema_v[:, 1] - base[:, 2302])
                v_err_use = torch.maximum(v_err, 0.90 * v_err_ema)
            dv_scale = 0.60 if (4 <= sver <= 7) else 0.44
            v_scale = 0.46 if (4 <= sver <= 7) else 0.52
            tilt_scale = 0.24 if (4 <= sver <= 7) else 0.28
            instab = torch.maximum(
                torch.maximum(v_err_use / v_scale, tilt_sin / tilt_scale),
                torch.maximum(omega_rp / 2.1, dv_100ms / dv_scale),
            )
            if 4 <= sver <= 7:
                cmd_x, cmd_y = base[:, 2301], base[:, 2302]
                cn = torch.hypot(cmd_x, cmd_y).clamp_min(1e-6)
                cu, su = cmd_x / cn, cmd_y / cn
                yaw_sin = cu * s - su * c
                yaw_cos_err = 1.0 - (cu * c + su * s)
                feet6 = base[:, 2277:2283] * self.skill_feet6_scale + self.skill_feet6_mean
                r_rel, l_rel = feet6[:, 0:3], feet6[:, 3:6]
                w_r = torch.sigmoid((l_rel[:, 2] - r_rel[:, 2]) / 0.018)
                sup_rel_xy = w_r[:, None] * r_rel[:, :2] + (1.0 - w_r)[:, None] * l_rel[:, :2]
                com_over_sup = -sup_rel_xy
                xcom_over_sup = com_over_sup + vel6[:, :2] / 3.13
                com_lat = -s * com_over_sup[:, 0] + c * com_over_sup[:, 1]
                xcom_fwd = c * xcom_over_sup[:, 0] + s * xcom_over_sup[:, 1]
                xcom_lat = -s * xcom_over_sup[:, 0] + c * xcom_over_sup[:, 1]
                yaw_instab = torch.maximum(
                    (yaw_sin.abs() - 0.24).clamp_min(0.0) / 0.16,
                    (vel6[:, 5].abs() - 1.35).clamp_min(0.0) / 1.05,
                )
                outward_xcom = w_r * (-xcom_lat) + (1.0 - w_r) * xcom_lat
                inward_xcom = w_r * xcom_lat + (1.0 - w_r) * (-xcom_lat)
                xcom_lat_instab = torch.maximum(
                    (outward_xcom - 0.02).clamp_min(0.0) / 0.08,
                    (inward_xcom - 0.38).clamp_min(0.0) / 0.12,
                )
                back_xcom_instab = (0.04 - xcom_fwd).clamp_min(0.0) / 0.12
                instab = torch.maximum(
                    instab,
                    torch.maximum(yaw_instab, torch.maximum(xcom_lat_instab, back_xcom_instab)),
                )
                if sver >= 7:
                    # Asymmetric forward deceleration & upper-body (spine/shoulder/arm) impact velocity:
                    # On calm walking (2800 ticks), min(v_fwd) = +0.687 m/s and max(ub_vel) = 11.67,
                    # whereas backward/shoulder shoves cross v_fwd < 0.60 or ub_vel > 12.2 within 60-100 ms!
                    v_fwd_h = c * vel6[:, 0] + s * vel6[:, 1]
                    v_fwd_c = cu * vel6[:, 0] + su * vel6[:, 1]
                    v_fwd_min = torch.minimum(v_fwd_h, v_fwd_c)
                    slow_instab = (0.675 - v_fwd_min).clamp_min(0.0) / 0.080
                    ub_vel = torch.linalg.vector_norm(base[:, 122:171], dim=1)
                    ub_instab = (ub_vel - 11.55).clamp_min(0.0) / 0.72
                    instab = torch.maximum(instab, torch.maximum(slow_instab, ub_instab))
                h_err = torch.stack((
                    v_err_fwd, v_err_lat, vel6[:, 2], w_roll, w_pitch, vel6[:, 5],
                    pitch_z, 1.0 - up_z,
                    yaw_sin, yaw_cos_err, xcom_fwd, xcom_lat, com_lat, 2.0 * w_r - 1.0,
                ), dim=-1)
            else:
                h_err = torch.stack((v_err_fwd, v_err_lat, vel6[:, 2], w_roll, w_pitch, vel6[:, 5], pitch_z, 1.0 - up_z), dim=-1)
            if sver in (9, 10):
                v_fwd_min = torch.minimum(c * vel6[:, 0] + s * vel6[:, 1], vel6[:, 0])
                slow_instab = (0.65 - v_fwd_min).clamp_min(0.0) / 0.05
                yaw_instab = torch.maximum(
                    torch.maximum(
                        (s.abs() - 0.24).clamp_min(0.0) / 0.08,
                        (0.905 - rot6[:, 0]).clamp_min(0.0) / 0.015,
                    ),
                    (vel6[:, 5].abs() - 1.75).clamp_min(0.0) / 0.50,
                )
                lat_instab = (vel6[:, 1].abs() - 0.52).clamp_min(0.0) / 0.08
                ub_vel = torch.linalg.vector_norm(base[:, 122:171], dim=1)
                ub_instab = (ub_vel - 13.0).clamp_min(0.0) / 0.55
                instab = torch.maximum(
                    instab,
                    torch.maximum(
                        torch.maximum(slow_instab, yaw_instab),
                        torch.maximum(lat_instab, ub_instab),
                    ),
                )
        else:
            hx, hy = base[:, 1], base[:, 3]
            hn = torch.hypot(hx, hy).clamp_min(1e-6)
            c, s = hx / hn, hy / hn
            v_err_fwd = c * dvx + s * dvy
            v_err_lat = -s * dvx + c * dvy
            w_roll = c * vel6[:, 3] + s * vel6[:, 4]
            w_pitch = -s * vel6[:, 3] + c * vel6[:, 4]
            hz, lz = base[:, 5], base[:, 6]
            tilt = torch.hypot(hz, lz)
            instab = torch.maximum(
                torch.maximum(v_err / 0.55, tilt / 0.25),
                torch.maximum(omega_rp / 2.2, dv_100ms / 0.48),
            )
            h_err = torch.stack((v_err_fwd, v_err_lat, vel6[:, 2], w_roll, w_pitch, vel6[:, 5], hz, lz), dim=-1)
        feat = torch.cat((h_err, base[:, :171], base[:, 2271:2304], temporal), dim=-1)
        return feat, instab

    def skill_features_and_gate(self, observation, temporal):
        feat, instab = self.skill_instability(observation, temporal)
        gate = F.relu((instab - self.skill_gate_thresh) / self.skill_gate_scale.clamp_min(1e-3)).clamp_max(1.0)
        return feat, gate[:, None]

    def skill_mean_and_gate(self, observation, temporal):
        feat, gate = self.skill_features_and_gate(observation, temporal)
        mu = self.skill_max_amp * torch.tanh(self.skill_proposer(feat))
        return mu, gate

    def skill_signal_and_gate(self, observation, temporal, skill_override=None, force_open_gate=False):
        feat, gate = self.skill_features_and_gate(observation, temporal)
        z = (self.skill_max_amp * torch.tanh(self.skill_proposer(feat))) if skill_override is None else skill_override
        eff_gate = torch.ones_like(gate) if force_open_gate else gate
        return self.skill_basis(eff_gate * z), eff_gate

    def skill_signal(self, observation, temporal, skill_override=None, force_open_gate=False):
        return self.skill_signal_and_gate(
            observation, temporal, skill_override=skill_override, force_open_gate=force_open_gate
        )[0]

    def s4_latent_mean(self, observation, temporal):
        feat, _ = self.skill_features_and_gate(observation, temporal)
        return self.s4_max_amp * torch.tanh(self.s4_proposer(feat))

    def s4_alpha_logit(self, observation, temporal):
        feat, _ = self.skill_features_and_gate(observation, temporal)
        return 4.0 * torch.tanh(self.s4_alpha_head(feat) / 4.0)

    def s4_bridge_latent_mean(self, observation, temporal):
        feat, _ = self.skill_features_and_gate(observation, temporal)
        return self.s4_max_amp * torch.tanh(self.s4_bridge_proposer(feat))

    def _propagate_signal(self, signal, silence_readout=False):
        encoded = torch.tanh(signal)
        if self.backend == "full":
            state = signal.new_zeros((self.neurons, signal.shape[0]))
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

    def graph_features_bridge(self, observation, silence_readout=False, temporal=None, skill_override=None):
        """Post-recovery stand-up-and-walk FlyWire connectome readout (`skill_version == 13`, mode 2)."""
        if observation.ndim != 2 or observation.shape[1] != self.config['observation_dim']:
            raise ValueError('Policy observation dimension differs from its checkpoint')
        signal = self.encoder(observation[:, :self.base_observation_dim].contiguous())
        if self.balance_encoder is not None:
            signal = signal + self.balance_encoder(observation[:, self.base_observation_dim:])
        if self.temporal_encoder is not None:
            if temporal is None:
                temporal = observation.new_zeros((len(observation), self.temporal_encoder.in_features))
            signal = signal + self.temporal_encoder(temporal)
        if self.skill_basis is not None and self.skill_proposer is not None:
            sk_sig, sk_gate = self.skill_signal_and_gate(observation, temporal)
            self._last_sk_gate = sk_gate
            signal = (1.0 - 0.50 * sk_gate) * signal + sk_sig
        z_br = self.s4_bridge_latent_mean(observation, temporal) if skill_override is None else skill_override
        s4_br_sig = self.s4_bridge_basis(z_br)
        raw_sig = 0.35 * signal + s4_br_sig
        sig_rms = (raw_sig.square().mean(dim=1, keepdim=True) + 1e-8).sqrt()
        bounded_sig = raw_sig * (6.8 / sig_rms).clamp_max(1.0)
        return self._propagate_signal(bounded_sig, silence_readout=silence_readout)

    def commands_700_bridge_pre_tanh(self, readout):
        """Pre-tanh 700-muscle logits from `bridge_decoder_700`."""
        return 3.5 * torch.tanh(self.bridge_decoder_700(readout) / 3.5)

    def commands_700_bridge(self, readout):
        """Post-tanh 700-muscle commands for mode-2 stand-up-and-walk."""
        return torch.tanh(self.commands_700_bridge_pre_tanh(readout))

    def graph_features(self, observation, silence_readout=False, temporal=None, skill_override=None, force_open_gate=False, rec_gate=None):
        """Normalized output-neuron activity; no direct body-to-action route."""
        if observation.ndim != 2 or observation.shape[1] != self.config['observation_dim']:
            raise ValueError('Policy observation dimension differs from its checkpoint')
        # Extra sensory columns change the row stride. Keep the original body
        # encoder's input layout identical, including small selected world batches.
        signal = self.encoder(observation[:, :self.base_observation_dim].contiguous())
        if self.balance_encoder is not None:
            signal = signal + self.balance_encoder(observation[:, self.base_observation_dim:])
        if self.temporal_encoder is not None:
            if temporal is None:
                temporal = observation.new_zeros((len(observation), self.temporal_encoder.in_features))
            signal = signal + self.temporal_encoder(temporal)
        self._last_sk_gate = None
        self._last_rec_gate = None
        if self.skill_basis is not None and self.skill_proposer is not None:
            sver_gf = getattr(self, "skill_version", 1)
            if sver_gf in (11, 12, 13):
                sk_sig, sk_gate = self.skill_signal_and_gate(observation, temporal)
                self._last_sk_gate = sk_gate
                signal = (1.0 - 0.50 * sk_gate) * signal + sk_sig
                if self.s4_basis is not None and self.s4_proposer is not None:
                    if force_open_gate:
                        eff_rg = observation.new_ones((len(observation), 1))
                    elif rec_gate is None:
                        eff_rg = observation.new_zeros((len(observation), 1))
                    else:
                        eff_rg = rec_gate.to(device=observation.device, dtype=observation.dtype).reshape(len(observation), 1)
                    self._last_rec_gate = eff_rg
                    z_s4 = self.s4_latent_mean(observation, temporal) if skill_override is None else skill_override
                    s4_sig = self.s4_basis(eff_rg * z_s4)
                    raw_sig = (1.0 - 0.65 * eff_rg) * signal + s4_sig
                    sig_rms = (raw_sig.square().mean(dim=1, keepdim=True) + 1e-8).sqrt()
                    bounded_sig = raw_sig * (6.8 / sig_rms).clamp_max(1.0)
                    signal = torch.where(eff_rg > 0, bounded_sig, signal)
            else:
                sk_sig, sk_gate = self.skill_signal_and_gate(
                    observation, temporal, skill_override=skill_override, force_open_gate=force_open_gate
                )
                self._last_sk_gate = sk_gate
                if sver_gf in (8, 9, 10):
                    signal = (1.0 - 0.50 * sk_gate) * signal + sk_sig
                    sig_rms = (signal.square().mean(dim=1, keepdim=True) + 1e-8).sqrt()
                    signal = signal * (6.8 / sig_rms).clamp_max(1.0)
                elif sver_gf >= 6:
                    sig_rms = (signal.square().mean(dim=1, keepdim=True) + 1e-8).sqrt()
                    bounded_sig = signal * (5.0 / sig_rms).clamp_max(1.0)
                    base_sig = signal + sk_gate * (bounded_sig - signal)
                    signal = (1.0 - 0.80 * sk_gate) * base_sig + sk_sig
                elif sver_gf >= 5:
                    sig_rms = (signal.square().mean(dim=1, keepdim=True) + 1e-8).sqrt()
                    bounded_sig = signal * (6.0 / sig_rms).clamp_max(1.0)
                    base_sig = signal + sk_gate * (bounded_sig - signal)
                    sk_rms = (sk_sig.square().mean(dim=1, keepdim=True) + 1e-8).sqrt()
                    takeover = sk_gate * (sk_rms / 2.2).clamp_max(1.0)
                    signal = (1.0 - 0.78 * takeover) * base_sig + sk_sig
                elif sver_gf >= 4:
                    sig_rms = (signal.square().mean(dim=1, keepdim=True) + 1e-8).sqrt()
                    bounded_sig = signal * (5.5 / sig_rms).clamp_max(1.0)
                    base_sig = signal + sk_gate * (bounded_sig - signal)
                    signal = (1.0 - 0.85 * sk_gate) * base_sig + sk_sig
                elif sver_gf >= 3:
                    signal = (1.0 - 0.50 * sk_gate) * signal + sk_sig
                else:
                    signal = signal + sk_sig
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

    def base_commands_pre_tanh(self, observation, readout, sk_gate=None):
        """Pre-tanh 138-group logits strictly from 512 FlyWire output neurons."""
        signal = self.decoder(readout)
        if self.impact_decoder is not None:
            gate = observation[:, self.base_observation_dim:self.base_observation_dim+1]
            if not torch.isfinite(gate).all() or torch.any((gate < 0) | (gate > 1)):
                raise ValueError('Readout adapter requires an explicit load trace in [0, 1]')
            signal = signal + gate * self.impact_decoder(readout)
        if self.stability_decoder is not None:
            signal = signal + self.stability_decoder(readout)
        if self.recovery_decoder is not None:
            g = self._last_sk_gate if sk_gate is None else sk_gate
            if g is not None:
                sver_bc = getattr(self, "skill_version", 1)
                if sver_bc == 10:
                    u_rec = 4.0 * torch.tanh(self.recovery_decoder(readout) / 4.0)
                    signal = signal + g * u_rec
                elif sver_bc == 9:
                    u_unsat = 0.25 + 1.25 * torch.tanh((signal - 0.25) / 1.25)
                    u_base = signal + g * (u_unsat - signal)
                    u_rec = 2.6 * torch.tanh(self.recovery_decoder(readout) / 2.6)
                    signal = u_base + g * u_rec
                elif sver_bc >= 7:
                    u_unsat = 0.30 + 1.15 * torch.tanh((signal - 0.30) / 1.15)
                    u_base = signal + g * (u_unsat - signal)
                    u_rec = 0.20 + 1.55 * torch.tanh(self.recovery_decoder(readout) / 1.55)
                    signal = (1.0 - 0.75 * g) * u_base + (0.75 * g) * u_rec
                elif sver_bc >= 6:
                    u_unsat = 1.35 * torch.tanh(signal / 1.35)
                    u_base = signal + g * (u_unsat - signal)
                    signal = (1.0 - 0.65 * g) * u_base + g * self.recovery_decoder(readout)
                else:
                    signal = signal + g * self.recovery_decoder(readout)
        return signal

    def base_commands(self, observation, readout, sk_gate=None):
        """Original motor path, shared by deterministic and sampled correction."""
        return torch.tanh(self.base_commands_pre_tanh(observation, readout, sk_gate=sk_gate))

    def commands_700_pre_tanh(self, observation, readout, group_index, rec_gate=None):
        """Pre-tanh full 700-muscle commands (frozen 138-group calm + gated 700-muscle recovery)."""
        pre_base_700 = self.base_commands_pre_tanh(observation, readout)[..., group_index]
        if self.recovery_decoder_700 is not None:
            if rec_gate is None:
                g = self._last_rec_gate
            else:
                g = rec_gate.to(device=readout.device, dtype=readout.dtype).reshape(len(readout), 1)
            if g is not None:
                u_rec_700 = 3.5 * torch.tanh(self.recovery_decoder_700(readout) / 3.5)
                return torch.where(g > 0, (1.0 - g) * pre_base_700 + g * u_rec_700, pre_base_700)
        return pre_base_700

    def commands_700(self, observation, readout, group_index, rec_gate=None):
        """Post-tanh full 700-muscle commands."""
        return torch.tanh(self.commands_700_pre_tanh(observation, readout, group_index, rec_gate=rec_gate))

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
