"""Stage 5 Interior-Trigger FlyWire Connectome Binary-DAC Policy (`flywire-dac-v1`).

Uses ONLY 100%-unmodified real FlyWire v783 signed anatomical edges (`incoming_l2.npz`)
and the mined circuit topology in `configs/flywire_command_dac_v1.json`:
  - Upstream Sensory/Vision Branch (`S -> L_pre -> U`, 2 hops): reaches all 24 interior triggers `U`
    (`optogenetic_clamp=True` injects binary `{0,1}^{24}` at `U`; `False` allows upstream `S` drive).
  - Unmodified Real FlyWire Binary-DAC Hub Layer (`U -> H`): computes `h = tanh(hub_gain * (W_uh @ u))`
    strictly via frozen FlyWire synapses (`0` cross-axis synapses across axes `[h_fwd, h_lat, h_turn, h_height]`).
  - Downstream Axis Command Branch (`H -> L_post -> M`, 2 hops): expands `H` into motor readout `M`.
  - Fast Proprioceptive Reflex Branch (`P -> L_prop -> M`, 2 hops): processes 2304-D body state +
    378-D causal deltas into the same readout `M` (`0` direct `P -> H` synapses; zero command input enters `P`).
  - Motor Decoder (`M -> 700` muscles) + `silence_hubs` causal ablation support.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F

from human_fly.common_students import TEMPORAL_DIM, causal_delta_step
from human_fly.connectome import PROCESSED
from human_fly.graph_policy import FixedSparseMultiply, csr_tensor

DEFAULT_DAC_CONFIG = Path('configs/flywire_command_dac_v1.json')


def compile_two_hop_submatrix(matrix: sparse.csr_matrix, src_nodes: np.ndarray, dst_nodes: np.ndarray):
    """Extract exact 2-hop unmodified FlyWire submatrices (`L1 <- src`, `dst <- L1`) with nonzero paths."""
    src_nodes = np.asarray(src_nodes, dtype=np.int64)
    dst_nodes = np.asarray(dst_nodes, dtype=np.int64)
    cand_out = np.unique(matrix[:, src_nodes].nonzero()[0])
    cand_in = np.unique(matrix[dst_nodes].indices)
    l1_nodes = np.intersect1d(cand_out, cand_in)
    if len(l1_nodes) == 0:
        raise ValueError('No 2-hop unmodified FlyWire paths between src_nodes and dst_nodes')
    op0 = matrix[l1_nodes][:, src_nodes].tocsr()
    op1 = matrix[dst_nodes][:, l1_nodes].tocsr()
    op0.sort_indices()
    op1.sort_indices()
    return l1_nodes, op0, op1


def _mm_op(op: torch.Tensor, op_t: torch.Tensor, dense_buf: torch.Tensor | None, x_col: torch.Tensor) -> torch.Tensor:
    if dense_buf is not None:
        return dense_buf @ x_col
    return FixedSparseMultiply.apply(x_col, op, op_t)


def cmd4_to_hub_targets(cmd4: torch.Tensor) -> torch.Tensor:
    """Calibrated monotonic map from physical `cmd4 = [v_fwd, v_lat, yaw_rate, height_cmd]` -> desired `h ∈ [-0.90, 0.90]^4`."""
    vf = cmd4[..., 0]
    h_fwd = torch.where(vf >= 0.0, vf / 2.40, vf / 0.45).clamp(-0.90, 0.90)
    h_lat = (cmd4[..., 1] / 0.90).clamp(-0.90, 0.90)
    h_turn = (cmd4[..., 2] / 1.25).clamp(-0.90, 0.90)
    hc = cmd4[..., 3]
    h_height = torch.where(hc >= 0.0, hc / 0.06, hc / 0.25).clamp(-0.90, 0.90)
    return torch.stack((h_fwd, h_lat, h_turn, h_height), dim=-1)


def hub_targets_to_cmd4(h_vals: torch.Tensor) -> torch.Tensor:
    """Inverse calibrated map from continuous hub activity `h ∈ [-1, 1]^4` -> physical `cmd4`."""
    hf = h_vals[..., 0]
    v_fwd = torch.where(hf >= 0.0, hf * 2.40, hf * 0.45)
    v_lat = h_vals[..., 1] * 0.90
    yaw_rate = h_vals[..., 2] * 1.25
    hh = h_vals[..., 3]
    height_cmd = torch.where(hh >= 0.0, hh * 0.06, hh * 0.25)
    return torch.stack((v_fwd, v_lat, yaw_rate, height_cmd), dim=-1)


class BinaryDACCodec:
    """Lookup table mapping continuous axis targets <-> strictly binary `{0,1}^{24}` FlyWire trigger codes."""

    def __init__(self, dac_cfg: dict, device: torch.device = torch.device('cpu')):
        self.axis_names = list(dac_cfg['axis_names'])
        self.bits_by_axis = []
        self.vals_by_axis = []
        for ax in self.axis_names:
            table = sorted(dac_cfg['axes'][ax]['dac_lookup_table'], key=lambda r: float(r['hub_value']))
            bits = torch.tensor([r['bits'] for r in table], dtype=torch.float32, device=device)  # (64, 6)
            vals = torch.tensor([float(r['hub_value']) for r in table], dtype=torch.float32, device=device)  # (64,)
            self.bits_by_axis.append(bits)
            self.vals_by_axis.append(vals)
        self.device = device

    def to(self, device: torch.device) -> 'BinaryDACCodec':
        self.device = device
        self.bits_by_axis = [b.to(device) for b in self.bits_by_axis]
        self.vals_by_axis = [v.to(device) for v in self.vals_by_axis]
        return self

    @torch.no_grad()
    def encode_hub_values(self, h_des: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map `(B, 4)` desired hub values -> `(u_bin (B, 24), h_quant (B, 4))` using exact FlyWire DAC table."""
        u_parts, h_parts = [], []
        for a_idx in range(len(self.axis_names)):
            vals = self.vals_by_axis[a_idx]  # (64,)
            bits = self.bits_by_axis[a_idx]  # (64, 6)
            idx = (h_des[:, a_idx:a_idx + 1] - vals.unsqueeze(0)).abs().argmin(dim=1)
            u_parts.append(bits[idx])
            h_parts.append(vals[idx])
        return torch.cat(u_parts, dim=-1), torch.stack(h_parts, dim=-1)

    @torch.no_grad()
    def encode_cmd4(self, cmd4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map physical `cmd4` -> `(u_bin (B, 24), h_quant (B, 4), cmd4_quant (B, 4))`."""
        h_des = cmd4_to_hub_targets(cmd4)
        u_bin, h_quant = self.encode_hub_values(h_des)
        return u_bin, h_quant, hub_targets_to_cmd4(h_quant)


_BIT6_WEIGHTS = (32, 16, 8, 4, 2, 1)


def _axis_mirror_lut(table: list[dict], device: torch.device) -> torch.Tensor:
    lut = torch.zeros((64, 6), dtype=torch.float32, device=device)
    vals = torch.tensor([float(r['hub_value']) for r in table], dtype=torch.float32, device=device)
    bits = torch.tensor([r['bits'] for r in table], dtype=torch.float32, device=device)
    w = torch.tensor(_BIT6_WEIGHTS, dtype=torch.long, device=device)
    codes = (bits.round().long() * w.unsqueeze(0)).sum(dim=-1)
    code_to_row = {int(c.item()): idx for idx, c in enumerate(codes)}
    for code_i in range(64):
        row_i = code_to_row[code_i]
        opp_idx = int((vals + vals[row_i]).abs().argmin().item())
        lut[code_i] = bits[opp_idx]
    return lut


def build_dac_u_mirror_lut(
    dac_cfg: dict,
    device: torch.device = torch.device('cpu'),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute 64-entry LUTs `(lut_lat, lut_turn)` negating lateral and turn binary trigger codes."""
    ax_map = dac_cfg['axes']
    lat_key = 'h_lat' if 'h_lat' in ax_map else 'lat'
    turn_key = 'h_turn' if 'h_turn' in ax_map else 'turn'
    lut_lat = _axis_mirror_lut(ax_map[lat_key]['dac_lookup_table'], device)
    lut_turn = _axis_mirror_lut(ax_map[turn_key]['dac_lookup_table'], device)
    return lut_lat, lut_turn


def mirror_u_binary(
    u_bin: torch.Tensor,
    lut_lat: torch.Tensor,
    lut_turn: torch.Tensor,
) -> torch.Tensor:
    """Sagittal-mirror 24-bit `U` code (`lat` [6:12] and `turn` [12:18] negated, `fwd`/`height` unchanged)."""
    w = torch.tensor(_BIT6_WEIGHTS, dtype=torch.long, device=u_bin.device).unsqueeze(0)
    lat_idx = (u_bin[:, 6:12].round().long() * w).sum(dim=-1).clamp(0, 63)
    turn_idx = (u_bin[:, 12:18].round().long() * w).sum(dim=-1).clamp(0, 63)
    return torch.cat((u_bin[:, 0:6], lut_lat[lat_idx], lut_turn[turn_idx], u_bin[:, 18:24]), dim=-1)


def to_yaw_invariant_raw(raw_2304: torch.Tensor, *, zero_oracle_linvel: bool = False) -> torch.Tensor:
    """Rotate world-space root orientation, velocities, and landmark offsets into heading-local ego frame.

    Uses singularity-free SO(3) `pelvis_heading_cs` (`col2 = col0 x col1`) so prone, supine, side-lying,
    and inverted dive-roll poses never suffer ±90°/180° heading snaps.
    At `yaw == 0` (facing +X upright), this transform is the exact identity so existing checkpoints warm-start cleanly.
    When `zero_oracle_linvel=True`, world linear velocity `raw_2304[..., 86:89]` is unconditionally zeroed BEFORE
    normalization and `causal_delta_step` so zero oracle linear velocity can ever leak into `x_norm` or `d_feat`.
    """
    from human_fly.axis_symmetry import pelvis_heading_cs

    ch, sh = pelvis_heading_cs(raw_2304)
    r00, r01 = raw_2304[..., 1], raw_2304[..., 2]
    r10, r11 = raw_2304[..., 3], raw_2304[..., 4]

    out = raw_2304.clone()
    # Pelvis X-axis (r00, r10) & Y-axis (r01, r11) in heading-local XY
    out[..., 1] = ch * r00 + sh * r10
    out[..., 3] = -sh * r00 + ch * r10
    out[..., 2] = ch * r01 + sh * r11
    out[..., 4] = -sh * r01 + ch * r11
    # Pelvis linear velocity (86:89) — zeroed when zero_oracle_linvel=True, else heading-local XY + world Z
    if zero_oracle_linvel:
        out[..., 86:89] = 0.0
    else:
        vx, vy = raw_2304[..., 86], raw_2304[..., 87]
        out[..., 86] = ch * vx + sh * vy
        out[..., 87] = -sh * vx + ch * vy
    # Pelvis angular velocity / gyro (89, 90) in heading-local XY
    wx, wy = raw_2304[..., 89], raw_2304[..., 90]
    out[..., 89] = ch * wx + sh * wy
    out[..., 90] = -sh * wx + ch * wy
    # 6 key-body landmark offsets (2271..2289, 6 x 3) in heading-local XY
    for k in range(6):
        b = 2271 + 3 * k
        kx, ky = raw_2304[..., b], raw_2304[..., b + 1]
        out[..., b] = ch * kx + sh * ky
        out[..., b + 1] = -sh * kx + ch * ky
    return out


class FlyWireDACPolicy(nn.Module):
    """Interior-trigger multi-axis binary-DAC connectome policy built on unmodified FlyWire v783 edges."""

    def __init__(
        self,
        matrix: sparse.csr_matrix,
        dac_cfg: dict,
        mean: np.ndarray | torch.Tensor,
        scale: np.ndarray | torch.Tensor,
        *,
        arithmetic: str = 'dense',
        vision_dim: int = 128,
        vision_hidden: int = 0,
        decoder_hidden: int = 384,
        decoder_layers: int = 1,
        prop_hidden: int = 0,
        terrain_dim: int = 0,
        seed: int = 20261217,
        norm_mode: str = 'clamp',
        yaw_invariant_prop: bool = False,
        zero_oracle_linvel: bool = False,
        postural_shunt: bool = False,
    ):
        super().__init__()
        if arithmetic not in ('sparse', 'dense'):
            raise ValueError(f'Unknown arithmetic mode: {arithmetic}')
        if norm_mode not in ('clamp', 'soft_tail'):
            raise ValueError(f'Unknown norm_mode: {norm_mode}')
        self.arithmetic = arithmetic
        self.norm_mode = str(norm_mode)
        self.yaw_invariant_prop = bool(yaw_invariant_prop)
        self.zero_oracle_linvel = bool(zero_oracle_linvel)
        self.postural_shunt = bool(postural_shunt)
        self.dac_cfg = dac_cfg
        self.axis_names = list(dac_cfg['axis_names'])
        self.vision_dim = int(vision_dim)
        self.vision_hidden = int(vision_hidden)
        self.decoder_hidden = int(decoder_hidden)
        self.decoder_layers = int(decoder_layers)
        self.prop_hidden = int(prop_hidden)
        self.terrain_dim = int(terrain_dim)
        self.seed = int(seed)
        self.obs_clamp = 10.0

        mean_t = torch.as_tensor(mean, dtype=torch.float32).clone()
        scale_t = torch.as_tensor(scale, dtype=torch.float32).clamp_min(1e-2).clone()
        if mean_t.shape != (2289,) or scale_t.shape != (2289,):
            raise ValueError('Require (2289,) physical mean and scale buffers')
        self.register_buffer('mean', mean_t)
        self.register_buffer('scale', scale_t)

        pools = dac_cfg['pools']
        s_nodes = np.asarray(pools['S']['indices'], dtype=np.int64)
        u_nodes = np.asarray(pools['U']['indices'], dtype=np.int64)
        h_nodes = np.asarray(pools['H']['indices'], dtype=np.int64)
        p_nodes = np.asarray(pools['P']['indices'], dtype=np.int64)
        m_nodes = np.asarray(pools['M']['indices'], dtype=np.int64)

        self.register_buffer('s_nodes', torch.from_numpy(s_nodes.copy()))
        self.register_buffer('u_nodes', torch.from_numpy(u_nodes.copy()))
        self.register_buffer('h_nodes', torch.from_numpy(h_nodes.copy()))
        self.register_buffer('p_nodes', torch.from_numpy(p_nodes.copy()))
        self.register_buffer('m_nodes', torch.from_numpy(m_nodes.copy()))

        # Exact unmodified U -> H biological synapse submatrix (4 x 24) + calibrated hub gains
        w_uh_np = matrix[h_nodes][:, u_nodes].toarray().astype(np.float32)
        hub_gains_np = np.asarray([float(dac_cfg['axes'][ax]['hub_gain']) for ax in self.axis_names], dtype=np.float32)
        self.register_buffer('W_uh', torch.from_numpy(w_uh_np))
        self.register_buffer('hub_gains', torch.from_numpy(hub_gains_np))

        # Branch 1: Upstream sensory/vision S -> L_pre -> U
        lpre_nodes, su_op0, su_op1 = compile_two_hop_submatrix(matrix, s_nodes, u_nodes)
        # Branch 2: Downstream axis hubs H -> L_post -> M
        lpost_nodes, hm_op0, hm_op1 = compile_two_hop_submatrix(matrix, h_nodes, m_nodes)
        # Branch 3: Fast proprioception P -> L_prop -> M
        lprop_nodes, pm_op0, pm_op1 = compile_two_hop_submatrix(matrix, p_nodes, m_nodes)

        self.register_buffer('lpre_nodes', torch.from_numpy(lpre_nodes.copy()))
        self.register_buffer('lpost_nodes', torch.from_numpy(lpost_nodes.copy()))
        self.register_buffer('lprop_nodes', torch.from_numpy(lprop_nodes.copy()))

        for prefix, (op0, op1) in (('su', (su_op0, su_op1)), ('hm', (hm_op0, hm_op1)), ('pm', (pm_op0, pm_op1))):
            self.register_buffer(f'{prefix}_op0', csr_tensor(op0), persistent=False)
            self.register_buffer(f'{prefix}_op0_t', csr_tensor(op0.T), persistent=False)
            self.register_buffer(f'{prefix}_op1', csr_tensor(op1), persistent=False)
            self.register_buffer(f'{prefix}_op1_t', csr_tensor(op1.T), persistent=False)
            if arithmetic == 'dense':
                self.register_buffer(f'{prefix}_d0', torch.from_numpy(op0.toarray().astype(np.float32)), persistent=False)
                self.register_buffer(f'{prefix}_d1', torch.from_numpy(op1.toarray().astype(np.float32)), persistent=False)
            else:
                self.register_buffer(f'{prefix}_d0', None, persistent=False)
                self.register_buffer(f'{prefix}_d1', None, persistent=False)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            # Sensory / visual interface (for Phase 2 visual control through S -> L_pre -> U)
            if self.vision_hidden > 0:
                self.vision_encoder = nn.Sequential(
                    nn.Linear(self.vision_dim, self.vision_hidden),
                    nn.LayerNorm(self.vision_hidden),
                    nn.SiLU(),
                    nn.Linear(self.vision_hidden, len(s_nodes)),
                )
                nn.init.orthogonal_(self.vision_encoder[0].weight, gain=1.0)
                nn.init.zeros_(self.vision_encoder[0].bias)
                nn.init.orthogonal_(self.vision_encoder[3].weight, gain=0.5)
                nn.init.zeros_(self.vision_encoder[3].bias)
            else:
                self.vision_encoder = nn.Linear(self.vision_dim, len(s_nodes))
                nn.init.orthogonal_(self.vision_encoder.weight, gain=0.5)
                nn.init.zeros_(self.vision_encoder.bias)

            # Fast proprioceptive reflex encoder (`0` command inputs ever enter P)
            if self.prop_hidden > 0:
                self.prop_encoder = nn.Linear(2304, self.prop_hidden)
                self.temporal_encoder = nn.Linear(TEMPORAL_DIM, self.prop_hidden, bias=False)
                self.prop_head = nn.Sequential(
                    nn.LayerNorm(self.prop_hidden),
                    nn.SiLU(),
                    nn.Linear(self.prop_hidden, len(p_nodes)),
                    nn.LayerNorm(len(p_nodes)),
                )
                nn.init.orthogonal_(self.prop_encoder.weight, gain=1.0)
                nn.init.zeros_(self.prop_encoder.bias)
                nn.init.orthogonal_(self.temporal_encoder.weight, gain=0.25)
                nn.init.orthogonal_(self.prop_head[2].weight, gain=0.7)
                nn.init.zeros_(self.prop_head[2].bias)
            else:
                self.prop_encoder = nn.Linear(2304, len(p_nodes))
                self.temporal_encoder = nn.Linear(TEMPORAL_DIM, len(p_nodes), bias=False)
                self.prop_head = None
                nn.init.orthogonal_(self.prop_encoder.weight, gain=0.5)
                nn.init.zeros_(self.prop_encoder.bias)
                nn.init.zeros_(self.temporal_encoder.weight)

            # Optional Stage 11 egocentric look-down terrain heightmap + gaze cue encoder (routes through unmodified P->L_prop->M)
            if self.terrain_dim > 0:
                t_out = self.prop_hidden if self.prop_hidden > 0 else len(p_nodes)
                self.terrain_encoder = nn.Linear(self.terrain_dim, t_out, bias=False)
                nn.init.orthogonal_(self.terrain_encoder.weight, gain=0.25)
            else:
                self.terrain_encoder = None

            # Learned node gains and biases (anatomical synapses stay strictly frozen)
            g0 = math.log(math.expm1(0.9))
            self.raw_gain_lpre = nn.Parameter(torch.full((len(lpre_nodes), 1), g0))
            self.bias_lpre = nn.Parameter(torch.zeros(len(lpre_nodes), 1))
            self.raw_gain_u = nn.Parameter(torch.full((len(u_nodes), 1), g0))
            self.bias_u = nn.Parameter(torch.zeros(len(u_nodes), 1))

            self.raw_gain_lpost = nn.Parameter(torch.full((len(lpost_nodes), 1), math.log(math.expm1(2.5))))
            self.bias_lpost = nn.Parameter(torch.zeros(len(lpost_nodes), 1))

            self.raw_gain_lprop = nn.Parameter(torch.full((len(lprop_nodes), 1), g0))
            self.bias_lprop = nn.Parameter(torch.zeros(len(lprop_nodes), 1))

            self.hub_m_scale = nn.Parameter(torch.full((len(m_nodes), 1), math.log(math.expm1(20.0))))
            self.hub_m_mod = nn.Parameter(torch.full((len(m_nodes), 1), 0.25))
            self.raw_gain_m = nn.Parameter(torch.full((len(m_nodes), 1), g0))
            self.bias_m = nn.Parameter(torch.zeros(len(m_nodes), 1))
            if self.postural_shunt:
                # Zero-drift ascending postural dominance shunt P -| H at M (initialized g_shunt ≈ 0.971)
                self.shunt_proj = nn.Linear(len(p_nodes), len(m_nodes))
                nn.init.zeros_(self.shunt_proj.weight)
                nn.init.constant_(self.shunt_proj.bias, 3.5)
            else:
                self.shunt_proj = None

            if self.decoder_layers >= 2:
                self.motor_decoder_700 = nn.Sequential(
                    nn.Linear(len(m_nodes), decoder_hidden),
                    nn.LayerNorm(decoder_hidden),
                    nn.SiLU(),
                    nn.Linear(decoder_hidden, decoder_hidden),
                    nn.LayerNorm(decoder_hidden),
                    nn.SiLU(),
                    nn.Linear(decoder_hidden, 700),
                )
                nn.init.orthogonal_(self.motor_decoder_700[0].weight, gain=1.0)
                nn.init.zeros_(self.motor_decoder_700[0].bias)
                nn.init.orthogonal_(self.motor_decoder_700[3].weight, gain=1.0)
                nn.init.zeros_(self.motor_decoder_700[3].bias)
                nn.init.orthogonal_(self.motor_decoder_700[-1].weight, gain=0.05)
                nn.init.zeros_(self.motor_decoder_700[-1].bias)
            else:
                self.motor_decoder_700 = nn.Sequential(
                    nn.Linear(len(m_nodes), decoder_hidden),
                    nn.SiLU(),
                    nn.Linear(decoder_hidden, 700),
                )
                nn.init.orthogonal_(self.motor_decoder_700[0].weight, gain=1.0)
                nn.init.zeros_(self.motor_decoder_700[0].bias)
                nn.init.orthogonal_(self.motor_decoder_700[-1].weight, gain=0.05)
                nn.init.zeros_(self.motor_decoder_700[-1].bias)

        self._last_h_act = None
        self._last_u_act = None
        self._last_u_prob = None
        self.codec = BinaryDACCodec(dac_cfg)
        self.config = dict(
            version='flywire-dac-v1',
            arithmetic=arithmetic,
            norm_mode=self.norm_mode,
            yaw_invariant_prop=self.yaw_invariant_prop,
            zero_oracle_linvel=self.zero_oracle_linvel,
            postural_shunt=self.postural_shunt,
            vision_dim=self.vision_dim,
            vision_hidden=self.vision_hidden,
            decoder_hidden=self.decoder_hidden,
            decoder_layers=self.decoder_layers,
            prop_hidden=self.prop_hidden,
            terrain_dim=self.terrain_dim,
            seed=self.seed,
            axis_names=self.axis_names,
            shapes=dict(
                S=len(s_nodes), L_pre=len(lpre_nodes), U=len(u_nodes), H=len(h_nodes),
                L_post=len(lpost_nodes), P=len(p_nodes), L_prop=len(lprop_nodes), M=len(m_nodes),
            ),
        )

    def normalize(self, raw_2304: torch.Tensor) -> torch.Tensor:
        if self.yaw_invariant_prop:
            raw_2304 = to_yaw_invariant_raw(raw_2304, zero_oracle_linvel=self.zero_oracle_linvel)
        elif self.zero_oracle_linvel:
            raw_2304 = raw_2304.clone()
            raw_2304[..., 86:89] = 0.0
        z = (raw_2304[..., :2289] - self.mean) / self.scale
        if self.norm_mode == 'soft_tail':
            az = z.abs()
            z = torch.where(az <= 4.0, z, torch.sign(z) * (4.0 + 2.0 * torch.log1p((az - 4.0).clamp_min(0.0))))
            z = z.clamp(-16.0, 16.0)
        else:
            z = z.clamp(-self.obs_clamp, self.obs_clamp)
        return torch.cat((z, raw_2304[..., 2289:]), dim=-1)

    def forward_pre_tanh(
        self,
        raw_2304: torch.Tensor,
        *,
        u_binary: torch.Tensor | None = None,
        vision_obs: torch.Tensor | None = None,
        terrain_obs: torch.Tensor | None = None,
        optogenetic_clamp: bool = True,
        binary_ste: bool = False,
        mem_state: torch.Tensor | None = None,
        d_feat: torch.Tensor | None = None,
        x_norm: torch.Tensor | None = None,
        silence_hubs: bool = False,
        reset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Run exact 2-branch real FlyWire propagation and return `(pre_700, next_mem, h_act)`."""
        if x_norm is None:
            x_norm = self.normalize(raw_2304)
        bsz = x_norm.shape[0]
        if d_feat is None:
            d_feat, next_mem = causal_delta_step(x_norm, mem_state, reset=reset)
        else:
            next_mem = mem_state

        # 1. Trigger activation U (optogenetically clamped binary in Phase 1, or S -> L_pre -> U in Phase 2)
        if optogenetic_clamp:
            if u_binary is None:
                u_act = x_norm.new_zeros((bsz, len(self.u_nodes)))
            else:
                u_act = u_binary.to(device=x_norm.device, dtype=x_norm.dtype)
            u_prob = u_act
        else:
            if vision_obs is None:
                vision_obs = x_norm.new_zeros((bsz, self.vision_dim))
            s_act = torch.tanh(self.vision_encoder(vision_obs)).T
            pre_msg = _mm_op(self.su_op0, self.su_op0_t, self.su_d0, s_act)
            lpre_act = torch.tanh((F.softplus(self.raw_gain_lpre) + 0.1) * pre_msg + self.bias_lpre)
            u_msg = _mm_op(self.su_op1, self.su_op1_t, self.su_d1, lpre_act)
            u_prob = torch.sigmoid((F.softplus(self.raw_gain_u) + 0.1) * u_msg + self.bias_u).T
            if binary_ste:
                u_hard = (u_prob >= 0.5).to(u_prob.dtype)
                u_act = u_hard - u_prob.detach() + u_prob
            else:
                u_act = u_prob
            if u_binary is not None:
                u_act = (u_act + u_binary.to(device=x_norm.device, dtype=x_norm.dtype)).clamp(0.0, 1.0)
        self._last_u_prob = u_prob
        self._last_u_act = u_act

        # 2. Exact unmodified FlyWire U -> H Binary-DAC hub layer (zero learned weights)
        h_drive = u_act @ self.W_uh.T  # (B, 4)
        h_act = torch.tanh(self.hub_gains.unsqueeze(0) * h_drive)
        if silence_hubs:
            h_act = torch.zeros_like(h_act)
        self._last_h_act = h_act

        # 3. Downstream Axis Hubs -> Motor Readout (H -> L_post -> M)
        post_msg0 = _mm_op(self.hm_op0, self.hm_op0_t, self.hm_d0, h_act.T)
        lpost_act = torch.tanh((F.softplus(self.raw_gain_lpost) + 0.1) * post_msg0 + self.bias_lpost)
        post_msg1 = _mm_op(self.hm_op1, self.hm_op1_t, self.hm_d1, lpost_act)

        # 4. Fast Proprioceptive Reflexes -> Motor Readout (P -> L_prop -> M)
        p_sig = self.prop_encoder(x_norm) + self.temporal_encoder(d_feat)
        if self.terrain_encoder is not None:
            if terrain_obs is None:
                t_in = x_norm.new_zeros((bsz, self.terrain_dim))
            else:
                t_in = terrain_obs.to(device=x_norm.device, dtype=x_norm.dtype).clamp(-2.0, 2.0)
            p_sig = p_sig + self.terrain_encoder(t_in)
        if self.prop_head is not None:
            p_sig = self.prop_head(p_sig)
        p_act = torch.tanh(p_sig).T
        prop_msg0 = _mm_op(self.pm_op0, self.pm_op0_t, self.pm_d0, p_act)
        lprop_act = torch.tanh((F.softplus(self.raw_gain_lprop) + 0.1) * prop_msg0 + self.bias_lprop)
        prop_msg1 = _mm_op(self.pm_op1, self.pm_op1_t, self.pm_d1, lprop_act)

        # 5. Convergent Motor Readout M (dendritic gain modulation + additive bias + optional P -| H shunt) -> 700-muscle logits
        hub_branch = (F.softplus(self.hub_m_scale) + 0.05) * post_msg1
        if silence_hubs:
            hub_branch = torch.zeros_like(hub_branch)
            m_msg = prop_msg1
        else:
            if self.shunt_proj is not None:
                g_shunt = torch.sigmoid(self.shunt_proj(p_act.T)).T  # (|M|, B)
                self._last_shunt_gate = g_shunt.T  # (B, |M|) for explicit fallen-posture supervision
                hub_branch = g_shunt * hub_branch
            else:
                self._last_shunt_gate = None
            m_msg = prop_msg1 * (1.0 + self.hub_m_mod * torch.tanh(hub_branch)) + hub_branch
        m_act = torch.tanh((F.softplus(self.raw_gain_m) + 0.1) * m_msg + self.bias_m)
        readout = F.layer_norm(m_act.T, (len(self.m_nodes),))
        pre_700 = 3.5 * torch.tanh(self.motor_decoder_700(readout) / 3.5)
        return pre_700, next_mem, h_act

    def step(
        self,
        raw_2304: torch.Tensor,
        mem_state: torch.Tensor | None = None,
        *,
        u_binary: torch.Tensor | None = None,
        vision_obs: torch.Tensor | None = None,
        terrain_obs: torch.Tensor | None = None,
        optogenetic_clamp: bool = True,
        binary_ste: bool = False,
        silence_hubs: bool = False,
        reset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pre_700, next_mem, _ = self.forward_pre_tanh(
            raw_2304,
            u_binary=u_binary,
            vision_obs=vision_obs,
            terrain_obs=terrain_obs,
            optogenetic_clamp=optogenetic_clamp,
            binary_ste=binary_ste,
            mem_state=mem_state,
            silence_hubs=silence_hubs,
            reset=reset,
        )
        return torch.tanh(pre_700), next_mem


def build_flywire_dac_policy(
    *,
    mean: np.ndarray | torch.Tensor | None = None,
    scale: np.ndarray | torch.Tensor | None = None,
    ref_ckpt: Path | None = None,
    dac_config_path: Path = DEFAULT_DAC_CONFIG,
    connectome_path: Path | None = None,
    arithmetic: str = 'dense',
    vision_dim: int = 128,
    vision_hidden: int = 0,
    decoder_hidden: int = 384,
    decoder_layers: int = 1,
    prop_hidden: int = 0,
    terrain_dim: int = 0,
    seed: int = 20261217,
    norm_mode: str = 'clamp',
    yaw_invariant_prop: bool = False,
    zero_oracle_linvel: bool = False,
    postural_shunt: bool = False,
) -> FlyWireDACPolicy:
    """Construct a fresh `FlyWireDACPolicy` reusing physical obs normalization from `ref_ckpt` or args."""
    if mean is None or scale is None:
        if ref_ckpt is None:
            raise ValueError('Provide either (mean, scale) or ref_ckpt')
        sv = torch.load(ref_ckpt, map_location='cpu', weights_only=False)
        sd = sv.get('learner', sv)['state_dict']
        mean = sd['mean'].cpu().numpy()
        scale = sd['scale'].cpu().numpy()
    dac_cfg = json.loads(Path(dac_config_path).read_text())
    op_path = Path(connectome_path) if connectome_path is not None else (PROCESSED / 'incoming_l2.npz')
    matrix = sparse.load_npz(op_path)
    return FlyWireDACPolicy(
        matrix, dac_cfg, mean, scale,
        arithmetic=arithmetic, vision_dim=vision_dim, vision_hidden=vision_hidden,
        decoder_hidden=decoder_hidden, decoder_layers=decoder_layers,
        prop_hidden=prop_hidden, terrain_dim=terrain_dim, seed=seed,
        norm_mode=norm_mode, yaw_invariant_prop=yaw_invariant_prop,
        zero_oracle_linvel=zero_oracle_linvel, postural_shunt=postural_shunt,
    )


def save_flywire_dac_checkpoint(
    policy: FlyWireDACPolicy,
    path: Path,
    *,
    phase: str,
    iteration: int,
    steps: int,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        algo='flywire_dac_v1',
        phase=phase,
        iteration=int(iteration),
        steps=int(steps),
        dac_cfg=policy.dac_cfg,
        policy_config=dict(policy.config),
        state_dict={k: v.detach().cpu() for k, v in policy.state_dict().items()},
    )
    if extra:
        payload.update(extra)
    torch.save(payload, path, _use_new_zipfile_serialization=False)


def load_flywire_dac_policy(
    path: Path | str,
    *,
    arithmetic: str = 'dense',
    connectome_path: Path | None = None,
) -> FlyWireDACPolicy:
    ck = torch.load(path, map_location='cpu', weights_only=False)
    dac_cfg = ck['dac_cfg']
    pc = ck['policy_config']
    sd = ck['state_dict']
    op_path = Path(connectome_path) if connectome_path is not None else (PROCESSED / 'incoming_l2.npz')
    matrix = sparse.load_npz(op_path)
    pol = FlyWireDACPolicy(
        matrix, dac_cfg, sd['mean'].numpy(), sd['scale'].numpy(),
        arithmetic=arithmetic,
        vision_dim=int(pc.get('vision_dim', 128)),
        vision_hidden=int(pc.get('vision_hidden', 0)),
        decoder_hidden=int(pc.get('decoder_hidden', 384)),
        decoder_layers=int(pc.get('decoder_layers', 1)),
        prop_hidden=int(pc.get('prop_hidden', 0)),
        terrain_dim=int(pc.get('terrain_dim', 0)),
        seed=int(pc.get('seed', 20261217)),
        norm_mode=str(pc.get('norm_mode', 'clamp')),
        yaw_invariant_prop=bool(pc.get('yaw_invariant_prop', False)),
        zero_oracle_linvel=bool(pc.get('zero_oracle_linvel', False)),
        postural_shunt=bool(pc.get('postural_shunt', False)),
    )
    if 'hub_m_mod' not in sd:
        sd = dict(sd)
        sd['hub_m_mod'] = torch.zeros((len(pol.m_nodes), 1), dtype=torch.float32)
    pol.load_state_dict(sd, strict=True)
    pol.eval()
    return pol
