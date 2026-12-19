"""Fresh matched physical-state students; non-graph models are diagnostic controls."""
import hashlib
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from human_fly.graph_policy import ConnectomePolicy
from human_fly.sequence_bank import group_mapping

VERSION = 'common-physical-student-v1'
TEMPORAL_KIN_DIM = 189
TEMPORAL_DIM = 378
TEMPORAL_MEM_DIM = 379
GATE_STATE_DIM = 3
GATE_STATE_3MODE_DIM = 8


def compute_proprio_gate_signals(
    raw_2304: torch.Tensor,
    x_norm: torch.Tensor,
    d_feat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure proprioceptive recovery trigger/clean detector (ZERO external force inputs)."""
    hn = torch.hypot(raw_2304[:, 1], raw_2304[:, 3]).clamp_min(1e-6)
    c_h = raw_2304[:, 1] / hn
    s_h = raw_2304[:, 3] / hn
    vx, vy = raw_2304[:, 86], raw_2304[:, 87]
    v_fwd = c_h * vx + s_h * vy
    v_lat = -s_h * vx + c_h * vy
    w_yaw = raw_2304[:, 91]
    pz = raw_2304[:, 0]
    up_r = raw_2304[:, 6]
    ub_vel = torch.linalg.vector_norm(x_norm[:, 122:171], dim=-1)
    dv_xy_100 = torch.hypot(d_feat[:, 189 + 86], d_feat[:, 189 + 87])

    # Key-body sternum [2271:2274] & head_neck [2274:2277] offsets in pelvis heading frame
    st_x, st_y = raw_2304[:, 2271], raw_2304[:, 2272]
    hd_x, hd_y, hd_z = raw_2304[:, 2274], raw_2304[:, 2275], raw_2304[:, 2276]
    st_l = -s_h * st_x + c_h * st_y
    hd_f = c_h * hd_x + s_h * hd_y
    hd_l = -s_h * hd_x + c_h * hd_y

    trigger_now = (
        (v_fwd < 0.45)
        | (v_lat.abs() > 0.95)
        | (up_r < 0.950)
        | (c_h < 0.91)
        | (s_h.abs() > 0.38)
        | (w_yaw.abs() > 3.0)
        | (pz < 0.81)
        | (ub_vel > 14.0)
        | (dv_xy_100 > 8.2)
        | (hd_l.abs() > 0.062)
        | (st_l.abs() > 0.064)
        | (hd_f > 0.055)
        | (hd_f < -0.155)
        | (hd_z < 0.475)
    )
    clean_now = (
        (v_fwd > 0.55)
        & (v_lat.abs() < 0.80)
        & (up_r > 0.965)
        & (c_h > 0.94)
        & (s_h.abs() < 0.32)
        & (w_yaw.abs() < 2.5)
        & (pz > 0.835)
        & (ub_vel < 13.0)
        & (hd_l.abs() < 0.052)
        & (st_l.abs() < 0.052)
        & (hd_f < 0.035)
        & (hd_f > -0.135)
        & (hd_z > 0.492)
    )
    return trigger_now, clean_now


def step_proprio_hysteresis(
    g_state: torch.Tensor | None,
    trigger_now: torch.Tensor,
    clean_now: torch.Tensor,
    *,
    entry_ticks: int = 2,
    clean_exit_ticks: int = 12,
    ramp_ticks: int = 12,
    reset: torch.Tensor | None = None,
    latch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stateful smooth-entry & cosine-exit hysteresis gate `(rec_gate_col [B,1], next_g_state [B,3])`."""
    bsz = len(trigger_now)
    dev = trigger_now.device
    if g_state is None:
        g_state = torch.zeros((bsz, GATE_STATE_DIM), device=dev, dtype=torch.float32)
    elif reset is not None:
        g_state = g_state * (~reset.to(device=dev, dtype=torch.bool))[:, None].float()

    prev_es = g_state[:, 0].round().long()
    prev_cs = g_state[:, 1].round().long()
    prev_rs = g_state[:, 2].round().long()
    zeros = torch.zeros_like(prev_es)

    prev_active = prev_es > 0
    active = prev_active | trigger_now
    es_next = torch.where(active, (prev_es + 1).clamp_max(int(entry_ticks)), zeros)
    if latch:
        cs_next = zeros
        rs_next = zeros
        just_handed_back = torch.zeros_like(active)
        next_active = active
    else:
        entered = es_next >= int(entry_ticks)

        cs_next = torch.where(
            active & (~trigger_now) & entered,
            torch.where(clean_now, prev_cs + 1, zeros),
            zeros,
        )
        start_ramp = active & (~trigger_now) & entered & (cs_next >= int(clean_exit_ticks))
        rs_next = torch.where(
            (~active) | trigger_now,
            zeros,
            torch.where(start_ramp | (prev_rs > 0), prev_rs + 1, zeros),
        )
        just_handed_back = prev_active & (~trigger_now) & (rs_next > int(ramp_ticks))
        next_active = active & (~just_handed_back)
        es_next = torch.where(next_active, es_next, zeros)
        cs_next = torch.where(next_active, cs_next, zeros)
        rs_next = torch.where(next_active, rs_next, zeros)

    entry_frac = (es_next.float() / float(max(1, entry_ticks))).clamp(0.0, 1.0)
    entry_scale = torch.sin(0.5 * math.pi * entry_frac)
    exit_frac = (rs_next.float() / float(max(1, ramp_ticks))).clamp(0.0, 1.0)
    exit_scale = 0.5 * (1.0 + torch.cos(math.pi * exit_frac))
    rec_gate = torch.where(
        next_active,
        entry_scale * exit_scale,
        torch.zeros((bsz,), device=dev, dtype=torch.float32),
    ).unsqueeze(-1)
    next_g_state = torch.stack((es_next.float(), cs_next.float(), rs_next.float()), dim=-1)
    return rec_gate, next_g_state


def step_proprio_3mode_gate(
    g_state: torch.Tensor | None,
    raw_2304: torch.Tensor,
    x_norm: torch.Tensor,
    d_feat: torch.Tensor,
    *,
    entry_ticks: int = 2,
    min_crisis_ticks: int = 25,
    bridge_entry_ticks: int = 10,
    bridge_blend_ticks: int = 10,
    allow_handback: bool = False,
    handback_clean_ticks: int = 10,
    handback_ramp_ticks: int = 15,
    adiff_thresh: float = 0.30,
    reset: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure proprioceptive 3-mode state machine: 0=calm, 1=crisis (`s4c`), 2=bridge walk."""
    trigger_now, clean_now = compute_proprio_gate_signals(raw_2304, x_norm, d_feat)
    bsz = len(trigger_now)
    dev = trigger_now.device
    if g_state is None:
        g_state = torch.zeros((bsz, GATE_STATE_3MODE_DIM), device=dev, dtype=torch.float32)
        g_state[:, 7] = 1.0
    elif reset is not None:
        keep_mask = (~reset.to(device=dev, dtype=torch.bool))[:, None].float()
        g_state = g_state * keep_mask
        g_state[:, 7] = torch.where(keep_mask[:, 0] > 0.5, g_state[:, 7], torch.ones((bsz,), device=dev))

    hn = torch.hypot(raw_2304[:, 1], raw_2304[:, 3]).clamp_min(1e-6)
    c_h = raw_2304[:, 1] / hn
    s_h = raw_2304[:, 3] / hn
    vx, vy = raw_2304[:, 86], raw_2304[:, 87]
    v_fwd = c_h * vx + s_h * vy
    v_lat = -s_h * vx + c_h * vy
    w_yaw = raw_2304[:, 91]
    pz = raw_2304[:, 0]
    up_r = raw_2304[:, 6]
    dv_xy_100 = torch.hypot(d_feat[:, 189 + 86], d_feat[:, 189 + 87])

    crisis_hold = (
        (up_r < 0.87)
        | (pz < 0.79)
        | (v_fwd < 0.25)
        | (v_lat.abs() > 0.95)
        | (c_h < 0.30)
        | (w_yaw.abs() > 4.5)
    )
    hard_crisis = (
        (up_r < 0.82)
        | (pz < 0.75)
        | (v_fwd < 0.05)
        | (c_h < 0.15)
    )

    prev_mode = g_state[:, 0].round().long()
    prev_tr = g_state[:, 1].round().long()
    prev_bs = g_state[:, 2].round().long()
    prev_bb = g_state[:, 3].round().long()
    prev_es = g_state[:, 4].round().long()
    prev_cs = g_state[:, 5].round().long()
    prev_rs = g_state[:, 6].round().long()
    prev_adiff = g_state[:, 7]
    zeros = torch.zeros_like(prev_mode)

    re_crisis = (
        (up_r < 0.84)
        | (pz < 0.76)
        | (v_fwd < 0.10)
        | (v_lat.abs() > 1.25)
        | (c_h < 0.15)
        | (w_yaw.abs() > 5.0)
        | ((prev_bb >= int(bridge_blend_ticks)) & (dv_xy_100 > 12.0))
    )

    enter_1 = ((prev_mode == 0) & trigger_now) | ((prev_mode == 2) & re_crisis)
    in_1_cur = prev_mode == 1
    tr_next = torch.where(in_1_cur, prev_tr + 1, zeros)
    bs_step = torch.where(
        ~crisis_hold,
        prev_bs + 1,
        torch.where(hard_crisis, zeros, (prev_bs - 1).clamp_min(0)),
    )
    bs_next = torch.where(
        in_1_cur & (tr_next >= int(min_crisis_ticks)),
        bs_step,
        zeros,
    )
    enter_2 = in_1_cur & (bs_next >= int(bridge_entry_ticks))
    stay_2 = (prev_mode == 2) & (~re_crisis)

    next_mode = torch.where(
        enter_1,
        torch.ones_like(prev_mode),
        torch.where(
            enter_2 | stay_2,
            torch.full_like(prev_mode, 2),
            torch.where(in_1_cur, torch.ones_like(prev_mode), zeros),
        ),
    )
    tr_next = torch.where(next_mode == 1, tr_next, zeros)
    bs_next = torch.where(next_mode == 1, bs_next, zeros)
    bb_next = torch.where(
        enter_2,
        torch.ones_like(prev_bb),
        torch.where(stay_2, (prev_bb + 1).clamp_max(int(bridge_blend_ticks) + 1), zeros),
    )

    if allow_handback:
        can_hb = stay_2 & (bb_next > int(bridge_blend_ticks)) & (~trigger_now)
        align_ok = (prev_adiff >= 0.0) & (prev_adiff < float(adiff_thresh))
        cs_next = torch.where(
            can_hb & clean_now & align_ok,
            prev_cs + 1,
            torch.where(can_hb & (prev_rs > 0), prev_cs, zeros),
        )
        start_ramp = can_hb & (cs_next >= int(handback_clean_ticks))
        rs_next = torch.where(can_hb & (start_ramp | (prev_rs > 0)), prev_rs + 1, zeros)
        just_hb = can_hb & (rs_next > int(handback_ramp_ticks))
        next_mode = torch.where(just_hb, zeros, next_mode)
        bb_next = torch.where(next_mode == 2, bb_next, zeros)
        cs_next = torch.where(next_mode == 2, cs_next, zeros)
        rs_next = torch.where(next_mode == 2, rs_next, zeros)
    else:
        cs_next = zeros
        rs_next = zeros

    es_next = torch.where(next_mode > 0, (prev_es + 1).clamp_max(int(entry_ticks)), zeros)

    entry_scale = torch.sin(0.5 * math.pi * (es_next.float() / float(max(1, entry_ticks))).clamp(0.0, 1.0))
    u_hb = (rs_next.float() / float(max(1, handback_ramp_ticks))).clamp(0.0, 1.0)
    w_hb_col = torch.where(
        (next_mode == 2) & (rs_next > 0),
        0.5 * (1.0 - torch.cos(math.pi * u_hb)),
        torch.zeros((bsz,), device=dev, dtype=torch.float32),
    ).unsqueeze(-1)
    rec_gate = torch.where(
        next_mode > 0,
        entry_scale * (1.0 - w_hb_col[:, 0]),
        torch.zeros((bsz,), device=dev, dtype=torch.float32),
    ).unsqueeze(-1)
    u_bb = (bb_next.float() / float(max(1, bridge_blend_ticks))).clamp(0.0, 1.0)
    w_br = torch.where(
        next_mode == 2,
        0.5 * (1.0 - torch.cos(math.pi * u_bb)),
        torch.zeros((bsz,), device=dev, dtype=torch.float32),
    ).unsqueeze(-1)
    adiff_next = torch.where(
        next_mode == 2,
        torch.where(enter_2, torch.ones_like(prev_adiff), prev_adiff),
        torch.ones_like(prev_adiff),
    )
    next_g = torch.stack((
        next_mode.float(), tr_next.float(), bs_next.float(), bb_next.float(),
        es_next.float(), cs_next.float(), rs_next.float(), adiff_next,
    ), dim=-1)
    return next_mode, rec_gate, w_br, w_hb_col, next_g


def extract_kin(norm_x: torch.Tensor) -> torch.Tensor:
    """189 core kinematic/velocity proprioceptive channels: [0:171] + [2271:2289]."""
    return torch.cat((norm_x[..., :171], norm_x[..., 2271:2289]), dim=-1)


def causal_delta_step(norm_x: torch.Tensor, memory: torch.Tensor | None = None, reset: torch.Tensor | None = None):
    """Exact 1-tick (20 ms) + 100 ms EMA causal proprioceptive deltas.

    Memory layout: (B, 379) = [valid_flag (1), prev_k (189), ema_k (189)].
    Compatible with batched_transition.finish_step which zeroes memory on reset worlds.
    """
    k = extract_kin(norm_x)
    if memory is None:
        memory = k.new_zeros((len(k), TEMPORAL_MEM_DIM))
    if reset is not None:
        mask = (~reset.to(device=memory.device, dtype=torch.bool))[:, None]
        memory = memory * mask
    valid = memory[:, :1] > 0.5
    prev_k = torch.where(valid, memory[:, 1:190], k)
    ema_k = torch.where(valid, memory[:, 190:379], k)
    d1 = ((k - prev_k) * 5.0).clamp(-10.0, 10.0)
    d_ema = ((k - ema_k) * 2.5).clamp(-10.0, 10.0)
    d_feat = torch.cat((d1, d_ema), dim=-1)
    next_ema = 0.80 * ema_k + 0.20 * k
    next_mem = torch.cat((k.new_ones((len(k), 1)), k, next_ema), dim=-1)
    return d_feat, next_mem


def causal_delta_from_memory(norm_x: torch.Tensor, memory: torch.Tensor | None) -> torch.Tensor:
    return causal_delta_step(norm_x, memory)[0]


def causal_delta_episode_np(norm_x_ep: np.ndarray, reset_every: int = 0) -> np.ndarray:
    """Compute exact (T, 378) float16 causal_delta_v1 features for sequential normalized rows."""
    t_len = len(norm_x_ep)
    out = np.zeros((t_len, TEMPORAL_DIM), dtype=np.float16)
    if t_len <= 1:
        return out
    k = np.concatenate((norm_x_ep[:, :171], norm_x_ep[:, 2271:2289]), axis=1).astype(np.float32, copy=False)
    prev_k = k[0].copy()
    ema_k = k[0].copy()
    for t in range(1, t_len):
        kt = k[t]
        # Reset on explicit episode boundary or discontinuous jump between concatenated clips
        if (reset_every > 0 and t % reset_every == 0) or float(np.max(np.abs(kt[:86] - prev_k[:86]))) > 3.5:
            prev_k = kt.copy()
            ema_k = kt.copy()
            continue
        d1 = np.clip((kt - prev_k) * 5.0, -10.0, 10.0)
        de = np.clip((kt - ema_k) * 2.5, -10.0, 10.0)
        out[t, :189] = d1
        out[t, 189:] = de
        ema_k = 0.80 * ema_k + 0.20 * kt
        prev_k = kt
    return out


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

    def graph_features(self, observation, silence_readout=False, temporal=None, skill_override=None, force_open_gate=False, rec_gate=None):
        if observation.ndim!=2 or observation.shape[1]!=self.config['observation_dim']:
            raise ValueError('Wrong physical observation shape')
        if self.balance_feature_version is not None:
            raise ValueError('Common campaign has no privileged balance/load adapter')
        signal=self.encoder(observation)
        if self.temporal_encoder is not None:
            if temporal is None:
                temporal=observation.new_zeros((len(observation),self.temporal_encoder.in_features))
            signal=signal+self.temporal_encoder(temporal)
        self._last_sk_gate = None
        self._last_rec_gate = None
        if self.skill_basis is not None and self.skill_proposer is not None:
            sver_gf = getattr(self, 'skill_version', 1)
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
                sk_sig, sk_gate = self.skill_signal_and_gate(observation,temporal,skill_override=skill_override,force_open_gate=force_open_gate)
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
        return self._propagate_signal(signal, silence_readout=silence_readout)

    def _propagate_signal(self, signal, silence_readout=False):
        state = torch.tanh(signal).T
        for level in range(self.rounds):
            nodes = getattr(self, f'nodes_{level}')
            message = getattr(self, f'dense_{level}') @ state
            state = torch.tanh((F.softplus(self.raw_gain[nodes]) + .1) * message + self.bias[nodes])
        readout = state.T
        if silence_readout:
            readout = torch.zeros_like(readout)
        return F.layer_norm(readout, (len(self.output_nodes),))

    def graph_features_bridge(self, observation, silence_readout=False, temporal=None, skill_override=None):
        """Post-recovery stand-up-and-walk dense FlyWire connectome readout (`skill_version == 13`, mode 2)."""
        if observation.ndim != 2 or observation.shape[1] != self.config['observation_dim']:
            raise ValueError('Wrong physical observation shape')
        if self.balance_feature_version is not None:
            raise ValueError('Common campaign has no privileged balance/load adapter')
        signal = self.encoder(observation)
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


class CommonStudent(nn.Module):
    """2304 raw fields to 700 muscle commands, with a shared exact group mapping.

    The GRU (and optional causal_delta_v1 temporal_mode on graph) carries state
    only within an episode. Sequence training may use right-padded contiguous
    windows; losses must mask padding/context frames.
    No timestep, teacher phase, reference target or external-force cue is input.
    """
    def __init__(self, kind, groups, mean, variance, *, seed, matrix=None,
                 graph_arithmetic='sparse', graph_inputs=1024, graph_outputs=512,
                 graph_interface_seed=20261029, mlp_widths=(1024,256), hidden=512,
                 temporal_mode=None, skill_dim=0, skill_hidden=128, skill_version=1,
                 s4_skill_dim=0, s4_skill_hidden=256, s4_decoder_hidden=384,
                 latch_recovery=False):
        super().__init__()
        if kind not in ('graph','mlp','gru'):
            raise ValueError('Unqualified comparison architecture')
        if graph_arithmetic not in ('sparse','dense'):
            raise ValueError('Unknown graph arithmetic')
        if temporal_mode not in (None, 'causal_delta_v1'):
            raise ValueError(f'Unknown temporal_mode: {temporal_mode}')
        if temporal_mode is not None and kind != 'graph':
            raise ValueError('temporal_mode is supported only for ConnectomePolicy graph students')
        if skill_dim and (kind != 'graph' or temporal_mode != 'causal_delta_v1'):
            raise ValueError('skill_dim requires ConnectomePolicy graph student with causal_delta_v1')
        _,mapping=group_mapping(groups)
        mean=torch.as_tensor(mean,dtype=torch.float32).clone()
        variance=torch.as_tensor(variance,dtype=torch.float32).clone()
        if mean.shape!=(2289,) or variance.shape!=(2289,) or not torch.isfinite(mean).all() or not torch.isfinite(variance).all() or (variance<0).any():
            raise ValueError('Expected finite training-only physical normalization')
        self.register_buffer('mean',mean)
        self.register_buffer('scale',torch.sqrt(variance.clamp_min(1e-4)))
        self.register_buffer('group_index',torch.from_numpy(mapping).long())
        self.kind=kind
        self.temporal_mode=temporal_mode
        self.skill_dim=int(skill_dim)
        self.latch_recovery=bool(latch_recovery)
        self.handback_adiff_thresh=None
        self.handback_clean_ticks=None
        self.handback_ramp_ticks=None
        self.obs_clamp=10.  # not saved: a loader may narrow it (scripts.eval_student.load_student); 10 is the trained value
        self.config=dict(version=VERSION,kind=kind,seed=seed,groups=groups,
            graph_arithmetic=graph_arithmetic,graph_inputs=graph_inputs,graph_outputs=graph_outputs,
            graph_interface_seed=graph_interface_seed,mlp_widths=list(mlp_widths),hidden=hidden,
            wiring_sha256=wiring_digest(matrix) if kind=='graph' and matrix is not None else None)
        if temporal_mode is not None:
            self.config['temporal_mode']=temporal_mode
        if skill_dim:
            self.config['skill_dim']=int(skill_dim)
            self.config['skill_hidden']=int(skill_hidden)
            if int(skill_version) != 1:
                self.config['skill_version']=int(skill_version)
        if int(s4_skill_dim) > 0:
            self.config['s4_skill_dim']=int(s4_skill_dim)
            self.config['s4_skill_hidden']=int(s4_skill_hidden)
            self.config['s4_decoder_hidden']=int(s4_decoder_hidden)
        if self.latch_recovery:
            self.config['latch_recovery']=True
        # Isolate initialization randomness from the caller's minibatch stream.
        with torch.random.fork_rng(devices=[]):
            # Parameters are created on CPU; do not reseed another CUDA stream.
            torch.random.default_generator.manual_seed(seed)
            if kind=='graph':
                if matrix is None:raise ValueError('Graph wiring must be supplied explicitly')
                cls=DenseCompiledGraph if graph_arithmetic=='dense' else ConnectomePolicy
                tdim=TEMPORAL_DIM if temporal_mode=='causal_delta_v1' else 0
                self.core=cls(matrix,observation_dim=2304,action_dim=700,
                    inputs=graph_inputs,outputs=graph_outputs,rounds=2,seed=graph_interface_seed,
                    backend='compiled',muscle_groups=groups,temporal_dim=tdim,
                    skill_dim=int(skill_dim),skill_hidden=int(skill_hidden),skill_version=int(skill_version),
                    s4_skill_dim=int(s4_skill_dim),s4_skill_hidden=int(s4_skill_hidden),s4_decoder_hidden=int(s4_decoder_hidden))
                if skill_dim:
                    self.core.skill_vel6_mean.copy_(self.mean[86:92])
                    self.core.skill_vel6_scale.copy_(self.scale[86:92])
                    if int(skill_version) >= 2:
                        self.core.skill_rot6_mean.copy_(self.mean[1:7])
                        self.core.skill_rot6_scale.copy_(self.scale[1:7])
                    if 4 <= int(skill_version) <= 7:
                        self.core.skill_feet6_mean.copy_(self.mean[2277:2283])
                        self.core.skill_feet6_scale.copy_(self.scale[2277:2283])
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

    def _step_v13_actions(
        self,
        xt: torch.Tensor,
        d_feat: torch.Tensor,
        mode: torch.Tensor,
        rec_gate: torch.Tensor,
        w_br: torch.Tensor,
        w_hb: torch.Tensor,
        next_g: torch.Tensor,
        silence_graph: bool = False,
    ) -> torch.Tensor:
        """Compute 700-muscle actions for `skill_version == 13` (0=calm, 1=s4c, 2=bridge)."""
        need_s4c = (mode == 0) | (mode == 1) | ((mode == 2) & (w_br[:, 0] < 1.0 - 1e-6))
        need_br = mode == 2
        act_out = xt.new_zeros((len(xt), 700))

        if bool(need_s4c.all()):
            ro_s = self.core.graph_features(xt, silence_readout=silence_graph, temporal=d_feat, rec_gate=rec_gate)
            act_out = self.core.commands_700(xt, ro_s, self.group_index, rec_gate=rec_gate)
        elif bool(need_s4c.any()):
            idx_s = torch.nonzero(need_s4c, as_tuple=False).flatten()
            ro_s = self.core.graph_features(xt[idx_s], silence_readout=silence_graph, temporal=d_feat[idx_s], rec_gate=rec_gate[idx_s])
            act_out[idx_s] = self.core.commands_700(xt[idx_s], ro_s, self.group_index, rec_gate=rec_gate[idx_s])

        if bool(need_br.any()):
            act_br_full = xt.new_zeros((len(xt), 700))
            if bool(need_br.all()):
                ro_b = self.core.graph_features_bridge(xt, silence_readout=silence_graph, temporal=d_feat)
                act_br_full = self.core.commands_700_bridge(ro_b)
                act_out = ((1.0 - w_br) * act_out + w_br * act_br_full).clamp(-1.0, 1.0)
            else:
                idx_b = torch.nonzero(need_br, as_tuple=False).flatten()
                ro_b = self.core.graph_features_bridge(xt[idx_b], silence_readout=silence_graph, temporal=d_feat[idx_b])
                act_b = self.core.commands_700_bridge(ro_b)
                act_br_full[idx_b] = act_b
                wb = w_br[idx_b]
                act_out[idx_b] = ((1.0 - wb) * act_out[idx_b] + wb * act_b).clamp(-1.0, 1.0)

            if not self.latch_recovery:
                need_hb = need_br & (next_g[:, 3] >= 10.0)
                if bool(need_hb.any()):
                    idx_hb = torch.nonzero(need_hb, as_tuple=False).flatten()
                    z_zero = xt.new_zeros((len(idx_hb), 1))
                    ro_v3 = self.core.graph_features(xt[idx_hb], silence_readout=silence_graph, temporal=d_feat[idx_hb], rec_gate=z_zero)
                    act_v3_sub = self.core.commands_700(xt[idx_hb], ro_v3, self.group_index, rec_gate=z_zero)
                    next_g[idx_hb, 7] = (act_br_full[idx_hb] - act_v3_sub).abs().mean(dim=-1)
                    whb_sub = w_hb[idx_hb]
                    if bool((whb_sub > 0.0).any()):
                        act_out[idx_hb] = ((1.0 - whb_sub) * act_out[idx_hb] + whb_sub * act_v3_sub).clamp(-1.0, 1.0)

        self.core._last_rec_gate = rec_gate
        return act_out

    def sequence(self, raw, state=None, *, silence_graph=False, temporal=None):
        if raw.ndim!=3:raise ValueError('Expected batch/time/physical feature axes')
        x=self.normalize(raw)
        if self.kind=='gru':
            if silence_graph:raise ValueError('Graph intervention requires a graph')
            encoded=torch.tanh(self.encoder(x))
            activity,state=self.recurrence(encoded,state)
            groups=torch.tanh(self.decoder(activity))
            return groups[...,self.group_index],state
        if self.temporal_mode=='causal_delta_v1':
            sver_seq = getattr(self.core, 'skill_version', 1)
            if sver_seq in (11, 12, 13):
                mem_st = None if state is None else state[:, :TEMPORAL_MEM_DIM]
                g_st = None if state is None else state[:, TEMPORAL_MEM_DIM:]
                outs = []
                is_s12 = sver_seq == 12 and self.core.s4_alpha_head is not None
                for t in range(raw.shape[1]):
                    rt = raw[:, t]
                    xt = x[:, t]
                    if temporal is not None:
                        d_feat = temporal[:, t]
                    else:
                        d_feat, mem_st = causal_delta_step(xt, mem_st)
                    if sver_seq == 13:
                        hb_kw = {}
                        if getattr(self, 'handback_adiff_thresh', None) is not None:
                            hb_kw['adiff_thresh'] = float(self.handback_adiff_thresh)
                        if getattr(self, 'handback_clean_ticks', None) is not None:
                            hb_kw['handback_clean_ticks'] = int(self.handback_clean_ticks)
                        if getattr(self, 'handback_ramp_ticks', None) is not None:
                            hb_kw['handback_ramp_ticks'] = int(self.handback_ramp_ticks)
                        mode, rec_gate, w_br, w_hb, g_st = step_proprio_3mode_gate(
                            g_st, rt, xt, d_feat, allow_handback=(not self.latch_recovery), **hb_kw,
                        )
                        outs.append(self._step_v13_actions(
                            xt, d_feat, mode, rec_gate, w_br, w_hb, g_st, silence_graph=silence_graph,
                        ))
                    else:
                        trig, clean = compute_proprio_gate_signals(rt, xt, d_feat)
                        outer_gate, g_st = step_proprio_hysteresis(g_st, trig, clean, latch=self.latch_recovery)
                        if is_s12:
                            alpha = torch.sigmoid(self.core.s4_alpha_logit(xt, d_feat))
                            rec_gate = torch.where(outer_gate > 0.0, outer_gate * alpha, outer_gate)
                        else:
                            rec_gate = outer_gate
                        readout = self.core.graph_features(xt, silence_readout=silence_graph, temporal=d_feat, rec_gate=rec_gate)
                        outs.append(self.core.commands_700(xt, readout, self.group_index, rec_gate=rec_gate))
                cur = torch.cat((mem_st if mem_st is not None else rt.new_zeros((len(raw), TEMPORAL_MEM_DIM)), g_st), dim=-1)
                return torch.stack(outs, dim=1), cur
            if temporal is not None:
                flat=x.reshape(-1,2304)
                readout=self.core.graph_features(flat,silence_readout=silence_graph,temporal=temporal.reshape(-1,TEMPORAL_DIM))
                groups=self.core.base_commands(flat,readout)
                return groups[...,self.group_index].reshape(raw.shape[0],raw.shape[1],700),state
            if raw.shape[1]==1 and state is None:
                flat=x[:,0]
                d_feat,next_state=causal_delta_step(flat,None)
                readout=self.core.graph_features(flat,silence_readout=silence_graph,temporal=d_feat)
                groups=self.core.base_commands(flat,readout)
                return groups[...,self.group_index][:,None],next_state
            outs=[]
            cur=state
            for t in range(raw.shape[1]):
                xt=x[:,t]
                d_feat,cur=causal_delta_step(xt,cur)
                readout=self.core.graph_features(xt,silence_readout=silence_graph,temporal=d_feat)
                groups=self.core.base_commands(xt,readout)
                outs.append(groups[...,self.group_index])
            return torch.stack(outs,dim=1),cur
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
        if self.temporal_mode=='causal_delta_v1':
            x=self.normalize(raw)
            sver_st = getattr(self.core, 'skill_version', 1)
            if sver_st in (11, 12, 13):
                mem_st = None if state is None else state[:, :TEMPORAL_MEM_DIM]
                g_st = None if state is None else state[:, TEMPORAL_MEM_DIM:]
                d_feat, next_mem = causal_delta_step(x, mem_st, reset=reset)
                if sver_st == 13:
                    hb_kw = {}
                    if getattr(self, 'handback_adiff_thresh', None) is not None:
                        hb_kw['adiff_thresh'] = float(self.handback_adiff_thresh)
                    if getattr(self, 'handback_clean_ticks', None) is not None:
                        hb_kw['handback_clean_ticks'] = int(self.handback_clean_ticks)
                    if getattr(self, 'handback_ramp_ticks', None) is not None:
                        hb_kw['handback_ramp_ticks'] = int(self.handback_ramp_ticks)
                    mode, rec_gate, w_br, w_hb, next_g = step_proprio_3mode_gate(
                        g_st, raw, x, d_feat, allow_handback=(not self.latch_recovery), reset=reset, **hb_kw,
                    )
                    act_700 = self._step_v13_actions(
                        x, d_feat, mode, rec_gate, w_br, w_hb, next_g, silence_graph=silence_graph,
                    )
                    return act_700, torch.cat((next_mem, next_g), dim=-1)
                trig, clean = compute_proprio_gate_signals(raw, x, d_feat)
                outer_gate, next_g = step_proprio_hysteresis(g_st, trig, clean, reset=reset, latch=self.latch_recovery)
                if sver_st == 12 and self.core.s4_alpha_head is not None:
                    alpha = torch.sigmoid(self.core.s4_alpha_logit(x, d_feat))
                    rec_gate = torch.where(outer_gate > 0.0, outer_gate * alpha, outer_gate)
                else:
                    rec_gate = outer_gate
                readout = self.core.graph_features(x, silence_readout=silence_graph, temporal=d_feat, rec_gate=rec_gate)
                act_700 = self.core.commands_700(x, readout, self.group_index, rec_gate=rec_gate)
                return act_700, torch.cat((next_mem, next_g), dim=-1)
            d_feat,next_state=causal_delta_step(x,state,reset=reset)
            readout=self.core.graph_features(x,silence_readout=silence_graph,temporal=d_feat)
            groups=self.core.base_commands(x,readout)
            return groups[...,self.group_index],next_state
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
