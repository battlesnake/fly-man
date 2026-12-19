"""Mine and verify a 100%-unmodified FlyWire v783 4-axis interior binary-DAC circuit.

The circuit consists of:
- H = ['h_fwd', 'h_lat', 'h_turn', 'h_height']: 4 distinct interior hub neurons.
- U = [U_0, U_1, U_2, U_3]: 4 disjoint 6-neuron presynaptic trigger banks (24 neurons total)
  with exact zero cross-axis synapses (U_a -> h_b == 0 for b != a) and graduated 64-level
  tanh DAC transfer curves under unmodified incoming_l2.npz weights.
- S (512 neurons): upstream sensory/vision input pool selected from 2-hop ancestors of U
  reaching all 24 trigger neurons in 2 hops (S -> L_pre -> U).
- M (512 neurons): downstream motor readout pool (exact match to select_interfaces outputs).
- P (1024 neurons): fast proprioceptive reflex pool reaching M in 2 hops with zero direct
  synapses onto any hub in H (overlapping standard interface inputs where compatible).
"""

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from human_fly.connectome import PROCESSED
from human_fly.graph_policy import select_interfaces


AXES = ("h_fwd", "h_lat", "h_turn", "h_height")
DEFAULT_OUTPUT = Path("configs/flywire_command_dac_v1.json")
STD_INPUTS = 1024
STD_OUTPUTS = 512
STD_ROUNDS = 2
STD_SEED = 20261029
NUM_TRIGGERS_PER_AXIS = 6
SENSORY_POOL_SIZE = 512
PROPRIOCEPTIVE_POOL_SIZE = 1024
MIN_U_IN_DEG = 10
MIN_H_OUT_DEG = 15
MIN_H_M_REACH = 20
MIN_COLLECTIVE_ANCESTORS = 1000
CANDIDATE_GAINS = (1.75, 2.0, 2.25, 2.5, 3.0, 3.5)


def load_connectome(connectome_dir: Path):
    """Load unmodified FlyWire v783 signed counts, incoming_l2 operator, and root IDs."""
    signed = sparse.load_npz(connectome_dir / "signed_counts.npz").tocsr()
    incoming = sparse.load_npz(connectome_dir / "incoming_l2.npz").tocsr()
    neuron_ids = np.load(connectome_dir / "neuron_ids.npy")
    if signed.shape != incoming.shape or signed.shape[0] != signed.shape[1]:
        raise ValueError(f"Mismatched or non-square shapes: {signed.shape} vs {incoming.shape}")
    if len(neuron_ids) != signed.shape[0]:
        raise ValueError(f"neuron_ids length {len(neuron_ids)} != matrix size {signed.shape[0]}")
    if signed.nnz != incoming.nnz:
        raise ValueError(f"nnz mismatch: signed={signed.nnz} vs incoming={incoming.nnz}")
    binary = sparse.csr_matrix(
        (np.ones(incoming.nnz, dtype=np.float32), incoming.indices, incoming.indptr),
        shape=incoming.shape,
    )
    return signed, incoming, binary, neuron_ids


def _bits_table() -> np.ndarray:
    """Return (64, 6) binary code matrix where bit k corresponds to (code >> k) & 1."""
    return np.array([[(code >> k) & 1 for k in range(NUM_TRIGGERS_PER_AXIS)] for code in range(64)], dtype=np.float64)


def evaluate_dac_curve(weights: np.ndarray, hub_gain: float) -> tuple[dict, list[dict]]:
    """Compute sorted 64-entry binary DAC lookup table and transfer metrics."""
    bits = _bits_table()
    w = np.asarray(weights, dtype=np.float64)
    raw_drive = bits @ w
    hub_values = np.tanh(float(hub_gain) * raw_drive)

    # Greedy spacing check at >= 0.03 step across sorted values
    sorted_vals = np.sort(hub_values)
    kept = [float(sorted_vals[0])]
    for val in sorted_vals[1:]:
        if float(val) - kept[-1] >= 0.03:
            kept.append(float(val))

    in_band = sorted_vals[(sorted_vals >= -0.80) & (sorted_vals <= 0.80)]
    band_pts = np.concatenate(([-0.80], in_band, [0.80])) if len(in_band) else np.array([-0.80, 0.80])
    max_gap_band = float(np.diff(band_pts).max())
    max_gap_overall = float(np.diff(sorted_vals).max())

    pos_vals = sorted_vals[sorted_vals > 1e-6]
    neg_vals = sorted_vals[sorted_vals < -1e-6]
    nearest_pos = float(pos_vals[0]) if len(pos_vals) else 1.0
    nearest_neg = float(neg_vals[-1]) if len(neg_vals) else -1.0

    order = sorted(range(64), key=lambda idx: (float(hub_values[idx]), idx))
    lut = [
        {
            "code_int": int(code),
            "bits": [int(b) for b in bits[code]],
            "raw_drive": float(raw_drive[code]),
            "hub_value": float(hub_values[code]),
        }
        for code in order
    ]
    metrics = {
        "hub_gain": float(hub_gain),
        "num_distinct_levels_eps1e5": int(len(np.unique(np.round(hub_values, 5)))),
        "num_well_spaced_levels_003": int(len(kept)),
        "min_value": float(sorted_vals[0]),
        "max_value": float(sorted_vals[-1]),
        "neutral_value": float(hub_values[0]),
        "max_gap_in_minus080_plus080": max_gap_band,
        "max_gap_overall": max_gap_overall,
        "nearest_negative_to_zero": nearest_neg,
        "nearest_positive_to_zero": nearest_pos,
    }
    return metrics, lut


def _score_candidate_hubs(
    incoming: sparse.csr_matrix,
    in_deg: np.ndarray,
    out_deg: np.ndarray,
    reach_m_w_cnt: np.ndarray,
    from_in_std: np.ndarray,
    is_std: np.ndarray,
) -> list[dict]:
    """Screen and score candidate interior hubs with strong graduated 6-trigger DAC curves."""
    candidates = np.flatnonzero(
        (~is_std)
        & (from_in_std == 0)
        & (out_deg >= MIN_H_OUT_DEG)
        & (reach_m_w_cnt >= 35)
        & (in_deg >= NUM_TRIGGERS_PER_AXIS)
        & (in_deg <= 60)
    )
    pre_scored = []
    for h in candidates:
        s, e = incoming.indptr[h], incoming.indptr[h + 1]
        cols = incoming.indices[s:e]
        vals = incoming.data[s:e]
        mask = (in_deg[cols] >= MIN_U_IN_DEG) & (~is_std[cols])
        vals = vals[mask]
        pos = np.sort(vals[vals > 0])[::-1]
        neg = np.sort(-vals[vals < 0])[::-1]
        if len(pos) >= 2 and len(neg) >= 2 and pos[:4].sum() >= 0.35 and neg[:4].sum() >= 0.35:
            p_top = pos[:3].sum() if len(pos) >= 3 else pos.sum()
            n_top = neg[:3].sum() if len(neg) >= 3 else neg.sum()
            pre_scored.append((float(min(p_top, n_top)), int(h)))
    pre_scored.sort(reverse=True)

    bits = _bits_table()
    pool = []
    for _, h in pre_scored[:300]:
        s, e = incoming.indptr[h], incoming.indptr[h + 1]
        cols = incoming.indices[s:e]
        vals = incoming.data[s:e]
        mask = (in_deg[cols] >= MIN_U_IN_DEG) & (~is_std[cols])
        cols, vals = cols[mask], vals[mask]

        pos_ord = [i for i in np.argsort(-vals) if vals[i] > 0][:5]
        neg_ord = [i for i in np.argsort(vals) if vals[i] < 0][:5]
        best = None
        for k_pos, k_neg in ((3, 3), (4, 2), (2, 4)):
            if len(pos_ord) < k_pos or len(neg_ord) < k_neg:
                continue
            combs = [list(pc) + list(nc) for pc in combinations(pos_ord, k_pos) for nc in combinations(neg_ord, k_neg)]
            w_mat = np.array([vals[idx] for idx in combs], dtype=np.float64)
            raw_all = w_mat @ bits.T
            for gain in CANDIDATE_GAINS:
                v_all = np.tanh(gain * raw_all)
                valid = np.flatnonzero((v_all.min(axis=1) <= -0.88) & (v_all.max(axis=1) >= 0.88))
                for k in valid:
                    sv = np.sort(v_all[k])
                    kept = [sv[0]]
                    for v in sv[1:]:
                        if v - kept[-1] >= 0.03:
                            kept.append(v)
                    if len(kept) < 35:
                        continue
                    in_band = sv[(sv >= -0.80) & (sv <= 0.80)]
                    max_gap = float(np.diff(np.concatenate(([-0.80], in_band, [0.80]))).max())
                    pos_near0 = float(sv[sv > 1e-6][0]) if np.any(sv > 1e-6) else 1.0
                    neg_near0 = float(sv[sv < -1e-6][-1]) if np.any(sv < -1e-6) else -1.0
                    if max_gap <= 0.06 and pos_near0 <= 0.06 and neg_near0 >= -0.06:
                        score = len(kept) - 80.0 * max_gap
                        if best is None or score > best["score"]:
                            u_idx = cols[combs[k]].astype(np.int64)
                            w_sel = w_mat[k]
                            # Order triggers: descending positive then ascending (most negative last or descending by |w|)
                            # Keep canonical order: positive weights descending, then negative weights descending (less neg -> more neg)
                            order = np.argsort(-w_sel)
                            best = {
                                "score": float(score),
                                "hub": int(h),
                                "gain": float(gain),
                                "u_indices": u_idx[order],
                                "w_l2": w_sel[order],
                            }
        if best is not None:
            pool.append(best)
    pool.sort(key=lambda d: (-d["score"], d["hub"]))
    return pool


def select_four_crosstalk_free_hubs(
    signed: sparse.csr_matrix,
    pool: list[dict],
) -> list[dict]:
    """Select 4 mutually disjoint hubs & 6-neuron trigger banks with zero cross-axis synapses."""
    chosen = []
    for cand in pool:
        h_new = cand["hub"]
        u_new = set(cand["u_indices"].tolist())
        if h_new in u_new:
            continue
        ok = True
        for prev in chosen:
            h_p = prev["hub"]
            u_p = set(prev["u_indices"].tolist())
            if h_new == h_p or h_new in u_p or h_p in u_new or (u_new & u_p):
                ok = False
                break
            if np.any(signed[h_p, list(u_new)].toarray() != 0) or np.any(signed[h_new, list(u_p)].toarray() != 0):
                ok = False
                break
        if ok:
            chosen.append(cand)
            if len(chosen) == len(AXES):
                return chosen
    raise RuntimeError(f"Could only find {len(chosen)} cross-talk-free hubs; need {len(AXES)}")


def select_sensory_pool(
    incoming: sparse.csr_matrix,
    binary: sparse.csr_matrix,
    hub_indices: np.ndarray,
    trigger_indices: np.ndarray,
    motor_indices: np.ndarray,
    in_std: np.ndarray,
    pool_size: int = SENSORY_POOL_SIZE,
) -> tuple[np.ndarray, int]:
    """Select 512 sensory neurons from 2-hop ancestors of U reaching all 24 triggers."""
    n = incoming.shape[0]
    mask_u = np.zeros(n, dtype=np.float32)
    mask_u[trigger_indices] = 1.0
    l_pre_all = (binary.T @ mask_u) > 0
    anc_2hop = (binary.T @ l_pre_all.astype(np.float32)) > 0

    u_or_h = np.zeros(n, dtype=bool)
    u_or_h[trigger_indices] = True
    u_or_h[hub_indices] = True
    collective_anc_count = int(np.sum(anc_2hop & (~u_or_h)))
    if collective_anc_count < MIN_COLLECTIVE_ANCESTORS:
        raise ValueError(f"Collective 2-hop ancestors {collective_anc_count} < {MIN_COLLECTIVE_ANCESTORS}")

    excluded = u_or_h.copy()
    excluded[motor_indices] = True
    excluded[in_std] = True
    # Also ensure S has zero direct synapses onto H so sensory drive routes through upstream circuits
    to_h = np.asarray(binary[hub_indices, :].sum(axis=0)).ravel() > 0
    candidates = np.flatnonzero(anc_2hop & (~excluded) & (~to_h))
    if len(candidates) < pool_size:
        raise ValueError(f"Insufficient eligible sensory ancestors: {len(candidates)} < {pool_size}")

    # Restrict intermediate L_pre candidates to nodes disjoint from U, H, M, in_std so paths never pass through hubs
    inter_mask = (~excluded).astype(np.float32)
    diag_inter = sparse.diags(inter_mask, format="csr")
    reach_u_w = (incoming[trigger_indices, :] @ diag_inter @ incoming[:, candidates]).tocsr()
    reach_u_bin = (binary[trigger_indices, :] @ diag_inter @ binary[:, candidates]).tocsr()

    selected_pos = []
    used = np.zeros(len(candidates), dtype=bool)

    # First guarantee every trigger u in U is reached by up to 10 strong sensory inputs
    for u_row in range(len(trigger_indices)):
        s_w, e_w = reach_u_w.indptr[u_row], reach_u_w.indptr[u_row + 1]
        cols_w = reach_u_w.indices[s_w:e_w]
        vals_w = np.abs(reach_u_w.data[s_w:e_w])
        # Verify binary reach on the same row
        cols_b = set(reach_u_bin.indices[reach_u_bin.indptr[u_row]:reach_u_bin.indptr[u_row + 1]].tolist())
        order = np.argsort(-vals_w)
        added = 0
        for idx in order:
            col = int(cols_w[idx])
            if not used[col] and col in cols_b:
                used[col] = True
                selected_pos.append(col)
                added += 1
                if added >= 10:
                    break
        if added == 0:
            raise RuntimeError(f"Trigger row {u_row} has no reachable sensory candidate")

    # Fill remaining slots up to pool_size ranked by number of triggers reached and total 2-hop drive
    reach_u_csc = reach_u_w.tocsc()
    deg_to_u = np.diff(reach_u_csc.indptr)
    drive_to_u = np.asarray(np.abs(reach_u_csc).sum(axis=0)).ravel()
    remaining = np.flatnonzero(~used)
    rem_order = sorted(
        remaining.tolist(),
        key=lambda col: (-int(deg_to_u[col]), -float(drive_to_u[col]), int(candidates[col])),
    )
    need = pool_size - len(selected_pos)
    selected_pos.extend(rem_order[:need])
    sensory = np.sort(candidates[np.asarray(selected_pos, dtype=np.int64)])
    return sensory, collective_anc_count


def select_proprioceptive_pool(
    incoming: sparse.csr_matrix,
    binary: sparse.csr_matrix,
    hub_indices: np.ndarray,
    trigger_indices: np.ndarray,
    sensory_indices: np.ndarray,
    motor_indices: np.ndarray,
    in_std_compat: np.ndarray,
    reach_m_w_cnt: np.ndarray,
    pool_size: int = PROPRIOCEPTIVE_POOL_SIZE,
) -> np.ndarray:
    """Select 1024 proprioceptive reflex neurons reaching M in 2 hops with 0 edges to H."""
    n = incoming.shape[0]
    to_h = np.asarray(binary[hub_indices, :].sum(axis=0)).ravel() > 0
    if np.any(to_h[in_std_compat]):
        raise RuntimeError("Standard compatible proprioceptive inputs unexpectedly synapse onto H")

    excluded = np.zeros(n, dtype=bool)
    excluded[hub_indices] = True
    excluded[trigger_indices] = True
    excluded[sensory_indices] = True
    excluded[motor_indices] = True
    excluded[in_std_compat] = True

    need = pool_size - len(in_std_compat)
    if need < 0:
        raise ValueError(f"in_std_compat ({len(in_std_compat)}) exceeds pool_size ({pool_size})")
    if need == 0:
        return np.sort(in_std_compat)

    eligible = np.flatnonzero((~excluded) & (~to_h) & (reach_m_w_cnt > 0))
    if len(eligible) < need:
        raise ValueError(f"Insufficient proprioceptive filler neurons: {len(eligible)} < {need}")
    filler_order = sorted(
        eligible.tolist(),
        key=lambda idx: (-int(reach_m_w_cnt[idx]), int(idx)),
    )
    filler = np.asarray(filler_order[:need], dtype=np.int64)
    return np.sort(np.concatenate((in_std_compat, filler)))


def mine_circuit(connectome_dir: Path, output_path: Path) -> dict:
    """Mine, verify, and serialize the unmodified FlyWire v783 4-axis DAC circuit."""
    started = time.perf_counter()
    signed, incoming, binary, neuron_ids = load_connectome(connectome_dir)
    n = signed.shape[0]
    in_deg = np.diff(signed.indptr)
    out_deg = np.bincount(signed.indices, minlength=n)

    in_std, out_std = select_interfaces(incoming, STD_INPUTS, STD_OUTPUTS, STD_ROUNDS, STD_SEED)
    motor_indices = np.sort(out_std.astype(np.int64))

    reach_m_w = (incoming[motor_indices, :] @ incoming).tocsc()
    reach_m_w_cnt = np.diff(reach_m_w.indptr)
    reach_m_bin_cnt = np.diff((binary[motor_indices, :] @ binary).tocsc().indptr)
    in_std_compat = np.sort(in_std[reach_m_w_cnt[in_std] > 0].astype(np.int64))

    is_std = np.zeros(n, dtype=bool)
    is_std[in_std] = True
    is_std[motor_indices] = True
    from_in_std = np.asarray(binary[:, in_std].sum(axis=1)).ravel()

    pool = _score_candidate_hubs(incoming, in_deg, out_deg, reach_m_w_cnt, from_in_std, is_std)
    chosen = select_four_crosstalk_free_hubs(signed, pool)

    hub_indices = np.array([c["hub"] for c in chosen], dtype=np.int64)
    trigger_indices = np.concatenate([c["u_indices"] for c in chosen]).astype(np.int64)

    sensory_indices, collective_anc_count = select_sensory_pool(
        incoming, binary, hub_indices, trigger_indices, motor_indices, in_std
    )
    proprio_indices = select_proprioceptive_pool(
        incoming, binary, hub_indices, trigger_indices, sensory_indices, motor_indices, in_std_compat, reach_m_w_cnt
    )

    # Full end-to-end verification checks on unmodified matrices
    sets = {
        "S": set(sensory_indices.tolist()),
        "U": set(trigger_indices.tolist()),
        "H": set(hub_indices.tolist()),
        "P": set(proprio_indices.tolist()),
        "M": set(motor_indices.tolist()),
    }
    total_len = sum(len(v) for v in sets.values())
    union_len = len(set().union(*sets.values()))
    if total_len != union_len:
        raise RuntimeError("Pools S, U, H, P, M are not strictly pairwise disjoint")

    # Verify S -> L_pre -> U (all 24 triggers reached in 2 hops)
    s_to_u_bin = (binary[trigger_indices, :] @ binary[:, sensory_indices]).tocsr()
    s_to_u_w = (incoming[trigger_indices, :] @ incoming[:, sensory_indices]).tocsr()
    s_to_u_bin_counts = np.diff(s_to_u_bin.indptr)
    s_to_u_w_counts = np.diff(s_to_u_w.indptr)
    if np.any(s_to_u_bin_counts == 0) or np.any(s_to_u_w_counts == 0):
        raise RuntimeError("Not all 24 triggers reached from S in 2 hops")

    # Verify H -> L_post -> M (>= 20 readout nodes in 2 hops with nonzero incoming_l2 weight)
    h_to_m_w = (incoming[motor_indices, :] @ incoming[:, hub_indices]).tocsc()
    h_to_m_bin = (binary[motor_indices, :] @ binary[:, hub_indices]).tocsc()
    h_to_m_w_counts = np.diff(h_to_m_w.indptr)
    h_to_m_bin_counts = np.diff(h_to_m_bin.indptr)
    if np.any(h_to_m_w_counts < MIN_H_M_REACH):
        raise RuntimeError(f"Hub 2-hop motor reach below {MIN_H_M_REACH}: {h_to_m_w_counts.tolist()}")

    # Verify P -> L_prop -> M (all 1024 reach M in 2 hops) and P -> H == 0
    p_to_m_w_counts = reach_m_w_cnt[proprio_indices]
    p_to_m_bin_counts = reach_m_bin_cnt[proprio_indices]
    if np.any(p_to_m_w_counts == 0) or np.any(p_to_m_bin_counts == 0):
        raise RuntimeError("Some proprioceptive neurons do not reach M in 2 hops")
    p_to_h_max = int(np.abs(signed[hub_indices, :][:, proprio_indices].toarray()).max())
    if p_to_h_max != 0:
        raise RuntimeError(f"Nonzero direct synapse from P to H: max abs = {p_to_h_max}")
    s_to_h_max = int(np.abs(signed[hub_indices, :][:, sensory_indices].toarray()).max())

    # Verify 4 x 24 cross-talk matrix is strictly block-diagonal
    cross_talk = signed[hub_indices, :][:, trigger_indices].toarray().astype(int)
    for ax_idx in range(len(AXES)):
        row = cross_talk[ax_idx]
        lo, hi = ax_idx * NUM_TRIGGERS_PER_AXIS, (ax_idx + 1) * NUM_TRIGGERS_PER_AXIS
        if np.any(row[:lo] != 0) or np.any(row[hi:] != 0):
            raise RuntimeError(f"Cross-axis synapse detected on axis {AXES[ax_idx]}")
        if np.any(row[lo:hi] == 0):
            raise RuntimeError(f"Missing trigger synapse on axis {AXES[ax_idx]}")

    # Build axis payloads
    axes_payload = {}
    for ax_idx, (ax_name, c) in enumerate(zip(AXES, chosen)):
        h = c["hub"]
        u_arr = c["u_indices"]
        raw_row = signed[h].toarray().ravel()
        l1_norm = float(np.abs(raw_row).sum())
        l2_norm = float(np.linalg.norm(raw_row))

        raw_counts = signed[h, u_arr].toarray().ravel().astype(int)
        w_l2 = incoming[h, u_arr].toarray().ravel().astype(np.float64)
        w_l1 = raw_counts.astype(np.float64) / l1_norm

        dac_l2, lut_l2 = evaluate_dac_curve(w_l2, c["gain"])
        dac_l1_same_gain, _ = evaluate_dac_curve(w_l1, c["gain"])
        scaled_l1_gain = float(c["gain"] * (l1_norm / l2_norm))
        dac_l1_scaled_gain, _ = evaluate_dac_curve(w_l1, scaled_l1_gain)

        triggers_list = []
        for bit_idx, u_idx in enumerate(u_arr.tolist()):
            u_global_pos = ax_idx * NUM_TRIGGERS_PER_AXIS + bit_idx
            triggers_list.append(
                {
                    "bit_index": int(bit_idx),
                    "neuron_index": int(u_idx),
                    "root_id": int(neuron_ids[u_idx]),
                    "raw_synapse_count": int(raw_counts[bit_idx]),
                    "sign": int(1 if raw_counts[bit_idx] > 0 else -1),
                    "incoming_l2_weight": float(w_l2[bit_idx]),
                    "incoming_l1_weight": float(w_l1[bit_idx]),
                    "in_deg": int(in_deg[u_idx]),
                    "out_deg": int(out_deg[u_idx]),
                    "ancestors_2hop_in_S": int(s_to_u_w_counts[u_global_pos]),
                }
            )

        axes_payload[ax_name] = {
            "hub_index": int(h),
            "hub_root_id": int(neuron_ids[h]),
            "hub_gain": float(c["gain"]),
            "in_deg": int(in_deg[h]),
            "out_deg": int(out_deg[h]),
            "row_l1_norm": l1_norm,
            "row_l2_norm": l2_norm,
            "m_reach_2hop_bin": int(h_to_m_bin_counts[ax_idx]),
            "m_reach_2hop_weighted": int(h_to_m_w_counts[ax_idx]),
            "triggers": triggers_list,
            "dac_metrics_l2": dac_l2,
            "dac_metrics_l1_at_hub_gain": dac_l1_same_gain,
            "dac_metrics_l1_at_matched_gain": dac_l1_scaled_gain,
            "dac_lookup_table": lut_l2,
        }

    config = {
        "schema_version": 1,
        "source_connectome": {
            "dir": str(connectome_dir),
            "neurons": int(n),
            "nonzero_edges": int(signed.nnz),
            "matrix_orientation": "row=postsynaptic, column=presynaptic; incoming = A @ activity",
            "primary_operator": "incoming_l2.npz",
            "unmodified": True,
        },
        "standard_interface": {
            "inputs": STD_INPUTS,
            "outputs": STD_OUTPUTS,
            "rounds": STD_ROUNDS,
            "seed": STD_SEED,
            "motor_equals_std_outputs": True,
            "proprioceptive_std_overlap_count": int(len(in_std_compat)),
        },
        "axis_names": list(AXES),
        "axes": axes_payload,
        "pools": {
            "H": {
                "size": int(len(hub_indices)),
                "indices": hub_indices.tolist(),
                "root_ids": neuron_ids[hub_indices].tolist(),
            },
            "U": {
                "size": int(len(trigger_indices)),
                "indices": trigger_indices.tolist(),
                "root_ids": neuron_ids[trigger_indices].tolist(),
            },
            "S": {
                "size": int(len(sensory_indices)),
                "indices": sensory_indices.tolist(),
                "root_ids": neuron_ids[sensory_indices].tolist(),
            },
            "P": {
                "size": int(len(proprio_indices)),
                "indices": proprio_indices.tolist(),
                "root_ids": neuron_ids[proprio_indices].tolist(),
            },
            "M": {
                "size": int(len(motor_indices)),
                "indices": motor_indices.tolist(),
                "root_ids": neuron_ids[motor_indices].tolist(),
            },
        },
        "cross_talk_matrix_4x24": cross_talk.tolist(),
        "verification_summary": {
            "pairwise_disjoint_S_U_H_P_M": True,
            "min_trigger_in_deg": int(in_deg[trigger_indices].min()),
            "collective_U_2hop_ancestors_disjoint_U_H": int(collective_anc_count),
            "S_to_U_2hop_bin_reached_count": int(np.sum(s_to_u_bin_counts > 0)),
            "S_to_U_2hop_weighted_reached_count": int(np.sum(s_to_u_w_counts > 0)),
            "S_to_U_min_paths_per_trigger": int(s_to_u_w_counts.min()),
            "H_out_deg": out_deg[hub_indices].tolist(),
            "H_to_M_2hop_bin_reached_counts": h_to_m_bin_counts.tolist(),
            "H_to_M_2hop_weighted_reached_counts": h_to_m_w_counts.tolist(),
            "P_to_M_2hop_bin_reached_count": int(np.sum(p_to_m_bin_counts > 0)),
            "P_to_M_2hop_weighted_reached_count": int(np.sum(p_to_m_w_counts > 0)),
            "P_to_H_direct_synapse_max_abs": p_to_h_max,
            "S_to_H_direct_synapse_max_abs": s_to_h_max,
            "cross_talk_U_to_other_H_max_abs": 0,
            "mining_elapsed_seconds": float(time.perf_counter() - started),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(config, indent=2) + "\n")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connectome-dir", type=Path, default=PROCESSED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    config = mine_circuit(args.connectome_dir, args.output)
    summary = {
        "output": str(args.output),
        "verification_summary": config["verification_summary"],
        "axes": {
            ax: {
                "hub_index": info["hub_index"],
                "hub_root_id": info["hub_root_id"],
                "hub_gain": info["hub_gain"],
                "raw_synapse_counts": [t["raw_synapse_count"] for t in info["triggers"]],
                "dac_metrics_l2": info["dac_metrics_l2"],
                "dac_metrics_l1_at_hub_gain": info["dac_metrics_l1_at_hub_gain"],
            }
            for ax, info in config["axes"].items()
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
