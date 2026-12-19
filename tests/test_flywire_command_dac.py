"""Verification tests for the unmodified FlyWire v783 4-axis interior binary-DAC circuit."""

import json
import math
from pathlib import Path
import unittest

import numpy as np
from scipy import sparse

from human_fly.connectome import PROCESSED
from human_fly.graph_policy import select_interfaces


CONFIG_PATH = Path("configs/flywire_command_dac_v1.json")
AXES = ("h_fwd", "h_lat", "h_turn", "h_height")


class FlyWireCommandDacTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG_PATH.read_text())
        cls.signed = sparse.load_npz(PROCESSED / "signed_counts.npz").tocsr()
        cls.incoming = sparse.load_npz(PROCESSED / "incoming_l2.npz").tocsr()
        cls.neuron_ids = np.load(PROCESSED / "neuron_ids.npy")
        cls.binary = sparse.csr_matrix(
            (np.ones(cls.incoming.nnz, dtype=np.float32), cls.incoming.indices, cls.incoming.indptr),
            shape=cls.incoming.shape,
        )
        cls.in_deg = np.diff(cls.signed.indptr)
        cls.out_deg = np.bincount(cls.signed.indices, minlength=cls.signed.shape[0])

    def test_root_id_and_index_consistency(self):
        self.assertEqual(tuple(self.config["axis_names"]), AXES)
        for pool_name, expected_size in (("H", 4), ("U", 24), ("S", 512), ("P", 1024), ("M", 512)):
            pool = self.config["pools"][pool_name]
            idx = np.asarray(pool["indices"], dtype=np.int64)
            rids = np.asarray(pool["root_ids"], dtype=np.int64)
            self.assertEqual(pool["size"], expected_size)
            self.assertEqual(len(idx), expected_size)
            self.assertEqual(len(np.unique(idx)), expected_size)
            self.assertTrue(np.all((idx >= 0) & (idx < len(self.neuron_ids))))
            np.testing.assert_array_equal(self.neuron_ids[idx], rids)

        for ax in AXES:
            info = self.config["axes"][ax]
            h = info["hub_index"]
            self.assertEqual(int(self.neuron_ids[h]), info["hub_root_id"])
            for trig in info["triggers"]:
                u = trig["neuron_index"]
                self.assertEqual(int(self.neuron_ids[u]), trig["root_id"])

    def test_strict_pairwise_disjoint_pools_and_standard_interface(self):
        pools = {name: set(self.config["pools"][name]["indices"]) for name in ("S", "U", "H", "P", "M")}
        all_nodes = set().union(*pools.values())
        self.assertEqual(len(all_nodes), sum(len(v) for v in pools.values()))

        in_std, out_std = select_interfaces(self.incoming, 1024, 512, 2, 20261029)
        np.testing.assert_array_equal(np.asarray(self.config["pools"]["M"]["indices"], dtype=np.int64), np.sort(out_std))
        overlap_p = len(pools["P"] & set(in_std.tolist()))
        self.assertGreaterEqual(overlap_p, 900)

    def test_unmodified_weights_degrees_and_zero_crosstalk(self):
        hub_indices = np.asarray(self.config["pools"]["H"]["indices"], dtype=np.int64)
        trigger_indices = np.asarray(self.config["pools"]["U"]["indices"], dtype=np.int64)
        proprio_indices = np.asarray(self.config["pools"]["P"]["indices"], dtype=np.int64)

        for ax_idx, ax in enumerate(AXES):
            info = self.config["axes"][ax]
            h = info["hub_index"]
            self.assertEqual(h, int(hub_indices[ax_idx]))
            self.assertGreaterEqual(int(self.out_deg[h]), 15)
            self.assertEqual(int(self.out_deg[h]), info["out_deg"])
            self.assertGreaterEqual(info["hub_gain"], 1.5)
            self.assertLessEqual(info["hub_gain"], 4.0)

            for bit_idx, trig in enumerate(info["triggers"]):
                u = trig["neuron_index"]
                self.assertEqual(u, int(trigger_indices[ax_idx * 6 + bit_idx]))
                self.assertGreaterEqual(int(self.in_deg[u]), 10)
                self.assertEqual(int(self.in_deg[u]), trig["in_deg"])
                raw = int(self.signed[h, u])
                w_l2 = float(self.incoming[h, u])
                self.assertNotEqual(raw, 0)
                self.assertEqual(raw, trig["raw_synapse_count"])
                self.assertEqual(1 if raw > 0 else -1, trig["sign"])
                self.assertAlmostEqual(w_l2, trig["incoming_l2_weight"], places=6)

        # Strict block-diagonal 4 x 24 cross-talk matrix (0 direct synapses U_a -> h_b for b != a)
        cross_signed = self.signed[hub_indices, :][:, trigger_indices].toarray().astype(int)
        cross_inc = self.incoming[hub_indices, :][:, trigger_indices].toarray()
        self.assertEqual(cross_signed.tolist(), self.config["cross_talk_matrix_4x24"])
        for ax_idx in range(4):
            lo, hi = ax_idx * 6, (ax_idx + 1) * 6
            off_diag_signed = np.delete(cross_signed[ax_idx], slice(lo, hi))
            off_diag_inc = np.delete(cross_inc[ax_idx], slice(lo, hi))
            self.assertEqual(int(np.abs(off_diag_signed).max()), 0)
            self.assertEqual(float(np.abs(off_diag_inc).max()), 0.0)

        # Zero direct synapses P -> H
        p_to_h = self.signed[hub_indices, :][:, proprio_indices].toarray()
        self.assertEqual(int(np.abs(p_to_h).max()), 0)

    def test_upstream_interiority_and_two_hop_connectivity(self):
        hub_indices = np.asarray(self.config["pools"]["H"]["indices"], dtype=np.int64)
        trigger_indices = np.asarray(self.config["pools"]["U"]["indices"], dtype=np.int64)
        sensory_indices = np.asarray(self.config["pools"]["S"]["indices"], dtype=np.int64)
        proprio_indices = np.asarray(self.config["pools"]["P"]["indices"], dtype=np.int64)
        motor_indices = np.asarray(self.config["pools"]["M"]["indices"], dtype=np.int64)

        # Collective 2-hop ancestors of U disjoint from U U H >= 1000
        mask_u = np.zeros(self.signed.shape[0], dtype=np.float32)
        mask_u[trigger_indices] = 1.0
        l_pre_all = (self.binary.T @ mask_u) > 0
        anc_2hop = (self.binary.T @ l_pre_all.astype(np.float32)) > 0
        u_or_h = np.zeros(self.signed.shape[0], dtype=bool)
        u_or_h[trigger_indices] = True
        u_or_h[hub_indices] = True
        collective_anc = np.sum(anc_2hop & (~u_or_h))
        self.assertGreaterEqual(int(collective_anc), 1000)
        self.assertTrue(np.all(anc_2hop[sensory_indices]))

        # S -> L_pre -> U reaches all 24 triggers in 2 hops (both binary and incoming_l2 nonzero)
        s_to_u_bin = (self.binary[trigger_indices, :] @ self.binary[:, sensory_indices]).tocsr()
        s_to_u_w = (self.incoming[trigger_indices, :] @ self.incoming[:, sensory_indices]).tocsr()
        self.assertTrue(np.all(np.diff(s_to_u_bin.indptr) > 0))
        self.assertTrue(np.all(np.diff(s_to_u_w.indptr) > 0))

        # Also check S -> L_pre -> U with intermediates disjoint from S U U U H U P U M
        excluded = np.zeros(self.signed.shape[0], dtype=bool)
        for arr in (sensory_indices, trigger_indices, hub_indices, proprio_indices, motor_indices):
            excluded[arr] = True
        diag_inter = sparse.diags((~excluded).astype(np.float32), format="csr")
        s_to_u_clean = (self.incoming[trigger_indices, :] @ diag_inter @ self.incoming[:, sensory_indices]).tocsr()
        self.assertTrue(np.all(np.diff(s_to_u_clean.indptr) > 0))

        # H -> L_post -> M: every hub reaches >= 20 readout nodes in M in 2 hops with nonzero incoming_l2 weights
        h_to_m_w = (self.incoming[motor_indices, :] @ self.incoming[:, hub_indices]).tocsc()
        h_to_m_counts = np.diff(h_to_m_w.indptr)
        self.assertTrue(np.all(h_to_m_counts >= 20), f"Hub motor reaches: {h_to_m_counts.tolist()}")

        # P -> L_prop -> M: every proprioceptive neuron reaches M in 2 hops with nonzero incoming_l2 weights
        p_to_m_w = (self.incoming[motor_indices, :] @ self.incoming[:, proprio_indices]).tocsc()
        p_to_m_counts = np.diff(p_to_m_w.indptr)
        self.assertTrue(np.all(p_to_m_counts > 0))

    def test_dac_lookup_tables_and_transfer_curves(self):
        for ax in AXES:
            info = self.config["axes"][ax]
            gain = float(info["hub_gain"])
            w = np.array([t["incoming_l2_weight"] for t in info["triggers"]], dtype=np.float64)
            lut = info["dac_lookup_table"]
            self.assertEqual(len(lut), 64)

            codes = [entry["code_int"] for entry in lut]
            self.assertEqual(sorted(codes), list(range(64)))

            vals = [entry["hub_value"] for entry in lut]
            self.assertEqual(vals, sorted(vals))

            for entry in lut:
                code = entry["code_int"]
                expected_bits = [(code >> k) & 1 for k in range(6)]
                self.assertEqual(entry["bits"], expected_bits)
                expected_drive = float(np.dot(w, expected_bits))
                expected_val = math.tanh(gain * expected_drive)
                self.assertAlmostEqual(entry["raw_drive"], expected_drive, places=6)
                self.assertAlmostEqual(entry["hub_value"], expected_val, places=6)
                if code == 0:
                    self.assertEqual(entry["raw_drive"], 0.0)
                    self.assertEqual(entry["hub_value"], 0.0)

            self.assertLessEqual(vals[0], -0.85)
            self.assertGreaterEqual(vals[-1], 0.85)

            kept = [vals[0]]
            for v in vals[1:]:
                if v - kept[-1] >= 0.03:
                    kept.append(v)
            self.assertGreaterEqual(len(kept), 15)

            in_band = [v for v in vals if -0.80 <= v <= 0.80]
            max_gap = float(np.diff([-0.80] + in_band + [0.80]).max())
            self.assertLessEqual(max_gap, 0.08)

            neg_near0 = max(v for v in vals if v < -1e-6)
            pos_near0 = min(v for v in vals if v > 1e-6)
            self.assertGreaterEqual(neg_near0, -0.08)
            self.assertLessEqual(pos_near0, 0.08)


if __name__ == "__main__":
    unittest.main()
