"""Unit tests for causal_delta_v1 temporal proprioception inside the FlyWire connectome."""
import json
from pathlib import Path
import unittest

import numpy as np
from scipy import sparse
import torch

from human_fly.common_students import (
    CommonStudent,
    TEMPORAL_DIM,
    TEMPORAL_MEM_DIM,
    causal_delta_episode_np,
    causal_delta_from_memory,
    causal_delta_step,
)
from human_fly.connectome import PROCESSED


class TemporalConnectomeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix = sparse.load_npz(PROCESSED / 'incoming_l2.npz')
        cls.groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        rng = np.random.default_rng(123)
        cls.mean = rng.standard_normal(2289).astype(np.float32) * 0.1
        cls.var = np.ones(2289, dtype=np.float32)

    def test_zero_init_exact_equivalence_to_stateless_graph(self):
        stateless = CommonStudent('graph', self.groups, self.mean, self.var, seed=42, matrix=self.matrix)
        temporal = CommonStudent(
            'graph', self.groups, self.mean, self.var, seed=42, matrix=self.matrix, temporal_mode='causal_delta_v1'
        )
        temporal.load_state_dict(stateless.state_dict(), strict=False)
        stateless.eval()
        temporal.eval()

        rng = torch.Generator().manual_seed(7)
        seq = torch.randn((4, 12, 2304), generator=rng)
        with torch.no_grad():
            y_stateless, _ = stateless.sequence(seq)
            y_temporal, final_mem = temporal.sequence(seq)
            self.assertEqual(final_mem.shape, (4, TEMPORAL_MEM_DIM))
            self.assertTrue(torch.equal(y_stateless, y_temporal))

            # Step-by-step with selective world resets
            mem = None
            for t in range(12):
                rst = (torch.tensor([False, True, False, True]) if t == 5 else None)
                a0, _ = stateless.step(seq[:, t])
                a1, mem = temporal.step(seq[:, t], mem, reset=rst)
                self.assertTrue(torch.equal(a0, a1))

    def test_nonzero_temporal_encoder_reset_and_dense_sparse_parity(self):
        sparse_m = CommonStudent(
            'graph', self.groups, self.mean, self.var, seed=99,
            matrix=self.matrix, graph_arithmetic='sparse', temporal_mode='causal_delta_v1',
        )
        dense_m = CommonStudent(
            'graph', self.groups, self.mean, self.var, seed=99,
            matrix=self.matrix, graph_arithmetic='dense', temporal_mode='causal_delta_v1',
        )
        with torch.no_grad():
            w = torch.randn_like(sparse_m.core.temporal_encoder.weight) * 0.05
            sparse_m.core.temporal_encoder.weight.copy_(w)
            dense_m.load_state_dict(sparse_m.state_dict(), strict=False)

        x0 = torch.zeros((2, 2304))
        x1 = torch.zeros((2, 2304))
        x1[0, 86] = 1.2  # 20 ms forward velocity jump on world 0!
        x1[1, 86] = 1.2  # same jump on world 1, EXCEPT we simulate finish_step zeroing world 1's memory!

        a0_s, mem = sparse_m.step(x0)
        # Simulate batched_transition.finish_step resetting world 1 (carry[1] = 0)
        mem_reset = mem.clone()
        mem_reset[1] = 0.0

        a1_s, _ = sparse_m.step(x1, mem_reset)
        a1_fresh, _ = sparse_m.step(x1, None)

        # World 1 (whose memory was zeroed) must act identically to a fresh episode at x1 (zero delta),
        # while World 0 (continuing episode) responds to the 20 ms velocity jump!
        self.assertTrue(torch.allclose(a1_s[1], a1_fresh[1], atol=1e-6))
        self.assertGreater(float((a1_s[0] - a1_s[1]).abs().max()), 1e-3)

        # Check dense vs sparse forward + backward parity
        d_feat = causal_delta_from_memory(sparse_m.normalize(x1), mem_reset)
        out_s, _ = sparse_m.sequence(x1[:, None], temporal=d_feat)
        out_d, _ = dense_m.sequence(x1[:, None], temporal=d_feat)
        self.assertLess(float((out_s - out_d).abs().max()), 1e-5)

        loss_s = out_s.square().mean()
        loss_d = out_d.square().mean()
        loss_s.backward()
        loss_d.backward()
        grad_diff = (sparse_m.core.temporal_encoder.weight.grad - dense_m.core.temporal_encoder.weight.grad).abs().max()
        self.assertLess(float(grad_diff), 1e-5)

    def test_numpy_episode_helper_matches_torch_step(self):
        rng = np.random.default_rng(314)
        ep = np.zeros((20, 2304), dtype=np.float32)
        # Smooth random walk so it doesn't trigger the >3.5 clip-seam detector
        steps = rng.standard_normal((20, 2289)).astype(np.float32) * 0.15
        ep[:, :2289] = np.clip(np.cumsum(steps, axis=0), -10.0, 10.0)

        np_dfeat = causal_delta_episode_np(ep)
        self.assertEqual(np_dfeat.shape, (20, TEMPORAL_DIM))

        mem = None
        for t in range(20):
            xt = torch.from_numpy(ep[t:t + 1])
            df_t, mem = causal_delta_step(xt, mem)
            np.testing.assert_allclose(np_dfeat[t].astype(np.float32), df_t[0].numpy(), atol=1e-2)


if __name__ == '__main__':
    unittest.main()
