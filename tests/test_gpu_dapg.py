"""Unit tests for DenseCompiledGraph vs sparse ConnectomePolicy parity."""
import unittest
import numpy as np
from scipy import sparse
import torch

from human_fly.common_students import CommonStudent


class DenseGraphParityTests(unittest.TestCase):
    def test_dense_compiled_matches_sparse_forward_and_backward(self):
        rng = np.random.default_rng(123)
        n = 512
        rows = rng.integers(0, n, size=4000)
        cols = rng.integers(0, n, size=4000)
        vals = rng.standard_normal(4000).astype(np.float32) * 0.1
        mat = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        groups = [[i] for i in range(138)] + [[] for _ in range(0)]
        # Partition 700 muscles across 138 groups
        groups = [list(range(i, 700, 138)) for i in range(138)]
        mean = np.zeros(2289, dtype=np.float32)
        var = np.ones(2289, dtype=np.float32)

        s_sparse = CommonStudent('graph', groups, mean, var, seed=7, matrix=mat,
                                 graph_arithmetic='sparse', graph_inputs=64, graph_outputs=32)
        s_dense = CommonStudent('graph', groups, mean, var, seed=7, matrix=mat,
                                graph_arithmetic='dense', graph_inputs=64, graph_outputs=32)
        s_dense.load_state_dict(s_sparse.state_dict())

        x = torch.randn(8, 1, 2304)
        y_sp, _ = s_sparse.sequence(x)
        y_dn, _ = s_dense.sequence(x)
        torch.testing.assert_close(y_dn, y_sp, atol=1e-5, rtol=1e-5)

        y_sp.sum().backward()
        y_dn.sum().backward()
        for (k1, p1), (k2, p2) in zip(s_sparse.named_parameters(), s_dense.named_parameters()):
            self.assertEqual(k1, k2)
            torch.testing.assert_close(p2.grad, p1.grad, atol=1e-4, rtol=1e-4)

    def test_multi_chunk_actor_accumulation_backward(self):
        from scripts.ppo_finetune import pre_tanh
        rng = np.random.default_rng(99)
        n = 256
        mat = sparse.coo_matrix(
            (rng.standard_normal(1500).astype(np.float32) * 0.1,
             (rng.integers(0, n, 1500), rng.integers(0, n, 1500))),
            shape=(n, n),
        ).tocsr()
        groups = [list(range(i, 700, 138)) for i in range(138)]
        s = CommonStudent('graph', groups, np.zeros(2289, np.float32), np.ones(2289, np.float32),
                          seed=3, matrix=mat, graph_arithmetic='dense', graph_inputs=32, graph_outputs=16)
        log_std = torch.nn.Parameter(torch.full((138,), -1.7))
        opt = torch.optim.Adam(list(s.parameters()), lr=1e-5)
        obs = torch.randn(16, 2304)
        u = torch.randn(16, 138)
        old = torch.randn(16)
        nadv = torch.randn(16)
        std = log_std.detach().exp()
        for _ in range(2):
            opt.zero_grad()
            for s0 in (0, 8):
                m = pre_tanh(s, obs[s0:s0 + 8])
                lp = torch.distributions.Normal(m, std).log_prob(u[s0:s0 + 8]).sum(-1)
                loss = -(lp - old[s0:s0 + 8]).exp().mean() * 0.5
                loss.backward()
            opt.step()

    def test_gentle_gpu_pacer_and_circuit_breaker(self):
        import time
        from human_fly.gentle_gpu import GentleGpuPacer, WddmStallError
        pacer = GentleGpuPacer(None, None, enabled=True, pause_ms=2.0, substep_pause_ms=1.0,
                               slow_ms=5.0, abort_ms=15.0, max_abort_strikes=2, warmup_bursts=1)
        # Warmup burst #1: even a slow module load must not count as a WDDM strike
        pacer.mark_start()
        time.sleep(0.018)
        pacer.sync_and_yield(substep=True)
        self.assertEqual(pacer.strikes, 0)

        # Steady-state crisp burst #2
        pacer.mark_start()
        pacer.sync_and_yield(substep=True)
        st = pacer.stats()
        self.assertEqual(st['bursts'], 2)
        self.assertLess(st['gpu_duty'], 0.6)

        # Simulate two severe driver stalls >= 15 ms -> must trip WddmStallError on strike 2
        pacer.mark_start()
        time.sleep(0.018)
        pacer.sync_and_yield()
        self.assertEqual(pacer.strikes, 1)
        pacer.mark_start()
        time.sleep(0.018)
        with self.assertRaises(WddmStallError):
            pacer.sync_and_yield()


if __name__ == '__main__':
    unittest.main()
