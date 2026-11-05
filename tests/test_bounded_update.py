import copy
import unittest

import torch
from human_fly.bounded_update import bounded_optimizer_step, fixed_gaussian_kl


class BoundedUpdateTests(unittest.TestCase):
    def test_retries_bound_large_step_and_preserve_one_adam_update(self):
        p = torch.nn.Parameter(torch.zeros(2, 4)); optimizer = torch.optim.Adam([p], lr=1.)
        p.grad = torch.ones_like(p)
        result = bounded_optimizer_step([p], optimizer, lambda: fixed_gaussian_kl(torch.zeros_like(p), p, .1))
        self.assertTrue(result['accepted']); self.assertGreater(result['attempts'], 1)
        self.assertLessEqual(result['distance'], .02)
        self.assertEqual(optimizer.state[p]['step'], 1)
        self.assertEqual(optimizer.param_groups[0]['lr'], 1.)
        # No accumulated moments from rejected proposals.
        torch.testing.assert_close(optimizer.state[p]['exp_avg'], torch.full_like(p, .1))

    def test_full_rejection_restores_existing_moments_and_parameters(self):
        p = torch.nn.Parameter(torch.ones(2)); optimizer = torch.optim.Adam([p], lr=.1)
        p.grad = torch.ones_like(p); optimizer.step()
        before = p.detach().clone(); old = copy.deepcopy(optimizer.state[p])
        result = bounded_optimizer_step([p], optimizer, lambda: float('inf'), attempts=3)
        self.assertFalse(result['accepted']); torch.testing.assert_close(p, before, rtol=0, atol=0)
        for name in old: torch.testing.assert_close(optimizer.state[p][name], old[name], rtol=0, atol=0)

    def test_exception_rolls_back_new_optimizer_state(self):
        p = torch.nn.Parameter(torch.ones(2)); optimizer = torch.optim.Adam([p], lr=.1)
        p.grad = torch.ones_like(p)
        def fail(): raise RuntimeError('probe failed')
        with self.assertRaises(RuntimeError): bounded_optimizer_step([p], optimizer, fail)
        torch.testing.assert_close(p, torch.ones_like(p), rtol=0, atol=0)
        self.assertEqual(len(optimizer.state), 0)


if __name__ == '__main__': unittest.main()
