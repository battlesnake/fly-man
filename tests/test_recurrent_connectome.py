import copy
import unittest

import numpy as np
from scipy import sparse
import torch

from human_fly.recurrent_connectome import RecurrentConnectome, RecurrentActorCritic, squash_score
from human_fly.recurrent_ppo import SequencePPO, SETTINGS, advantages, clipped_surrogate


def chain(loop=False):
    m = np.zeros((8, 8), np.float32)
    for i in range(1, 8): m[i, i-1] = 1
    if loop: m[2, 6] = .5
    return sparse.csr_matrix(m)


def core(dense=False, loop=True):
    return RecurrentConnectome(chain(loop), 3, input_nodes=[0], output_nodes=[6, 7], dense_test=dense)


def actor():
    # Synthetic mapping still exercises all138 independent groups/700 actuators.
    groups = [list(range(i, 700, 138)) for i in range(138)]
    return RecurrentActorCritic(chain(True), groups, np.zeros(2289), np.ones(2289),
                               input_nodes=[0], output_nodes=[6, 7])


def settings():
    return dict(SETTINGS, rollout=8, window=4, burnin=2, epochs=2)


def populate(learner, seed=15):
    rng = torch.Generator().manual_seed(seed)
    h = learner.model.core.initial_state()
    with torch.no_grad():
        for i in range(8):
            x = torch.randn((1, 2304), generator=rng)*.1
            old = h.clone()
            sample = learner.model.sample(x, h, rng, torch.tensor([i in (0, 5)]))
            h = sample['hidden']
            learner.append(raw=x[0], hidden=old[0], reset=i in (0, 5),
                pre_tanh=sample['pre_tanh'][0], log_prob=sample['log_prob'][0],
                value=sample['value'][0], reward=.1*i, next_value=.03,
                terminated=i == 4, truncated=False)


class RecurrentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_long_chain_delayed_gradient_and_reset(self):
        c = core(loop=False)
        with torch.no_grad():
            c.encoder.bias.zero_(); c.encoder.weight.fill_(.2)
            c.raw_tau.fill_(-20.)  # Near20ms for visible synthetic impulse.
        x = torch.zeros((8, 1, 3), requires_grad=True)
        x.data[0] = 1
        reset = torch.zeros((8, 1), dtype=torch.bool)
        y, h = c.sequence(x, c.initial_state(), reset)
        self.assertEqual(float(y[:3].abs().max()), 0.)  # Six-edge chain needs >2 microsteps.
        self.assertGreater(float(y[4:].abs().max()), 0.)
        y[-1].sum().backward()
        self.assertGreater(float(x.grad[0].abs().sum()), 0.)
        reset[2] = True
        y, _ = c.sequence(x.detach(), c.initial_state(), reset)
        self.assertEqual(float(y.abs().max()), 0.)
        self.assertLessEqual(float(h.abs().max()), 1.)

    def test_loopback_changes_later_state(self):
        a, b = core(loop=False), core(loop=True)
        b.load_state_dict(a.state_dict())
        with torch.no_grad():
            for c in (a, b):
                c.encoder.bias.zero_(); c.encoder.weight.fill_(.2); c.raw_tau.fill_(-20.)
        x = torch.zeros((15, 1, 3)); x[0] = 1
        reset = torch.zeros((15, 1), dtype=torch.bool)
        ya, _ = a.sequence(x, a.initial_state(), reset)
        yb, _ = b.sequence(x, b.initial_state(), reset)
        self.assertGreater(float((ya[-1]-yb[-1]).abs().max()), 1e-8)

    def test_sparse_dense_outputs_and_all_gradients(self):
        a, b = core(), core(dense=True)
        b.load_state_dict(a.state_dict())
        x = torch.linspace(-1, 1, 36).reshape(12, 1, 3)
        reset = torch.zeros((12, 1), dtype=torch.bool); reset[7] = True
        ya, ha = a.sequence(x, a.initial_state(), reset)
        yb, hb = b.sequence(x, b.initial_state(), reset)
        torch.testing.assert_close(ya, yb, rtol=1e-6, atol=1e-8)
        torch.testing.assert_close(ha, hb, rtol=1e-6, atol=1e-8)
        (ya.square().sum()+ha.sum()).backward()
        (yb.square().sum()+hb.sum()).backward()
        for (_, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
            torch.testing.assert_close(pa.grad, pb.grad, rtol=2e-5, atol=1e-7)

    def test_step_sequence_and_disk_state(self):
        c = core()
        x = torch.arange(24).float().reshape(8, 1, 3)/20
        r = torch.zeros((8, 1), dtype=torch.bool)
        y, h = c.sequence(x, c.initial_state(), r)
        first, saved = c.sequence(x[:4], c.initial_state(), r[:4])
        last, restored = c.sequence(x[4:], saved.detach().clone(), r[4:])
        torch.testing.assert_close(y, torch.cat([first, last]), rtol=0, atol=0)
        torch.testing.assert_close(h, restored, rtol=0, atol=0)
        with self.assertRaises(ValueError): c.step(x[0], torch.zeros(1, 7))
        with self.assertRaises(ValueError): c.step(x[0], torch.full((1, 8), float('nan')))

    def test_squashed_score_and_clipped_objective(self):
        mean, logstd = torch.tensor([[.1, -.2]]), torch.tensor([[-1., -.5]])
        pre = torch.tensor([[.3, -.4]])
        expected = (torch.distributions.Normal(mean, logstd.exp()).log_prob(pre) - torch.log(1-pre.tanh().square())).sum(-1)
        torch.testing.assert_close(squash_score(mean, logstd, pre), expected)
        loss, _ = clipped_surrogate(torch.tensor([2., .5]).log(), torch.zeros(2), torch.tensor([1., -1.]), .2)
        self.assertAlmostEqual(float(loss), -.2, places=6)

    def test_terminal_truncation_and_rollout_bootstrap(self):
        r, v, nv = torch.ones(4), torch.zeros(4), torch.tensor([2., 9., 3., 4.])
        a, _ = advantages(r, v, nv, torch.tensor([False, True, False, False]),
                          torch.tensor([False, False, True, False]), gamma=.5, lam=1.)
        torch.testing.assert_close(a, torch.tensor([2.5, 1., 2.5, 3.]))

    def test_partial_optimizer_rng_and_model_restore(self):
        a = SequencePPO(actor(), settings=settings())
        populate(a)
        a.update_one()
        saved = a.snapshot()
        b = SequencePPO(actor(), settings=settings())
        b.restore(saved)
        self.assertEqual(a.update_one(), b.update_one())
        for k, v in a.model.state_dict().items():
            torch.testing.assert_close(v, b.model.state_dict()[k], rtol=0, atol=0)
        while a.pending:
            self.assertEqual(a.update_one(), b.update_one())
        self.assertEqual(a.updates, 4); self.assertEqual(a.rollouts, 1)
        bad = copy.deepcopy(saved); bad['config']['core']['source_wiring'] = 'changed'
        with self.assertRaises(ValueError): b.restore(bad)
        bad = copy.deepcopy(saved); bad['cursor'] += 1
        with self.assertRaises(ValueError): b.restore(bad)

    def test_partial_collection_and_episode_masks(self):
        a = SequencePPO(actor(), settings=settings()); populate(a)
        a.rows = a.rows[:3]
        b = SequencePPO(actor(), settings=settings()); b.restore(a.snapshot())
        for x, y in zip(a.rows, b.rows):
            for k in x:
                if torch.is_tensor(x[k]): torch.testing.assert_close(x[k], y[k], rtol=0, atol=0)
                else: self.assertEqual(x[k], y[k])
        self.assertFalse(b.pending)


if __name__ == '__main__': unittest.main()
