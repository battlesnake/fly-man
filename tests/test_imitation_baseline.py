import unittest
import numpy as np
import torch
from human_fly.imitation_baseline import evaluate
from human_fly.common_fit import SequenceWindows


class FakeActor(torch.nn.Module):
    kind = 'mlp'
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.zeros(()))
        self.register_buffer('group_index', torch.arange(700) % 138)
    def sequence(self, x):
        return self.value.expand(x.shape[0], x.shape[1], 700), None


class BaselineTests(unittest.TestCase):
    def test_complete_weighted_pass_and_rng_preservation(self):
        raw = np.zeros((7, 2304), np.float32)
        target = np.ones((7, 138), np.float32)
        rows = [dict(offset=0, rows=3, source_sha256='a', stratum='calm'),
                dict(offset=3, rows=4, source_sha256='b', stratum='wind')]
        actor = FakeActor()
        before = torch.get_rng_state().clone()
        a = evaluate(actor, raw, target, rows, chunk=2)
        b = evaluate(actor, raw, target, rows, chunk=5)
        self.assertEqual(a['rows'], 7)
        self.assertEqual(a['metrics']['source:a']['rows'], 3)
        self.assertAlmostEqual(a['metrics']['all']['action_mse'], 1., places=6)
        expected = (torch.sigmoid(torch.tensor(-2.5))-torch.sigmoid(torch.tensor(2.5))).square().item()
        self.assertAlmostEqual(a['metrics']['all']['excitation_mse'], expected, places=6)
        # Re-grouping float64 sums may differ at machine roundoff; frame counts
        # are exact, while losses must agree to 1e-14, not bitwise across chunks.
        self.assertEqual(a['metrics'].keys(), b['metrics'].keys())
        for key in a['metrics']:
            self.assertEqual(a['metrics'][key]['rows'], b['metrics'][key]['rows'])
            for field in ('action_mse', 'excitation_mse', 'loss'):
                np.testing.assert_allclose(a['metrics'][key][field], b['metrics'][key][field], rtol=1e-14, atol=1e-14)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(actor.training)
        self.assertIsNone(actor.value.grad)

    def test_sampler_has_only_supplied_train_episodes(self):
        train = [(np.ones((3,2304),np.float32), np.ones((3,138),np.float32))]
        bank = SequenceWindows(train, 'training-partition-only', context=0, targets=2)
        generator = torch.Generator().manual_seed(81)
        x, y, mask, selected = bank.sample(generator, 30)
        self.assertTrue(all(ep == 0 for ep, *_ in selected))
        self.assertTrue(torch.all(x[mask] == 1))
        self.assertTrue(torch.all(y[mask] == 1))

    def test_nonfinite_and_recurrent_refuse(self):
        raw = np.zeros((1,2304),np.float32)
        y = np.full((1,138),np.nan,np.float32)
        rows = [dict(offset=0,rows=1,source_sha256='a',stratum='calm')]
        actor = FakeActor()
        with self.assertRaises(ValueError): evaluate(actor,raw,y,rows)
        actor.kind = 'gru'
        with self.assertRaises(ValueError): evaluate(actor,raw,np.zeros_like(y),rows)


if __name__ == '__main__': unittest.main()
