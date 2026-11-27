import unittest

import numpy as np
import torch

from scripts.eval_review_tracker import gate_step, select


def eval_tracker_gates(signals, starts, cfg):
    """Independent copy of eval_tracker.py's gate closure (:84-98, cleared per episode at :138)."""
    recent, out = [], []
    for x, start in zip(signals, starts):
        if start:
            recent.clear()
        g = float(np.clip((cfg['hi']-x)/(cfg['hi']-cfg['lo']), 0., 1.))
        recent.append(g)
        del recent[:-max(cfg['hold'], 1)]
        out.append(min(recent))
    return out


def trainer_gates(signals, starts, cfg):
    """Independent copy of gpu_tracker.py Env.obs/step/reset (:298-337) and the first tick (:359-361), one world."""
    hold = cfg['hold']
    hist = torch.ones(1, max(hold-1, 1))
    state = {}

    def obs(x):
        now = ((cfg['hi']-torch.tensor([x], dtype=torch.float32))/(cfg['hi']-cfg['lo'])).clamp(0., 1.)
        state['now'] = now
        return now if hold == 1 else torch.minimum(now, hist.min(1).values)
    out = []
    for t, (x, start) in enumerate(zip(signals, starts)):
        if t == 0:  # first_obs
            g = obs(x)
            if hold > 1:
                hist[:, -1] = state['now']
        elif start:  # step's obs, its push, then reset of this world, its obs and push
            obs(x)
            if hold > 1:
                hist.copy_(torch.cat((hist[:, 1:], state['now'][:, None]), 1))
            hist[:] = 1.
            g = obs(x)
            if hold > 1:
                hist[:, -1] = state['now']
        else:
            g = obs(x)
            if hold > 1:
                hist.copy_(torch.cat((hist[:, 1:], state['now'][:, None]), 1))
        out.append(float(g[0]))
    return out


def adapter_gates(signals, starts, cfg):
    """The adapter's use: history () at each new case (hidden None)."""
    history, out = (), []
    for x, start in zip(signals, starts):
        if start:
            history = ()
        g, history = gate_step(x, history, cfg)
        out.append(g)
    return out


class GateTest(unittest.TestCase):
    def test_matches_eval_tracker_and_trainer(self):
        rng = np.random.default_rng(0)
        for hold in (1, 2, 5, 100):
            cfg = dict(lo=.6, hi=1., hold=hold)
            signals = rng.uniform(0., 1.4, 3000).astype(np.float32).astype(float).tolist()
            starts = (rng.random(3000) < .01).tolist()
            starts[0] = True
            mine = adapter_gates(signals, starts, cfg)
            self.assertEqual(mine, eval_tracker_gates(signals, starts, cfg))
            np.testing.assert_allclose(mine, trainer_gates(signals, starts, cfg), atol=1e-6, rtol=0)

    def test_first_tick_and_window(self):
        cfg = dict(lo=.6, hi=1., hold=3)
        g, h = gate_step(1.2, (), cfg)  # first tick of a case: its own value, and it enters the history
        self.assertEqual((g, h), (0., (0.,)))
        g, h = gate_step(.5, h, cfg)
        self.assertEqual(g, 0.)
        g, h = gate_step(.5, h, cfg)
        self.assertEqual(g, 0.)  # window of 3 includes the first tick
        g, h = gate_step(.8, h, cfg)
        self.assertAlmostEqual(g, .5, places=12)  # the first tick has left the window
        self.assertEqual(len(h), 3)
        g, _ = gate_step(.5, (), cfg)  # reset: history starts empty again
        self.assertEqual(g, 1.)


class SelectTest(unittest.TestCase):
    def test_selection(self):
        matrix = [dict(id=f'{c}-{k:03d}', pair=k, condition=c) for c in ('calm', 'back') for k in range(30)]
        self.assertEqual(len(select(matrix, 'calm,back')), 60)
        self.assertEqual([c['id'] for c in select(matrix, 'back', pairs='0-2,25')], ['back-000', 'back-001', 'back-002', 'back-025'])
        self.assertEqual({c['pair'] % 10 for c in select(matrix, 'calm', split='heldout')}, set(range(2, 10)))
        self.assertEqual({c['pair'] % 10 for c in select(matrix, 'calm', split='selection')}, {0, 1})
        self.assertEqual([c['id'] for c in select(matrix, 'calm,back', limit=1)], ['calm-000', 'back-000'])
        self.assertEqual([c['id'] for c in select(matrix, 'back', case_ids='back-007')], ['back-007'])
        with self.assertRaises(ValueError):
            select(matrix, 'calm', case_ids='back-007')


class ResolveTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.dir = tempfile.TemporaryDirectory(dir='/home/mark/tmp')
        self.addCleanup(self.dir.cleanup)

    def save(self, name, **kw):
        path = f'{self.dir.name}/{name}.pt'
        torch.save(dict(init='artifacts/claude/bc/graph-bal2x/checkpoint.pt', ref_mode='error', obs_clamp=10., **kw), path)
        return path

    def test_gate_source_and_obs_clamp(self):
        from scripts.eval_review_tracker import resolve
        gate = dict(lo=.6, hi=1., hold=100)
        k, l = self.save('k'), self.save('l', vel_gate=gate)
        self.assertIsNone(resolve(k)[3])
        self.assertTrue(resolve(k)[4].startswith('UNGATED'))
        self.assertEqual(resolve(k, vel_gate='0.6,1.0,100')[3], gate)
        self.assertIn('the save has none', resolve(k, vel_gate='0.6,1.0,100')[4])
        self.assertEqual(resolve(l)[3:], (gate, 'the save\'s vel_gate'))
        self.assertTrue(resolve(l, no_saved_gate=True)[4].startswith('UNGATED'))
        self.assertIn('replaces', resolve(l, vel_gate='0.5,1.0,10', no_saved_gate=True)[4])
        with self.assertRaises(ValueError):
            resolve(l, vel_gate='0.5,1.0,10')
        self.assertEqual(resolve(k, obs_clamp=10.)[1], 10.)
        with self.assertRaises(ValueError):
            resolve(k, obs_clamp=5.)
        self.assertEqual(resolve('zero')[1], 10.)
        self.assertEqual(resolve('zero', obs_clamp=5.)[1], 5.)


if __name__ == '__main__':
    unittest.main()
