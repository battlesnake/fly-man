import unittest
import numpy as np
from human_fly.balance_primitives import (SHAPE, JOINTS, offset, apply_offset, landings, evaluate, PrimitiveCEM)


class PrimitiveTests(unittest.TestCase):
    def test_zero_and_support_boundaries(self):
        rng = np.random.default_rng(1)
        teacher = rng.uniform(-1, 1, 700).astype(np.float32)
        mapping = np.arange(700) % 138
        basis = rng.normal(size=(138, len(JOINTS)))
        for time in (0., .3, .9, 1.6, 3.):
            np.testing.assert_array_equal(apply_offset(teacher, offset(np.zeros(SHAPE), basis, time), mapping), teacher)
        for time in (-1., 0., 1.6, 5.):
            self.assertFalse(offset(np.full(SHAPE, .18), basis, time).any())
        delta = offset(np.full(SHAPE, .18), basis, .75)
        self.assertLessEqual(np.abs(delta).max(), .22)
        self.assertLessEqual(np.abs(apply_offset(teacher, delta, mapping)).max(), 1.)

    def test_loaded_reach_or_drag_is_not_a_step(self):
        n = 30
        values = dict(time=np.arange(n+1)*.02, foot_load=np.full((n, 2), 100.),
            toe_heel_clearance=np.zeros((n+1, 2, 2)), foot_positions=np.zeros((n+1, 2, 3)), com=np.zeros((n+1, 3)))
        self.assertEqual(landings(values, 0), [])
        values['foot_load'][4:12, 0] = 0.
        self.assertEqual(landings(values, 0), [])  # Unloaded dragging fails.
        values['toe_heel_clearance'][5:13, 0] = .03
        events = landings(values, 0)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]['confirmed_time']-events[0]['time'], .08)
        values['foot_load'][14:, 0] = 0.
        self.assertEqual(landings(values, 0), [])  # Two loaded ticks cannot confirm.

    def test_task_success_needs_stable_tail(self):
        baseline = dict(active_vx=1., final_com_y=0., landings=[[dict(lateral_support=0.)], []])
        m = dict(stable_tail=True, active_vx=.65, final_com_y=.08, landings=[[dict(lateral_support=.08)], []])
        for task in ('lateral', 'brake'):
            self.assertTrue(evaluate(task, m, baseline, 0)['passed'])
            bad = dict(m, stable_tail=False)
            self.assertFalse(evaluate(task, bad, baseline, 0)['passed'])
            self.assertLess(evaluate(task, bad, baseline, 0)['score'], evaluate(task, m, baseline, 0)['score'])

    def test_search_is_reproducible_and_bounded(self):
        a, b = PrimitiveCEM(7), PrimitiveCEM(7)
        for _ in range(3):
            x, y = a.propose(), b.propose()
            np.testing.assert_array_equal(x, y)
            self.assertLessEqual(np.abs(x).max(), .18)
            a.update(x, np.arange(12)); b.update(y, np.arange(12))
