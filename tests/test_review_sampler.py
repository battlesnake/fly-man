import math
import unittest

import numpy as np

from human_fly import common_evaluation as ce
from scripts.review_sampler import CONDITIONS, DEFAULT_MIX, Tripwire, episode, parse_mix, pulses, training_case


class ReviewRules(unittest.TestCase):
    def test_pulses_reproduce_every_v1_case(self):
        for case in ce.cases():
            got = pulses(case['condition'], np.random.default_rng(case['rng_seed']), case['pair'] % 2)
            self.assertEqual(got, case['pulses'], case['id'])

    def test_training_schedules_follow_the_review_rules(self):
        rng = np.random.default_rng(5)
        for condition in CONDITIONS:
            for _ in range(20):
                case = training_case(rng, condition)
                self.assertTrue(10**9 <= case['rng_seed'] < 2*10**9)
                force, bodies = ce.schedule(case)
                self.assertEqual(force.shape, (ce.HORIZON+ce.FALL_TAIL, 3))
                if condition == 'calm':
                    self.assertFalse(force.any())
                elif condition == 'wind':
                    live = np.flatnonzero(np.abs(force).sum(1))
                    self.assertGreaterEqual(live.min(), 25); self.assertLessEqual(live.max(), 1399)
                    self.assertLessEqual(np.abs(force).max(), 15.)
                    self.assertFalse(force[:, 2].any())
                elif condition == 'back':
                    (p,) = case['pulses']
                    self.assertTrue(100 <= p['start_tick'] <= 150 and 30 <= p['duration_ticks'] <= 60)
                    self.assertTrue(30 <= p['force'][0] <= 90 and p['body'] == 'thoracic1')
                elif condition == 'lateral':
                    (p,) = case['pulses']
                    self.assertTrue(5 <= p['duration_ticks'] <= 10 and 20 <= abs(p['force'][1]) <= 140)
                else:
                    self.assertEqual(len(case['pulses']), 5)

    def test_lateral_direction_is_random(self):
        rng = np.random.default_rng(1)
        signs = {np.sign(training_case(rng, 'lateral')['pulses'][0]['force'][1]) for _ in range(40)}
        self.assertEqual(signs, {-1., 1.})

    def test_mix_and_stagger(self):
        p = parse_mix(DEFAULT_MIX)
        np.testing.assert_allclose(p, [.2, .3, .25, .2, .05])
        np.testing.assert_allclose(parse_mix('back:1'), [0, 0, 0, 1, 0])
        for bad in ('back', 'push:1', 'calm:-1,wind:2', 'calm:0'):
            with self.assertRaises(ValueError):
                parse_mix(bad)
        full = episode(np.random.default_rng(3), parse_mix('wind:1'))
        shifted = episode(np.random.default_rng(3), parse_mix('wind:1'), offset=400)
        self.assertEqual(full[0], 'wind')
        np.testing.assert_array_equal(shifted[1][:len(full[1])-400], full[1][400:])
        self.assertFalse(shifted[1][-400:].any())
        self.assertEqual(len(shifted[2]), len(full[2]))


class TripwireWindows(unittest.TestCase):
    def test_ratio_uses_each_full_window(self):
        t = Tripwire(.05, .5, 10)
        t.add(dict(calm=(4, 0), wind=(6, 2)))
        self.assertEqual(t.rate()[0], None)
        t.add(dict(wind=(5, 4)))
        ratio, detail = t.rate()
        self.assertAlmostEqual(ratio, (6/11)/.5)  # wind window full, calm not yet
        self.assertEqual(detail['calm'], dict(rate=None, episodes=4, z=None))
        t.add(dict(calm=(6, 1)))
        ratio, detail = t.rate()
        self.assertAlmostEqual(ratio, max((1/10)/.05, (6/11)/.5))
        self.assertEqual(detail['calm'], dict(rate=.1, episodes=10, z=round((1-.5)/math.sqrt(10*.05*.95), 2)))

    def test_window_rolls(self):
        t = Tripwire(.05, .5, 4)
        t.add(dict(wind=(4, 4)))
        t.add(dict(wind=(4, 0)))
        self.assertEqual(t.window('wind'), (0, 4))

    def test_trips_only_beyond_z_standard_deviations(self):
        # 100 calm episodes at limit 0.15: sd 3.57 episodes, so z 2.5 trips above 15 + 8.9 falls
        for fell, tripped in ((15, False), (20, False), (23, False), (24, True), (40, True)):
            t = Tripwire(.15, .6, 100, z=2.5)
            t.add(dict(calm=(100, fell), wind=(100, 50)))
            self.assertEqual(t.tripped(), tripped, fell)
        t = Tripwire(.15, .6, 100, z=0.)  # z 0: the plain rate > limit rule
        t.add(dict(calm=(100, 16)))
        self.assertTrue(t.tripped())
        t = Tripwire(.15, .6, 100)
        t.add(dict(calm=(99, 99)))  # window not full yet: no decision
        self.assertFalse(t.tripped())


if __name__ == '__main__':
    unittest.main()
