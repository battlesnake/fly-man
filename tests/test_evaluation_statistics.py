import unittest
from human_fly.evaluation_statistics import wilson, survival_curve


class EvidenceStatistics(unittest.TestCase):
    def test_small_sample_interval(self):
        lower, upper = wilson(6, 8)
        self.assertAlmostEqual(lower, .4092754303)
        self.assertAlmostEqual(upper, .9285207872)

    def test_events_precede_tied_censor(self):
        result = survival_curve([(1, True), (1, False), (2, True), (3, False)], 3)
        self.assertEqual([r['at_risk'] for r in result['curve']], [4, 2, 1])
        self.assertEqual([r['survival'] for r in result['curve']], [.75, .375, .375])
        self.assertEqual(result['restricted_mean_seconds'], 2.125)

    def test_all_survive(self):
        result = survival_curve([(6, False)]*8, 6)
        self.assertEqual(result['restricted_mean_seconds'], 6)
        self.assertEqual(result['events'], 0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):wilson(1, 0)
        with self.assertRaises(ValueError):survival_curve([(7, True)], 6)
