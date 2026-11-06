import unittest
import numpy as np
from human_fly.task_replay_boundaries import classify


class TaskReplayBoundariesTest(unittest.TestCase):
    def test_horizon_omits_missing_successor_without_false_terminal(self):
        r = classify(np.arange(6)*.02, 5, np.zeros(5, bool))
        self.assertEqual(r['candidate_indices'], [0, 1, 2, 3])
        self.assertEqual(r['terminal'], [False]*4)
        self.assertEqual(r['bootstrap'], [True]*4)
        self.assertEqual(r['reason_by_decision'][-1], 'missing-next-input')

    def test_actual_fall_keeps_terminal_transition_and_excludes_full_tail(self):
        r = classify(np.arange(8)*.02, 7, np.array([False]*3+[True]*4), first_fall=.06)
        self.assertEqual(r['candidate_indices'], [0, 1, 2])
        self.assertEqual(r['terminal'], [False, False, True])
        self.assertEqual(r['bootstrap'], [True, True, False])
        self.assertEqual(r['reason_by_decision'][3:], ['post-fall-tail']*4)

    def test_final_fall_does_not_fabricate_next_observation(self):
        r = classify(np.arange(6)*.02, 5, np.zeros(5, bool), first_fall=.1)
        self.assertEqual(r['candidate_indices'], [0, 1, 2, 3])
        self.assertNotIn(True, r['terminal'])
        self.assertEqual(r['reason_by_decision'][-1], 'missing-next-input')

    def test_chart_hold_before_fall_is_not_ordinary_action(self):
        with self.assertRaisesRegex(ValueError, 'Held commands'):
            classify(np.arange(6)*.02, 5, np.array([False, True, False, False, False]), first_fall=.06)

    def test_interrupted_and_invalid_are_not_normal_censoring(self):
        for kwargs in (dict(complete=False), dict(invalid={'clock_reset': True})):
            with self.assertRaisesRegex(ValueError, 'separate audit'):
                classify(np.arange(6)*.02, 5, np.zeros(5, bool), **kwargs)

    def test_malformed_timing_and_fall_identity_refused(self):
        for times in ([0, .02, .04, .03, .08, .1], [0, .02, .04, .06, .08, np.nan]):
            with self.assertRaises(ValueError): classify(times, 5, np.zeros(5, bool))
        for fall in (-.02, 0., .051, .12, np.nan):
            with self.assertRaises(ValueError):
                classify(np.arange(6)*.02, 5, np.zeros(5, bool), first_fall=fall)
        with self.assertRaises(ValueError): classify(np.arange(5)*.02, 5, np.zeros(5, bool))


if __name__ == '__main__':
    unittest.main()
