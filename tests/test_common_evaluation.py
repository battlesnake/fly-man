import copy
import unittest
import numpy as np
from human_fly.common_evaluation import cases, schedule, should_continue, failure_outcome, clustered_summary


class CommonEvaluationTest(unittest.TestCase):
    def test_pairing_and_no_fitting_sources(self):
        matrix = cases()
        self.assertEqual(len(matrix), 500)
        self.assertEqual(matrix, cases())
        initial = [(r['source_seed'], r['source_index']) for r in matrix[:100]]
        self.assertEqual(len(set(initial)), 100)
        self.assertEqual({s for s, _ in initial}, set(range(40, 50)))
        for offset in range(0, 500, 100):
            self.assertEqual([(r['source_seed'], r['source_index']) for r in matrix[offset:offset+100]], initial)

    def test_force_edges_impulse_and_tail(self):
        for case in cases():
            force, bodies = schedule(case)
            self.assertEqual(force.shape, (1575, 3))
            self.assertTrue(np.all(force[1500:] == 0))
            self.assertTrue(np.all(force[:, 2] == 0))
            for pulse in case['pulses']:
                start, end = pulse['start_tick'], pulse['start_tick']+pulse['duration_ticks']
                np.testing.assert_allclose(force[start:end].sum(0)*.02, np.asarray(pulse['force'])*(end-start)*.02, rtol=1e-12)
                self.assertTrue(all(b == pulse['body'] for b in bodies[start:end]))
                self.assertTrue(np.all(force[start-1] == 0) and np.all(force[end] == 0))

    def test_full_fall_tail_even_at_horizon(self):
        self.assertFalse(should_continue(1500, None))
        self.assertTrue(should_continue(1573, 1499))
        self.assertFalse(should_continue(1574, 1499))
        self.assertTrue(should_continue(101, 27))
        self.assertFalse(should_continue(102, 27))

    def test_invalid_is_event_and_incomplete_is_not_censor(self):
        self.assertEqual(failure_outcome(8., 9., 9.)['time'], 8.)
        self.assertEqual(failure_outcome(None, 1., 1.)['reason'], 'invalid')
        self.assertFalse(failure_outcome(None, None, 30.)['event'])
        with self.assertRaises(ValueError): failure_outcome(None, None, 10.)

    def test_clustered_paired_difference(self):
        rows = [dict(case=c, outcome=failure_outcome(None, None, 30.), first_failure_time=None,
                     invalid=None, forward_progress_m=float(c['source_seed']), mean_com_velocity_error_m_s=1.)
                for c in cases()[:100]]
        other = copy.deepcopy(rows)
        for r in other: r['forward_progress_m'] -= 2.
        result = clustered_summary(rows, reference=other)
        self.assertEqual(result['estimates']['forward_progress_m'], {'mean': 2., 'cluster_percentile_95': [2., 2.]})
        self.assertEqual(result['source_clusters'], 10)
        self.assertEqual(clustered_summary(rows)['survival']['restricted_mean_seconds'], 30.)
        other[0]['case']['source_index'] += 1
        with self.assertRaises(ValueError): clustered_summary(rows, reference=other)


if __name__ == '__main__': unittest.main()
