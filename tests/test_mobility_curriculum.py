import copy
import unittest

import numpy as np

from human_fly.mobility_curriculum import (
    ACQUISITION_ROWS, DT, GOALS, HORIZON, MAX_ACCELERATION,
    exposure, make_program, reset_case, validate_program, velocity_at)


class MobilityCurriculumTests(unittest.TestCase):
    def test_balanced_starts_and_fitting_only_sources(self):
        cases = [reset_case(i) for i in range(13*4)]
        self.assertEqual(cases, [reset_case(i) for i in range(13*4)])
        for _, _, velocity in GOALS:
            self.assertEqual(sum(c['velocity'] == list(velocity) for c in cases), 4)
        for c in cases:
            self.assertTrue(10 <= c['seed'] < 40 and 50 <= c['index'] <= 300)
            self.assertIsNone(c['pulse'])

    def test_isolated_then_transition_phase(self):
        for i in range(13):
            first = make_program(i, ACQUISITION_ROWS-1)
            self.assertEqual(first['phase'], 'isolated')
            np.testing.assert_array_equal(velocity_at(first, 0), velocity_at(first, HORIZON))
            second = make_program(i, ACQUISITION_ROWS)
            self.assertEqual(second['phase'], 'transitions')
            self.assertGreater(len(second['segments']), 0)
            self.assertEqual(second['segments'][0]['start_tick'], 10)

    def test_command_ramps_bounded_and_exact_endpoints(self):
        for i in range(26):
            p = make_program(i, ACQUISITION_ROWS)
            velocities = np.array([velocity_at(p, t) for t in range(HORIZON+1)])
            self.assertLessEqual(float(np.linalg.norm(velocities, axis=1).max()), .750001)
            self.assertLessEqual(float(np.linalg.norm(np.diff(velocities, axis=0)/DT, axis=1).max()),
                                 MAX_ACCELERATION+2e-5)
            for s in p['segments']:
                np.testing.assert_array_equal(velocity_at(p, s['start_tick']), GOALS[s['source_goal']][2])
                np.testing.assert_array_equal(velocity_at(p, s['end_tick']), GOALS[s['destination_goal']][2])

    def test_snapshot_identity_and_stage_crossing(self):
        p = make_program(7, ACQUISITION_ROWS-1)
        validate_program(p)
        self.assertEqual(p['phase'], 'isolated')
        bad = copy.deepcopy(p)
        bad['start_learning_rows'] = ACQUISITION_ROWS
        with self.assertRaises(ValueError): validate_program(bad)
        for value in (-1, True, .5, HORIZON+1):
            with self.assertRaises(ValueError): velocity_at(p, value)

    def test_exposure_is_partitionable_and_does_not_call_ramps_skills(self):
        p = make_program(2, ACQUISITION_ROWS)
        whole = exposure(p, 0, HORIZON)
        a, b = exposure(p, 0, 103), exposure(p, 103, HORIZON)
        for k in ('ramp_intervals', 'completed_command_ramps'):
            self.assertEqual(whole[k], a[k]+b[k])
        early = exposure(p, 0, 9)
        self.assertEqual(early['ramp_intervals'], 0)
        self.assertEqual(early['completed_command_ramps'], 0)


if __name__ == '__main__': unittest.main()
