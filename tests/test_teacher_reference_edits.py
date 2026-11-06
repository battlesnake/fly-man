import unittest
from types import SimpleNamespace

import numpy as np

from human_fly.free_teacher import reference_fields
from human_fly.teacher_reference_edits import SpeedTransition, edited_reference_fields


class Trajectory:
    def query_batch(self, times, index):
        self.times = times.copy()
        poses = np.repeat(times[:, None], 85, axis=1) + index
        positions = np.stack([np.zeros((len(times), 3)),
                              np.repeat(times[:, None], 3, axis=1)], axis=1)
        return poses, positions, np.zeros_like(poses)


class ReferenceEditTests(unittest.TestCase):
    def test_zero_edit_is_exact_and_uses_original_query(self):
        base = SimpleNamespace(dt=.02, trajectory=Trajectory(), key_body_ids=[1], pelvis_id=0)
        for time in (.0, .734, 1e5):
            expected = reference_fields(base, time, .123, 2)
            expected_times = base.trajectory.times.copy()
            actual = edited_reference_fields(base, time, .123, 2, .0, SpeedTransition())
            np.testing.assert_array_equal(base.trajectory.times, expected_times)
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a, b)

    def test_speed_and_persistent_phase_lag(self):
        plan = SpeedTransition(rate=.6)
        times = np.linspace(-.1, 3., 10001)
        warped = times + plan.time_offset(times)
        derivative = np.diff(warped)/np.diff(times)
        self.assertGreaterEqual(derivative.min(), .6-1e-10)
        self.assertLessEqual(derivative.max(), 1.+1e-10)
        self.assertEqual(float(plan.time_offset(0.)), 0.)
        self.assertAlmostEqual(float(plan.time_offset(3.)), -.4*(.8+.3))
        for boundary in (.2, .5, 1.3, 1.6):
            self.assertLess(abs(float(plan.time_offset(boundary+1e-8)-plan.time_offset(boundary-1e-8))), 2e-8)

    def test_all_future_and_relative_targets_use_same_warp(self):
        base = SimpleNamespace(dt=.02, trajectory=Trajectory(), key_body_ids=[1], pelvis_id=0)
        plan = SpeedTransition(rate=.6)
        current, future, relative = edited_reference_fields(base, 2.8, .4, 0, 2., plan)
        expected = 2.8+.4+.02+np.arange(6)*.02 + plan.time_offset(.8+.02+np.arange(6)*.02)
        np.testing.assert_allclose(base.trajectory.times, expected, atol=1e-15, rtol=0)
        np.testing.assert_array_equal(current, np.full(85, base.trajectory.times[0]))
        np.testing.assert_array_equal(relative, np.full((1, 3), base.trajectory.times[0]))
        np.testing.assert_array_equal(future[:, 0], base.trajectory.times[1:])

    def test_invalid_and_zero_hold_profiles(self):
        for kwargs in (dict(rate=0), dict(rate=np.nan), dict(onset=-1), dict(ramp=0), dict(hold=-1)):
            with self.assertRaises(ValueError):
                SpeedTransition(**kwargs)
        plan = SpeedTransition(rate=.5, hold=0.)
        self.assertAlmostEqual(float(plan.time_offset(2.)), -.15)
        with self.assertRaises(ValueError):
            plan.time_offset(np.inf)
