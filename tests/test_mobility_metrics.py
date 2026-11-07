import unittest

import numpy as np

from human_fly.mobility_metrics import assess_velocity_trace


class MobilityMetricsTests(unittest.TestCase):
    def fixture(self, actual=.5, target=.5, length=1500):
        t = .02*np.arange(1, length+1)
        v = np.tile([actual, 0., 0.], (length, 1))
        c = np.tile([target, 0.], (length, 1))
        return t, v, c

    def test_request_and_survival_do_not_replace_executed_motion(self):
        good = assess_velocity_trace(*self.fixture())
        self.assertTrue(good['acquisition_success'])
        static = assess_velocity_trace(*self.fixture(actual=0.))
        self.assertTrue(static['horizon_survivor'])
        self.assertFalse(static['acquisition_success'])

    def test_full_fall_tail_and_incomplete_trace_cannot_pass(self):
        fallen = assess_velocity_trace(*self.fixture(length=1575), fall_time=29.5)
        self.assertFalse(fallen['acquisition_success'])
        self.assertIsNone(fallen['terminal_velocity_error'])
        short = assess_velocity_trace(*self.fixture(length=100))
        self.assertFalse(short['acquisition_success'])
        invalid = assess_velocity_trace(*self.fixture(), numerical_invalid=True)
        self.assertFalse(invalid['horizon_survivor'])

    def test_stop_requires_actual_braking(self):
        self.assertTrue(assess_velocity_trace(*self.fixture(actual=.08, target=0.))['acquisition_success'])
        self.assertFalse(assess_velocity_trace(*self.fixture(actual=.12, target=0.))['acquisition_success'])

    def test_transition_requires_half_second_continuous_actual_tracking(self):
        t, v, c = self.fixture()
        item = dict(end_time=10., hold_end_time=12., destination_velocity=[.5, 0.])
        passed = assess_velocity_trace(t, v, c, transitions=[item])
        self.assertAlmostEqual(passed['transitions'][0]['settling_seconds'], .5)
        v[(t > 10) & (t <= 12) & (np.arange(len(t)) % 20 == 0), 0] = 0.
        failed = assess_velocity_trace(t, v, c, transitions=[item])
        self.assertTrue(failed['velocity_success'])
        self.assertFalse(failed['acquisition_success'])
        early = assess_velocity_trace(t, v, c, fall_time=8., transitions=[item])
        self.assertFalse(early['transitions'][0]['settled'])

    def test_missing_samples_and_nonfinite_values_refused(self):
        t, v, c = self.fixture()
        with self.assertRaises(ValueError): assess_velocity_trace(t[::2], v[::2], c[::2])
        v[7, 1] = np.nan
        with self.assertRaises(ValueError): assess_velocity_trace(t, v, c)


if __name__ == '__main__': unittest.main()
