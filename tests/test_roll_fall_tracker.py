"""Unit tests for RollTolerantFallTracker in human_fly.common_evaluation."""
from __future__ import annotations

import unittest

from human_fly.common_evaluation import RecoverableFallTracker, RollTolerantFallTracker


class TestRollTolerantFallTracker(unittest.TestCase):
    def test_strict_mode_fails_immediately(self) -> None:
        tracker = RollTolerantFallTracker(roll_grace_s=0.0)
        self.assertIsNone(tracker.update(sim_time=1.00, pelvis_z=0.90, upright=0.98, in_roll_zone=True))
        fail_t = tracker.update(sim_time=1.02, pelvis_z=0.35, upright=0.40, monitor_failure=True, in_roll_zone=True)
        self.assertAlmostEqual(fail_t, 1.02)

    def test_roll_and_timely_recovery_clears_grace(self) -> None:
        tracker = RollTolerantFallTracker(
            roll_grace_s=2.0,
            pelvis_fall_z=0.40,
            recover_pelvis_z=0.72,
            recover_upright=0.75,
            recover_hold_ticks=5,
        )
        t = 1.00
        # Roll drop on ground for 0.6s
        for _ in range(30):
            res = tracker.update(sim_time=t, pelvis_z=0.30, upright=0.20, monitor_failure=True, in_roll_zone=True)
            self.assertIsNone(res)
            t += 0.02
        # Stands back up and holds for 5 consecutive ticks outside roll zone too
        for _ in range(5):
            res = tracker.update(sim_time=t, pelvis_z=0.88, upright=0.94, monitor_failure=False, in_roll_zone=False)
            self.assertIsNone(res)
            t += 0.02
        self.assertIsNone(tracker.finalize())

    def test_unrecovered_roll_triggers_fall_after_grace(self) -> None:
        tracker = RollTolerantFallTracker(roll_grace_s=0.50, recover_hold_ticks=5)
        fail_t = None
        for i in range(40):
            t = 2.00 + 0.02 * i
            fail_t = tracker.update(sim_time=t, pelvis_z=0.28, upright=0.15, monitor_failure=True, in_roll_zone=True)
            if fail_t is not None:
                break
        self.assertIsNotNone(fail_t)
        self.assertAlmostEqual(fail_t, 2.00)

    def test_finalize_latches_unrecovered_roll_at_episode_end(self) -> None:
        tracker = RollTolerantFallTracker(roll_grace_s=2.0, recover_hold_ticks=10)
        for i in range(10):
            res = tracker.update(
                sim_time=5.00 + 0.02 * i,
                pelvis_z=0.32,
                upright=0.25,
                monitor_failure=True,
                in_roll_zone=True,
            )
            self.assertIsNone(res)
        self.assertAlmostEqual(tracker.finalize(), 5.00)


class TestRecoverableFallTracker(unittest.TestCase):
    def test_recover_within_timeout_scores_penalty_without_timeout(self) -> None:
        tr = RecoverableFallTracker(max_down_s=6.0, recover_hold_ticks=4, fall_penalty=2.5, unrecovered_penalty=8.0)
        self.assertFalse(tr.update(sim_time=1.0, pelvis_z=0.90, upright=0.95)['is_down'])
        st = tr.update(sim_time=1.5, pelvis_z=0.35, upright=0.30, monitor_failure=True)
        self.assertTrue(st['is_down'] and not st['timed_out'])
        for k in range(3):
            st = tr.update(sim_time=2.5 + 0.02 * k, pelvis_z=0.82, upright=0.88)
            self.assertFalse(st['just_recovered'])
        st = tr.update(sim_time=2.56, pelvis_z=0.82, upright=0.88)
        self.assertTrue(st['just_recovered'] and not st['is_down'])
        sm = tr.finalize(10.0)
        self.assertEqual(sm['fall_count'], 1)
        self.assertEqual(sm['recovered_falls'], 1)
        self.assertEqual(sm['unrecovered_falls'], 0)
        self.assertFalse(sm['timed_out'])
        self.assertAlmostEqual(sm['score_penalty'], 2.5)

    def test_unrecovered_beyond_max_down_times_out(self) -> None:
        tr = RecoverableFallTracker(max_down_s=1.0, recover_hold_ticks=4)
        timed = False
        for i in range(60):
            st = tr.update(sim_time=1.0 + 0.02 * i, pelvis_z=0.30, upright=0.20, monitor_failure=True)
            if st['timed_out']:
                timed = True
                break
        self.assertTrue(timed)
        sm = tr.finalize(2.1)
        self.assertEqual(sm['unrecovered_falls'], 1)
        self.assertGreater(sm['score_penalty'], 8.0)

    def test_local_ground_z_allows_walking_on_elevated_step(self) -> None:
        tr = RecoverableFallTracker(max_down_s=6.0, pelvis_fall_z=0.45)
        st = tr.update(sim_time=3.0, pelvis_z=1.05, upright=0.95, local_ground_z=0.16)
        self.assertFalse(st['is_down'])
        st_down = tr.update(sim_time=3.1, pelvis_z=0.52, upright=0.40, local_ground_z=0.16)
        self.assertTrue(st_down['is_down'])

    def test_active_fall_at_horizon_finalize_marks_unrecovered(self) -> None:
        tr = RecoverableFallTracker(max_down_s=6.0, recover_hold_ticks=5)
        tr.update(sim_time=19.2, pelvis_z=0.30, upright=0.30)
        sm = tr.finalize(20.0)
        self.assertEqual(sm['fall_count'], 1)
        self.assertEqual(sm['recovered_falls'], 0)
        self.assertEqual(sm['unrecovered_falls'], 1)
        self.assertFalse(sm['timed_out'])
        self.assertAlmostEqual(sm['score_penalty'], 10.5)


if __name__ == '__main__':
    unittest.main()
