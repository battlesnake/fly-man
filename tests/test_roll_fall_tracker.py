"""Unit tests for RollTolerantFallTracker in human_fly.common_evaluation."""
from __future__ import annotations

import unittest

from human_fly.common_evaluation import RollTolerantFallTracker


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


if __name__ == '__main__':
    unittest.main()
