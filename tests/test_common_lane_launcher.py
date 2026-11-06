from datetime import datetime, timedelta
import unittest
from zoneinfo import ZoneInfo

from scripts.start_common_physical_lane import service_deadlines


class DeadlineTests(unittest.TestCase):
    def test_early_launch_has_bounded_queue_and_worker_lifetime(self):
        now = datetime(2026, 11, 6, 4, 0, tzinfo=ZoneInfo('Europe/Tallinn'))
        shutdown, review, seconds = service_deadlines(now)
        self.assertEqual(shutdown, now + timedelta(minutes=55))
        self.assertEqual(review, shutdown - timedelta(minutes=2))
        self.assertEqual(seconds, 3300)

    def test_late_launch_cannot_leave_even_a_queued_job_after_cutoff(self):
        now = datetime(2026, 11, 6, 8, 14, tzinfo=ZoneInfo('Europe/Tallinn'))
        shutdown, review, seconds = service_deadlines(now)
        self.assertEqual((shutdown.hour, shutdown.minute), (8, 25))
        self.assertEqual((review.hour, review.minute), (8, 23))
        self.assertEqual(seconds, 660)

    def test_delayed_alarm_cannot_start_a_new_batch(self):
        for hour, minute in ((8, 15), (10, 0), (0, 29)):
            with self.assertRaisesRegex(ValueError, 'Outside'):
                service_deadlines(datetime(2026, 11, 6, hour, minute, tzinfo=ZoneInfo('Europe/Tallinn')))


if __name__ == '__main__':
    unittest.main()
