import copy
from datetime import datetime
import unittest

from human_fly.mobility_run import SETTINGS, admit_previous, service_bound, admitted_seconds
from human_fly.work_window import ZONE


class MobilityRunTests(unittest.TestCase):
    def test_independent_endpoint_and_refuse_failed_or_foreign_state(self):
        self.assertEqual(SETTINGS['learning_decisions']-SETTINGS['warmup'], 130560)
        base = dict(mode='production', spec_sha256='mobility', status='ordinary-deadline',
                    failed=False, learning_decisions=1024, updates=512)
        admit_previous(base, spec_sha='mobility', mode='production')
        for key, value in [('failed', True), ('mode', 'engineering'), ('spec_sha256', 'old-task'),
                           ('status', 'complete'), ('status', 'failed'), ('updates', 511)]:
            bad = copy.deepcopy(base); bad[key] = value
            with self.assertRaises(ValueError): admit_previous(bad, spec_sha='mobility', mode='production')

    def test_daytime_cpu_and_night_shutdown_bounds(self):
        day = datetime(2026, 11, 7, 15, 0, tzinfo=ZONE)
        self.assertEqual(service_bound(day)-day.timestamp(), 1800)
        night = day.replace(hour=8, minute=10)
        self.assertEqual(service_bound(night), day.replace(hour=8, minute=25).timestamp())
        with self.assertRaises(ValueError): service_bound(day.replace(hour=8, minute=15))
        self.assertLessEqual(admitted_seconds(1000, 500)+105, 500)
        with self.assertRaises(ValueError): admitted_seconds(200, 0)


if __name__ == '__main__': unittest.main()
