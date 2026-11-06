import copy
from datetime import datetime
import unittest

from human_fly.task_run import SETTINGS, admit_previous, admitted_seconds, reset_case, service_bound
from human_fly.work_window import ZONE


class TaskRunTests(unittest.TestCase):
    def test_fixed_update_count_and_refuse_failed_engineering_complete(self):
        base = dict(spec_sha256='same', mode='production', status='ordinary-deadline',
                    learning_decisions=1024, updates=512)
        admit_previous(base, spec_sha='same', mode='production')
        for field, value in [('status', 'failed'), ('status', 'complete'), ('mode', 'engineering'),
                             ('updates', 511), ('spec_sha256', 'changed'), ('failed', True)]:
            bad = copy.deepcopy(base); bad[field] = value
            with self.assertRaises(ValueError): admit_previous(bad, spec_sha='same', mode='production')

    def test_reset_schedule_is_deterministic_fitting_only_and_balanced(self):
        cases = [reset_case(i) for i in range(60)]
        self.assertEqual(cases, [reset_case(i) for i in range(60)])
        self.assertEqual([sum(c['velocity'][0] == v for c in cases) for v in (0., .5, 1.)], [20, 20, 20])
        self.assertEqual(sum(c['pulse'] is None for c in cases), 30)
        for c in cases:
            self.assertTrue(10 <= c['seed'] < 40 and 50 <= c['index'] <= 300)
            if c['pulse']: self.assertTrue(.2 <= c['pulse']['start'] <= .6)
        with self.assertRaises(ValueError): reset_case(SETTINGS['learning_decisions'])

    def test_late_admission_and_night_cutoff(self):
        self.assertEqual(admitted_seconds(2000, 0), 900.)
        self.assertLessEqual(admitted_seconds(400, 0) + 60 + 45, 400)
        with self.assertRaises(ValueError): admitted_seconds(224, 0)
        now = datetime(2026, 11, 7, 8, 10, tzinfo=ZONE)
        self.assertEqual(datetime.fromtimestamp(service_bound(now), ZONE).hour, 8)
        self.assertEqual(datetime.fromtimestamp(service_bound(now), ZONE).minute, 25)
        with self.assertRaises(ValueError): service_bound(now.replace(minute=15))


if __name__ == '__main__': unittest.main()
