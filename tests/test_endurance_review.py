import copy
import json
from pathlib import Path
import unittest
from human_fly.endurance_review import decide
from scripts.finish_stability_learning import defer_endurance


class EnduranceReviewTests(unittest.TestCase):
    def test_short_horizon_pass_never_qualifies_declared_prefix_pilots(self):
        for slug in ('prefix-stability-20261103','prefix-long-credit-20261103','prefix-wide-batch-20261104','prefix-coordinate-20261104','prefix-coordinate-temporal-20261104'):
            result=defer_endurance({'qualified':True},slug)
            self.assertFalse(result['qualified'])
            self.assertTrue(result['endurance_gate_pending'])
            self.assertTrue(result['provisional_16s_and_nearby_passed'])

    def test_failed_admission_does_not_open_endurance(self):
        for slug in ('prefix-wide-batch-20261104','prefix-coordinate-20261104','prefix-coordinate-temporal-20261104'):
            result=defer_endurance({'qualified':False},slug)
            self.assertFalse(result['qualified'])
            self.assertNotIn('endurance_gate_pending',result)

    def test_legacy_review_unchanged(self):
        decision={'qualified':True,'gates':{'valid':True}}
        self.assertEqual(defer_endurance(decision,'native-stability-20261103'),decision)

    @classmethod
    def setUpClass(cls):
        report = json.loads(Path('artifacts/verification/late-recovery-endurance-20261103/report.json').read_text())
        cls.reference = [r for r in report['rows'] if r['controller'] == 'readout']

    def test_actual_reference_passes_without_reinterpretation(self):
        self.assertTrue(decide(self.reference, self.reference)['passed'])

    def test_missing_or_duplicate_trials_are_refused(self):
        for rows in (self.reference[:-1], self.reference[:-1]+[self.reference[0]]):
            with self.assertRaises(ValueError):
                decide(rows, self.reference)

    def test_late_failure_invalidates_survival_despite_16s_success(self):
        rows = copy.deepcopy(self.reference)
        r = next(r for r in rows if r['scenario']=='back-shove' and r['survived_30s'])
        r.update(physical_fall={'time':29.}, pre_fall_seconds=29., survived_30s=False, final_stable_tail_seconds=0.)
        result = decide(rows, self.reference)
        self.assertFalse(result['passed'])
        self.assertFalse(result['gates']['survival_preserved'])

    def test_survival_without_sustained_balance_is_insufficient(self):
        rows = copy.deepcopy(self.reference)
        for r in rows:
            r['final_stable_tail_seconds'] = 1.99
        result = decide(rows, self.reference)
        self.assertTrue(result['gates']['survival_preserved'])
        self.assertFalse(result['gates']['stable_tail_preserved'])

    def test_standing_still_or_nonfinite_speed_cannot_pass(self):
        rows = copy.deepcopy(self.reference)
        for r in rows:
            r['mean_forward_speed_mps'] = 0.
        self.assertFalse(decide(rows, self.reference)['gates']['task_speed'])
        rows[0]['mean_forward_speed_mps'] = float('nan')
        with self.assertRaises(ValueError):
            decide(rows, self.reference)


if __name__ == '__main__':
    unittest.main()
