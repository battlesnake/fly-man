import copy
import unittest

import numpy as np

from human_fly.mobility_review_plan import case_matrix, transition_program, program_velocity, SPEEDS, FAMILIES
from human_fly.mobility_curriculum import DT, HORIZON, MAX_ACCELERATION


def fixture():
    return dict(horizon_seconds=30., cases=[dict(id=f'{condition}-{pair:03d}', pair=pair,
        condition=condition, source_seed=40+pair//10, source_index=100+pair,
        pulses=[] if condition=='calm' else [dict(synthetic=True)])
        for condition in ('calm','wind','lateral','back','mixed') for pair in range(100)])


class MobilityReviewPlanTests(unittest.TestCase):
    def test_600_paired_cases_no_mutation_or_new_source_families(self):
        original=fixture();before=copy.deepcopy(original);result=case_matrix(original)
        self.assertEqual(original,before)
        self.assertEqual(len(result['cases']),600)
        self.assertEqual(len({c['id'] for c in result['cases']}),600)
        for family in FAMILIES:
            rows=[c for c in result['cases'] if c['mobility_family']==family]
            self.assertEqual(len(rows),100)
            self.assertEqual([c['pair'] for c in rows],list(range(100)))
            for source in range(40,50):self.assertEqual(sum(c['source_seed']==source for c in rows),10)

    def test_speed_strata_balanced_within_each_source_family(self):
        rows=case_matrix(fixture())['cases']
        for family in ('forward','backward','left','right'):
            for source in range(40,50):
                group=[c for c in rows if c['mobility_family']==family and c['source_seed']==source]
                for speed in SPEEDS:self.assertEqual(sum(c['requested_speed']==speed for c in group),2)

    def test_transition_bounds_endpoints_and_hold_time(self):
        for pair in range(10):
            _,p=transition_program(pair)
            v=np.array([program_velocity(p,t) for t in range(HORIZON+1)])
            self.assertLessEqual(float(np.linalg.norm(np.diff(v,axis=0)/DT,axis=1).max()),MAX_ACCELERATION+2e-5)
            self.assertEqual(len(p['segments']),2)
            for s in p['segments']:
                np.testing.assert_array_equal(program_velocity(p,s['start_tick']),np.array(s['source_velocity'],dtype=np.float32))
                np.testing.assert_array_equal(program_velocity(p,s['end_tick']),np.array(s['destination_velocity'],dtype=np.float32))
                self.assertGreaterEqual(s['hold_end_tick']-s['end_tick'],300)

    def test_foreign_fitting_starts_and_changed_horizon_refused(self):
        x=fixture();x['cases'][0]['source_seed']=39
        with self.assertRaises(ValueError):case_matrix(x)
        x=fixture();x['horizon_seconds']=6.
        with self.assertRaises(ValueError):case_matrix(x)
        for pair in (-1,100,True):
            with self.assertRaises(ValueError):transition_program(pair)


if __name__=='__main__':unittest.main()
