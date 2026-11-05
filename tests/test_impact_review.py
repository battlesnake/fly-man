from copy import deepcopy
import unittest
from human_fly.impact_review import admission,review


class ImpactReviewTests(unittest.TestCase):
    def screen(self):
        row={'trials':6,'falls':2,'invalid':0,'mean_pre_fall_seconds':13.}
        return {'baseline':{'sequence-0.1':row},'candidate':{'sequence-0.1':deepcopy(row)},
            'calm_gate':True,'motion_gate':True,'screening_passed':False}

    def comparison(self):
        motion={'mean_forward_speed':1.,'stable_fraction':.9}
        pair={'baseline_motion':motion,'candidate_motion':deepcopy(motion),
            'baseline_recovery':'fell_or_invalid','candidate_recovery':'fell_or_invalid'}
        row={'baseline_survivors':4,'candidate_survivors':4,'candidate_invalid':0,
             'mean_paired_prefall_gain_seconds':0.,'pairs':[deepcopy(pair) for _ in range(10)]}
        return {'comparisons':{s:deepcopy(row) for s in
            ('calm','sequence-0.1','sequence-1.0','shoulder-right-jab','back-shove')}}

    def test_admission_preserves_legacy_verdict_and_refuses_calm_or_tiny_losses(self):
        s=self.screen();self.assertTrue(admission(s,True)['admitted'])
        self.assertFalse(s['screening_passed']);self.assertFalse(admission(s,False)['admitted'])
        s['calm_gate']=False;self.assertFalse(admission(s,True)['admitted'])
        s=self.screen();s['candidate']['sequence-0.1']['falls']=3
        self.assertFalse(admission(s,True)['admitted'])

    def test_survival_without_measured_recovery_is_insufficient(self):
        data=self.comparison();strong=data['comparisons']['shoulder-right-jab']
        strong['candidate_survivors']=5;strong['mean_paired_prefall_gain_seconds']=1.
        self.assertFalse(review(data,True)['qualified'])
        strong['pairs'][0]['candidate_recovery']='recovered_through_observation_horizon'
        self.assertTrue(review(data,True)['qualified'])
        self.assertFalse(review(data,False)['qualified'])
        data['comparisons']['sequence-1.0']['candidate_survivors']=3
        self.assertFalse(review(data,True)['qualified'])

    def test_invalidity_and_missing_scenarios_cannot_pass(self):
        data=self.comparison();strong=data['comparisons']['back-shove']
        strong['candidate_survivors']=5;strong['mean_paired_prefall_gain_seconds']=1.
        strong['pairs'][0]['candidate_recovery']='recovered_through_observation_horizon'
        data['comparisons']['calm']['candidate_invalid']=1
        self.assertFalse(review(data,True)['qualified'])
        del data['comparisons']['sequence-0.1']
        with self.assertRaises(ValueError):review(data,True)


if __name__=='__main__':unittest.main()
