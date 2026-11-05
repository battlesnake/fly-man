import copy
import unittest
from human_fly.stability_review import admission,review


class StabilityReviewTests(unittest.TestCase):
    def test_admission_needs_task_progress_and_physical_calm(self):
        row={'trials':6,'falls':1,'invalid':0,'mean_pre_fall_seconds':15.}
        motion={'mean_episode_forward_speed':1.,'mean_episode_stable_fraction':.95}
        data={'baseline':{s:copy.deepcopy(row) for s in ('calm','sequence-0.1')},
            'candidate':{s:copy.deepcopy(row) for s in ('calm','sequence-0.1')},
            'motion':{s:{who:copy.deepcopy(motion) for who in ('baseline','candidate')} for s in ('calm','sequence-0.1')}}
        self.assertTrue(admission(data)['admitted'])
        for field,value in (('falls',2),('invalid',1),('mean_pre_fall_seconds',13.)):
            bad=copy.deepcopy(data);bad['candidate']['calm'][field]=value
            self.assertFalse(admission(bad)['admitted'])
        bad=copy.deepcopy(data);bad['motion']['calm']['candidate']['mean_episode_forward_speed']=.1
        self.assertFalse(admission(bad)['admitted'])

    def test_survival_alone_is_not_recovery_gain(self):
        rows={}
        for name,count in [('calm',9),('sequence-0.1',7),('sequence-1.0',5),('shoulder-right-jab',0),('back-shove',7)]:
            pairs=[{who+'_'+key:value for who in ('baseline','candidate') for key,value in
                [('prefall_seconds',15.),('motion',{'stable_fraction':.95}),('recovery','unrecovered')]} for _ in range(10)]
            rows[name]={'baseline_survivors':count,'candidate_survivors':count,'candidate_invalid':0,'pairs':pairs}
        self.assertFalse(review({'comparisons':rows})['qualified'])
        rows['back-shove']['candidate_survivors']=8
        self.assertFalse(review({'comparisons':rows})['qualified'])
        rows['back-shove']['pairs'][0]['candidate_recovery']='recovered_through_observation_horizon'
        self.assertTrue(review({'comparisons':rows})['qualified'])
        rows['calm']['candidate_survivors']=8
        self.assertFalse(review({'comparisons':rows})['qualified'])


if __name__=='__main__':unittest.main()
