from copy import deepcopy
import unittest
from human_fly.candidate_comparison import compare_candidates
from human_fly.impact_review import review


class CandidateComparisonTests(unittest.TestCase):
    def report(self):
        motion={'mean_forward_speed':1.,'stable_fraction':.9}
        pair={'seed':110,'baseline_prefall_seconds':5.,'candidate_prefall_seconds':16.,
            'baseline_valid_survivor':False,'candidate_valid_survivor':True,
            'baseline_invalid':False,'candidate_invalid':False,
            'baseline_recovery':'fell_or_invalid','candidate_recovery':'recovered_through_observation_horizon',
            'baseline_motion':motion,'candidate_motion':deepcopy(motion)}
        return {'matched_starts_assets_and_forces_verified':True,'baseline_checkpoint_sha256':'original',
            'checkpoint_sha256':'fit','development_seeds':[110,111],
            'comparisons':{name:{'pairs':[deepcopy(pair),{**deepcopy(pair),'seed':111}]}
                for name in ('calm','sequence-0.1','sequence-1.0','shoulder-right-jab','back-shove')}}

    def test_inherited_gain_is_not_a_new_rl_gain(self):
        initial=self.report();result=compare_candidates(initial,deepcopy(initial))
        self.assertFalse(review(result,True)['qualified'])
        for row in result['comparisons'].values():
            self.assertEqual(row['mean_paired_prefall_gain_seconds'],0.)
            self.assertEqual(row['baseline_survivors'],row['candidate_survivors'])

    def test_relative_losses_are_exposed_even_when_original_is_beaten(self):
        initial=self.report();candidate=deepcopy(initial)
        row=candidate['comparisons']['back-shove']['pairs'][0]
        row.update(candidate_prefall_seconds=12.,candidate_valid_survivor=False,candidate_recovery='fell_or_invalid')
        comparison=compare_candidates(initial,candidate)['comparisons']['back-shove']
        self.assertEqual(comparison['lost_survivor_seeds'],[110])
        self.assertEqual(comparison['mean_paired_prefall_gain_seconds'],-2.)

    def test_unmatched_evidence_is_refused(self):
        initial=self.report()
        for kind in ('baseline','missing','duplicate','altered','unverified'):
            other=deepcopy(initial)
            if kind=='baseline':other['baseline_checkpoint_sha256']='another'
            elif kind=='missing':other['comparisons']['calm']['pairs'].pop()
            elif kind=='duplicate':other['comparisons']['calm']['pairs'][1]['seed']=110
            elif kind=='altered':other['comparisons']['calm']['pairs'][0]['baseline_prefall_seconds']=6.
            else:other['matched_starts_assets_and_forces_verified']=False
            with self.assertRaises(ValueError):compare_candidates(initial,other)


if __name__=='__main__':unittest.main()
