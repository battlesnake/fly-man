import unittest
from unittest.mock import Mock

import torch

from human_fly.recurrent_mobility_evaluation import RecurrentMeanActor, require_complete


class EvaluationTests(unittest.TestCase):
    def test_only_finished_fixed_endpoint_admitted(self):
        good=dict(status='complete',failed=False,mode='production',spec_sha256='spec',
                  learning_decisions=131072,updates=8192,rollouts=512,partial_rows=0,update_cursor=0)
        verified=dict(passed=True,result_sha256='result')
        require_complete(good,verified,spec_sha='spec',result_sha='result')
        for changed in ({'status':'ordinary-deadline'},{'failed':True},{'mode':'engineering'},
                        {'learning_decisions':131071},{'updates':8191},{'partial_rows':256},
                        {'update_cursor':15},{'spec_sha256':'old-shallow'}):
            with self.assertRaises(ValueError):
                require_complete(dict(good,**changed),verified,spec_sha='spec',result_sha='result')

    def test_state_carries_and_new_case_resets(self):
        model=Mock();model.group_index=torch.arange(138)
        model.core.initial_state=lambda batch:torch.zeros(batch,3)
        def step(raw,hidden):
            h=hidden+raw[:,:3]
            return h.sum(-1,keepdim=True).expand(-1,138),None,None,h
        model.step=step;actor=RecurrentMeanActor(model)
        first,h=actor.step(torch.ones(1,2304))
        _,later=actor.step(torch.full((1,2304),2.),h)
        torch.testing.assert_close(later,torch.full((1,3),3.))
        again,reset=actor.step(torch.ones(1,2304))
        torch.testing.assert_close(first,again,rtol=0,atol=0)
        torch.testing.assert_close(reset,h,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
