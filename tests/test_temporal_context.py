import unittest
import torch
from human_fly.temporal_context import CommandHistory


class TemporalContextTests(unittest.TestCase):
    def test_isolated_reset_preserves_other_histories_and_snapshots(self):
        h=CommandHistory(3,5,2);obs=torch.arange(15,dtype=torch.float32).reshape(3,5)
        mean=torch.ones(3,2);raw=mean+.02
        h.advance(obs,raw,mean);old=h.snapshot();h.reset(torch.tensor([False,True,False]))
        for key in ('observation','raw','mean'):
            torch.testing.assert_close(getattr(h,key)[[0,2]],old[key][[0,2]],rtol=0,atol=0)
            self.assertEqual(torch.count_nonzero(getattr(h,key)[1]),0)
        self.assertEqual(h.fresh.tolist(),[False,True,False]);self.assertFalse(old['fresh'].any())
        aux=h.critic_auxiliary(.75)
        torch.testing.assert_close(aux[:,-1],torch.full((3,),.75))
        torch.testing.assert_close(aux[:,-2],torch.tensor([0.,1.,0.]))
        torch.testing.assert_close(aux[:,:2],torch.tensor([[1.,1.],[0.,0.],[1.,1.]]),rtol=1e-5,atol=1e-6)

    def test_next_value_context_precedes_episode_reset_but_follows_rollout_reset(self):
        h=CommandHistory(2,3,2);obs=torch.ones(2,3);mean=torch.zeros(2,2);raw=torch.full((2,2),.04)
        h.advance(obs,raw,mean)
        # This is the continuing physical state used to bootstrap a time limit.
        continuing=h.critic_auxiliary(.5).clone()
        h.reset(torch.tensor([True,False]))
        actual_new_episode=h.critic_auxiliary(.5)
        torch.testing.assert_close(continuing[0],torch.tensor([2.,2.,0.,.5]))
        torch.testing.assert_close(actual_new_episode[0],torch.tensor([0.,0.,1.,.5]))
        torch.testing.assert_close(actual_new_episode[1],continuing[1])
        # A rollout boundary resets exploration before its next-value query.
        h.reset();boundary=h.critic_auxiliary(1.)
        torch.testing.assert_close(boundary,torch.tensor([[0.,0.,1.,1.],[0.,0.,1.,1.]]))


if __name__=='__main__':unittest.main()
