import unittest
import numpy as np
from human_fly.local_plan import BoundedCEM,command_offset


class LocalPlanTests(unittest.TestCase):
    def test_recording_and_search_use_the_same_clipped_commands(self):
        from types import SimpleNamespace
        import torch
        from human_fly.local_plan import PlannedStudent
        class Policy:
            def latent_actions(self,observation):return torch.full((1,138),.99)
            def expand_actions(self,raw):return raw
        student=SimpleNamespace(policy=Policy(),balance_feature_version='graph-impact-readout-v1',training_steps=0,algorithm='fixture')
        planned=PlannedStudent(student,np.full((4,8),.08),np.ones((138,8)))
        planned.steps=80
        action,_=planned.predict(np.zeros(3602,dtype=np.float32))
        np.testing.assert_array_equal(action,np.ones(138))
        self.assertTrue(np.all(planned.rows[-1]['raw']>1.))
        planned.steps=180
        action,_=planned.predict(np.zeros(3602,dtype=np.float32))
        np.testing.assert_array_equal(action,np.full(138,.99,dtype=np.float32))

    def test_causal_zero_tail_bounds_and_knots(self):
        basis=np.ones((138,8));plan=np.full((4,8),.08)
        for time in (0.,1.4,3.6,16.):np.testing.assert_array_equal(command_offset(plan,basis,time),np.zeros(138))
        for time in np.linspace(0,16,801):self.assertLessEqual(np.max(np.abs(command_offset(plan,basis,time))),np.float32(.1))
        basis=np.zeros((138,8));basis[:8]=np.eye(8)
        for i,time in enumerate((1.6,2.2,2.8,3.4)):
            np.testing.assert_array_equal(command_offset(plan,basis,time)[:8],plan[i].astype(np.float32))
        np.testing.assert_array_equal(command_offset(np.zeros((4,8)),basis,2.2),np.zeros(138))
        with self.assertRaises(ValueError):command_offset(np.full((4,8),.081),basis,0.)

    def test_seeded_proposals_preserve_controls_and_best(self):
        a=BoundedCEM(7);b=BoundedCEM(7)
        for _ in range(4):
            x=a.propose();np.testing.assert_array_equal(x,b.propose())
            np.testing.assert_array_equal(x[0],np.zeros((4,8)));np.testing.assert_array_equal(x[1],a.best)
            scores=-np.square(x-.03).sum(axis=(1,2));a.update(x,scores);b.update(x,scores)
            self.assertEqual(a.state(),b.state());self.assertTrue(np.all(a.std>=.003))
        with self.assertRaises(ValueError):a.update(x,np.full(24,np.nan))


if __name__=='__main__':unittest.main()
