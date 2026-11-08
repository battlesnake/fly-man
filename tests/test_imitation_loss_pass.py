import unittest
from human_fly.imitation_loss_pass import LossPass

class LossPassTests(unittest.TestCase):
    rows=[dict(episode=1,rows=3),dict(episode=2,rows=2)]
    def result(self,n,a):
        return dict(rows=n,episodes=1,metrics={'all':dict(rows=n,action_mse=a,excitation_mse=.5*a)})
    def test_resume_matches_continuous_without_repeating_rows(self):
        full=LossPass(self.rows,'model'); full.add(0,self.rows[:1],self.result(3,1))
        restored=LossPass(self.rows,'model',full.snapshot())
        for value in (full,restored): value.add(1,self.rows[1:],self.result(2,2))
        self.assertEqual(full.snapshot(),restored.snapshot())
        self.assertTrue(restored.report()['complete'])
        self.assertAlmostEqual(restored.report()['metrics']['all']['action_mse'],1.4)
    def test_changed_model_rows_or_counts_refuse(self):
        value=LossPass(self.rows,'model'); value.add(0,self.rows[:1],self.result(3,1))
        with self.assertRaises(ValueError): LossPass(self.rows,'other',value.snapshot())
        with self.assertRaises(ValueError): LossPass(list(reversed(self.rows)),'model',value.snapshot())
        with self.assertRaises(ValueError): value.add(0,self.rows[:1],self.result(3,1))
        with self.assertRaises(ValueError): value.add(1,self.rows[1:],self.result(1,1))

if __name__=='__main__': unittest.main()
