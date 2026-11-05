from copy import deepcopy
import unittest
import torch
from human_fly.parameter_search import calibrated_delta,readout_commands,training_accepts,centered_direction


class ParameterSearchTests(unittest.TestCase):
    def test_centered_direction_preserves_state_variation_without_mean_shift(self):
        generator=torch.Generator().manual_seed(23)
        features=torch.randn((80,7),generator=generator)+4.
        direction=[torch.randn((5,7),generator=generator),torch.randn(5,generator=generator)]
        centered=centered_direction(features,direction)
        before=features@direction[0].T+direction[1]
        after=features@centered[0].T+centered[1]
        torch.testing.assert_close(after.mean(0),torch.zeros(5),atol=5e-6,rtol=0)
        torch.testing.assert_close(after.var(0),before.var(0),atol=1e-5,rtol=1e-5)
        self.assertTrue(torch.equal(centered[0],direction[0]))

    def test_radius_measures_actions_after_tanh_and_preserves_center(self):
        generator=torch.Generator().manual_seed(19)
        features=torch.randn((30,7),generator=generator)
        center=[torch.randn((5,7),generator=generator),torch.ones(5)*2.]
        direction=[torch.randn(x.shape,generator=generator) for x in center]
        before=[x.clone() for x in center]
        delta=calibrated_delta(features,center,direction,.002)
        diff=readout_commands(features,[a+b for a,b in zip(center,delta)])-readout_commands(features,center)
        self.assertAlmostEqual(float(diff.square().mean().sqrt()),.002,places=7)
        for a,b in zip(center,before):self.assertTrue(torch.equal(a,b))
        with self.assertRaises(ValueError):calibrated_delta(features,center,direction,0)

    def test_calm_loss_and_new_invalid_reject_higher_total_return(self):
        rows=[{'scenario':s,'seed':seed,'return':100.,'seconds':16.,'survived':True,
               'invalid':False,'stable_fraction':.9,'mean_forward_speed':1.}
              for s in ('calm','sequence-0.1','sequence-1.0') for seed in (520,521)]
        better=deepcopy(rows)
        for r in better:
            if r['scenario']!='calm':r['return']=120.
        self.assertTrue(training_accepts(better,rows)['accepted'])
        broken=deepcopy(better);broken[0]['survived']=False
        self.assertFalse(training_accepts(broken,rows)['accepted'])
        broken=deepcopy(better);broken[-1]['invalid']=True
        self.assertFalse(training_accepts(broken,rows)['accepted'])
        self.assertFalse(training_accepts(rows,rows)['accepted'])
        with self.assertRaises(ValueError):training_accepts(rows[:-1],rows)


if __name__=='__main__':unittest.main()
