import unittest
import torch
from human_fly.correction_mixture import mixture_count, sample_batch, verify_split


class CorrectionMixtureTests(unittest.TestCase):
    def test_declared_mixture_and_resume_rng_preserve_paired_labels(self):
        x=torch.arange(20).float()[:,None];y=x+100
        cx=torch.arange(200,210).float()[:,None];cy=cx+100
        count=mixture_count(32,.25);self.assertEqual(count,8)
        generator=torch.Generator().manual_seed(912);state=generator.get_state()
        a,b=sample_batch(x,y,cx,cy,32,count,generator)
        self.assertEqual(int((a>=200).sum()),8)
        torch.testing.assert_close(b,a+100,rtol=0,atol=0)
        generator.set_state(state)
        restored=sample_batch(x,y,cx,cy,32,count,generator)
        torch.testing.assert_close(a,restored[0],rtol=0,atol=0)
        generator.set_state(state);index=torch.randint(len(x),(32,),generator=generator);expected_rng=generator.get_state()
        generator.set_state(state)
        legacy=sample_batch(x,y,None,None,32,0,generator)
        torch.testing.assert_close(legacy[0],x[index],rtol=0,atol=0)
        self.assertTrue(torch.equal(generator.get_state(),expected_rng))

    def test_invalid_fraction_and_cross_dataset_leakage_refused(self):
        for fraction in (-.1,1.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):mixture_count(32,fraction)
        with self.assertRaises(ValueError):mixture_count(1,.25)
        verify_split([{'seed':1}],[{'seed':2}],[{'seed':3}],[{'seed':4}])
        for original,validation,correction,held in (([1],[2],[2],[4]),([1],[2],[3],[1]),([1],[2],[3],[3])):
            with self.assertRaises(ValueError):
                verify_split(*[[{'seed':s} for s in group] for group in (original,validation,correction,held)])
