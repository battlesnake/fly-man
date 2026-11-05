import unittest
import torch
from human_fly.exploration import CommandGaussian
from human_fly.autoregressive_exploration import AutoregressiveCommandGaussian


class AutoregressiveExplorationTests(unittest.TestCase):
    def setUp(self):
        self.cov=torch.tensor([[.4,.12],[.12,.7]],dtype=torch.float64)

    def test_zero_correlation_exactly_matches_independent_sampler_and_rng(self):
        ar=AutoregressiveCommandGaussian(self.cov,0.)
        independent=CommandGaussian(self.cov)
        a=torch.Generator().manual_seed(71);b=torch.Generator().manual_seed(71)
        mean=torch.tensor([[1.,2.],[-2.,3.]],dtype=torch.float64)
        previous=mean*2;fresh=torch.tensor([True,False])
        x=ar.sample(mean,previous,mean,fresh,a)
        torch.testing.assert_close(x,independent.sample(mean,b),rtol=0,atol=0)
        torch.testing.assert_close(ar.log_prob(x,mean,previous,mean,fresh),independent.log_prob(x,mean),rtol=0,atol=0)
        torch.testing.assert_close(ar.mean_shift_kl(mean+.1,mean,previous,mean+3,mean,fresh),independent.mean_shift_kl(mean+.1,mean),rtol=0,atol=0)
        self.assertTrue(torch.equal(a.get_state(),b.get_state()))

    def test_conditional_product_and_gradients_match_joint_gaussian(self):
        rho=.85;n=5;ar=AutoregressiveCommandGaussian(self.cov,rho)
        generator=torch.Generator().manual_seed(19)
        features=torch.randn((n,3),dtype=torch.float64,generator=generator)
        weights=torch.randn((3,2),dtype=torch.float64,generator=generator,requires_grad=True)
        means=features@weights
        actions=torch.randn((n,2),dtype=torch.float64,generator=generator)
        fresh=torch.arange(n)==0
        previous_raw=torch.cat((torch.zeros_like(actions[:1]),actions[:-1]))
        previous_mean=torch.cat((torch.zeros_like(means[:1]),means[:-1]))
        conditional=ar.log_prob(actions,means,previous_raw,previous_mean,fresh).sum()
        temporal=torch.pow(torch.tensor(rho,dtype=torch.float64),(torch.arange(n)[:,None]-torch.arange(n)[None,:]).abs())
        joint=torch.distributions.MultivariateNormal(means.flatten(),covariance_matrix=torch.kron(temporal,self.cov)).log_prob(actions.flatten())
        torch.testing.assert_close(conditional,joint,rtol=1e-11,atol=1e-11)
        grad_a=torch.autograd.grad(conditional,weights,retain_graph=True)[0]
        grad_b=torch.autograd.grad(joint,weights)[0]
        torch.testing.assert_close(grad_a,grad_b,rtol=1e-11,atol=1e-11)

    def test_reset_isolation_and_restored_rng(self):
        ar=AutoregressiveCommandGaussian(self.cov,.9)
        mean=torch.zeros((3,2),dtype=torch.float64);old=torch.ones_like(mean)
        fresh=torch.tensor([False,True,False]);generator=torch.Generator().manual_seed(8)
        state=generator.get_state();a=ar.sample(mean,old,mean,fresh,generator)
        generator.set_state(state);changed=old.clone();changed[1]=999
        b=ar.sample(mean,changed,mean,fresh,generator)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(ar.conditional_mean(mean,old,mean,fresh),torch.tensor([[.9,.9],[0.,0.],[.9,.9]],dtype=torch.float64))
        restored=torch.Generator();restored.set_state(generator.get_state())
        torch.testing.assert_close(ar.sample(mean,a,mean,fresh,generator),ar.sample(mean,a,mean,fresh,restored),rtol=0,atol=0)

    def test_stationary_covariance_lag_and_conditional_kl(self):
        ar=AutoregressiveCommandGaussian(self.cov,.8)
        n=60000;mean=torch.zeros((n,2),dtype=torch.float64);fresh=torch.ones(n,dtype=torch.bool)
        generator=torch.Generator().manual_seed(92)
        first=ar.sample(mean,mean,mean,fresh,generator);fresh[:]=False
        second=ar.sample(mean,first,mean,fresh,generator)
        torch.testing.assert_close(first.T@first/n,self.cov,rtol=.025,atol=.004)
        torch.testing.assert_close(second.T@second/n,self.cov,rtol=.025,atol=.004)
        torch.testing.assert_close(second.T@first/n,.8*self.cov,rtol=.035,atol=.004)
        new=mean[:2]+.12;old=mean[:2];history=first[:2];flags=torch.tensor([True,False])
        new_prev=old+.04
        got=ar.mean_shift_kl(new,old,history,new_prev,old,flags)
        a=ar.conditional_mean(new,history,new_prev,flags);b=ar.conditional_mean(old,history,old,flags)
        for i in range(2):
            covariance=self.cov*(1. if flags[i] else 1-.8**2)
            expected=torch.distributions.kl_divergence(torch.distributions.MultivariateNormal(b[i],covariance_matrix=covariance),torch.distributions.MultivariateNormal(a[i],covariance_matrix=covariance))
            torch.testing.assert_close(got[i],expected,rtol=1e-12,atol=1e-12)

    def test_invalid_correlation(self):
        for rho in (-.1,1.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):AutoregressiveCommandGaussian(self.cov,rho)


if __name__=='__main__':unittest.main()
