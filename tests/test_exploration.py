import unittest
import torch
from human_fly.exploration import CommandGaussian, CommandNoise, FrozenNoisyStudent


class ExplorationTests(unittest.TestCase):
    def test_zero_noise_preserves_values_without_advancing_rng(self):
        noise = CommandNoise(0., 19)
        state = noise.generator.get_state().clone()
        mean = torch.tensor([[1.4, -.2, -1.3]])
        self.assertIs(noise.sample(mean), mean)
        torch.testing.assert_close(noise.generator.get_state(), state, rtol=0, atol=0)

    def test_paired_scales_share_standard_normal_draws_and_keep_raw_commands(self):
        mean = torch.zeros(1, 138, dtype=torch.float64)
        small, large = CommandNoise(.01, 21), CommandNoise(.02, 21)
        for _ in range(3):
            torch.testing.assert_close(small.sample(mean) * 2, large.sample(mean), rtol=0, atol=0)
        class Policy:
            def latent_actions(self, observation):
                return torch.tensor([[2., -2.]])
            def expand_actions(self, actions):
                return actions[:, [0, 1, 0]]
        class Student:
            policy = Policy()
            training_steps = 1
            algorithm = 'test'
        controller = FrozenNoisyStudent(Student(), .02, 21)
        raw, state = controller.predict([0.], deterministic=False)
        self.assertGreater(raw[0], 1.)
        self.assertLess(raw[1], -1.)
        self.assertEqual(raw[0], raw[2])
        self.assertIsNone(state)


class CommandGaussianTests(unittest.TestCase):
    def test_likelihood_gradient_and_kl_match_multivariate_normal(self):
        covariance=torch.tensor([[1.,.5,0.],[.5,1.,.2],[0.,.2,1.]],dtype=torch.float64)*.02**2
        model=CommandGaussian(covariance)
        mean=torch.tensor([[.1,.2,.3],[-.3,.1,.2]],dtype=torch.float64,requires_grad=True)
        actions=mean.detach()+.01
        actual=model.log_prob(actions,mean)
        expected=torch.distributions.MultivariateNormal(mean,covariance_matrix=covariance).log_prob(actions)
        torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
        a=torch.autograd.grad(actual.sum(),mean,retain_graph=True)[0]
        b=torch.autograd.grad(expected.sum(),mean)[0]
        torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
        old=mean.detach()-.005
        expected_kl=torch.distributions.kl_divergence(
            torch.distributions.MultivariateNormal(mean.detach(),covariance_matrix=covariance),
            torch.distributions.MultivariateNormal(old,covariance_matrix=covariance))
        torch.testing.assert_close(model.mean_shift_kl(mean.detach(),old),expected_kl,rtol=1e-12,atol=1e-12)

    def test_empirical_covariance_and_random_stream_resume(self):
        covariance=torch.tensor([[1.,.6],[.6,1.]],dtype=torch.float64)*.02**2
        model=CommandGaussian(covariance);generator=torch.Generator().manual_seed(2979)
        samples=model.sample(torch.zeros(20000,2,dtype=torch.float64),generator)
        torch.testing.assert_close(torch.cov(samples.T),covariance,rtol=.03,atol=1e-6)
        state=generator.get_state();expected=model.sample(torch.zeros(7,2,dtype=torch.float64),generator)
        restored=torch.Generator();restored.set_state(state)
        torch.testing.assert_close(model.sample(torch.zeros(7,2,dtype=torch.float64),restored),expected,rtol=0,atol=0)

    def test_rejects_indefinite_or_asymmetric_covariance(self):
        for covariance in (torch.zeros(3,2),torch.zeros(2,2),torch.tensor([[1.,2.],[2.,1.]]),torch.tensor([[1.,.5],[0.,1.]])):
            with self.assertRaises(ValueError):CommandGaussian(covariance)
