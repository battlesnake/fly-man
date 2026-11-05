"""Frozen probe noise and fixed-covariance training exploration."""
import math
import torch


class CommandNoise:
    def __init__(self, std, seed):
        if not math.isfinite(std) or std < 0:
            raise ValueError('Noise standard deviation must be finite and nonnegative')
        self.std = std
        self.generator = torch.Generator(device='cpu').manual_seed(seed)

    def sample(self, mean):
        if mean.device.type != 'cpu':
            raise ValueError('This matched frozen-policy probe uses the canonical CPU backend')
        if self.std == 0:
            return mean
        return mean + self.std * torch.randn(mean.shape, dtype=mean.dtype, generator=self.generator)


class FrozenNoisyStudent:
    def __init__(self, student, std, seed):
        self.student = student
        self.balance_feature_version = getattr(student, 'balance_feature_version', None)
        self.noise = CommandNoise(std, seed)
        self.training_steps = student.training_steps
        self.algorithm = student.algorithm
        self.controller_type = 'graph_noise_probe' if std else 'graph'

    @torch.no_grad()
    def predict(self, observation, deterministic=True):
        if deterministic != (self.noise.std == 0):
            raise ValueError('Sampling metadata must agree with this probe noise scale')
        if self.noise.std == 0:
            return self.student.predict(observation, deterministic=True)
        x = torch.as_tensor(observation, dtype=torch.float32)
        if x.ndim != 1:
            raise ValueError('Frozen exploration records one physical body at a time')
        policy = self.student.policy
        raw = self.noise.sample(policy.latent_actions(x[None]))
        # Preserve raw commands; the environment performs clipping and sigmoid.
        return policy.expand_actions(raw)[0].numpy(), None


class CommandGaussian:
    def __init__(self,covariance):
        if covariance.ndim!=2 or covariance.shape[0]!=covariance.shape[1] or not torch.isfinite(covariance).all():
            raise ValueError('Expected a finite square command covariance')
        if not torch.allclose(covariance,covariance.T,rtol=1e-6,atol=1e-12):raise ValueError('Covariance must be symmetric')
        self.covariance=covariance.detach().clone()
        try:self.cholesky=torch.linalg.cholesky(self.covariance)
        except torch.linalg.LinAlgError as error:raise ValueError('Covariance must be positive definite') from error
        self.dimension=len(covariance)
        self.normalizer=self.dimension*math.log(2*math.pi)+2*self.cholesky.diag().log().sum()

    def whiten(self,values):
        if values.ndim!=2 or values.shape[1]!=self.dimension:raise ValueError('Wrong command batch shape')
        return torch.linalg.solve_triangular(self.cholesky,values.T,upper=False).T

    def sample(self,mean,generator):
        if mean.ndim!=2 or mean.shape[1]!=self.dimension:raise ValueError('Wrong command batch shape')
        noise=torch.randn(mean.shape,generator=generator,dtype=mean.dtype,device=mean.device)
        return mean+noise@self.cholesky.T

    def log_prob(self,actions,mean):
        return -.5*(self.whiten(actions-mean).square().sum(-1)+self.normalizer)

    def mean_shift_kl(self,new_mean,old_mean):
        return .5*self.whiten(new_mean-old_mean).square().sum(-1)
