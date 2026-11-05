"""Experimental AR(1) command distribution; not wired into a training loop.

History means must be recomputed under the parameters being scored. Supplying
stored old residuals during a policy update defines a different likelihood.
Episode/reset and optimizer-boundary semantics belong to the collector and must
be qualified before this distribution can be used for learning.
"""
import math
import torch
from human_fly.exploration import CommandGaussian


class AutoregressiveCommandGaussian:
    def __init__(self,covariance,rho):
        if not math.isfinite(rho) or not 0<=rho<1:
            raise ValueError('Correlation must be finite and in [0,1)')
        self.base=CommandGaussian(covariance)
        self.rho=rho
        self.innovation_scale=math.sqrt(1-rho*rho)

    def conditional_mean(self,mean,previous_raw,previous_mean,fresh):
        if mean.ndim!=2 or mean.shape[1]!=self.base.dimension:
            raise ValueError('Wrong command batch shape')
        if previous_raw.shape!=mean.shape or previous_mean.shape!=mean.shape:
            raise ValueError('History shape must match commands')
        if fresh.shape!=(len(mean),) or fresh.dtype!=torch.bool:
            raise ValueError('Expected one boolean history-reset flag per world')
        if self.rho==0:return mean
        return torch.where(fresh[:,None],mean,mean+self.rho*(previous_raw-previous_mean))

    def scale(self,mean,fresh):
        return torch.where(fresh,mean.new_tensor(1.),mean.new_tensor(self.innovation_scale))

    def sample(self,mean,previous_raw,previous_mean,fresh,generator):
        conditional=self.conditional_mean(mean,previous_raw,previous_mean,fresh)
        if self.rho==0:return self.base.sample(mean,generator)
        innovation=self.base.sample(torch.zeros_like(mean),generator)
        return conditional+innovation*self.scale(mean,fresh)[:,None]

    def log_prob(self,actions,mean,previous_raw,previous_mean,fresh):
        conditional=self.conditional_mean(mean,previous_raw,previous_mean,fresh)
        if self.rho==0:return self.base.log_prob(actions,mean)
        scale=self.scale(mean,fresh)
        whitened=self.base.whiten(actions-conditional)/scale[:,None]
        return -.5*(whitened.square().sum(-1)+self.base.normalizer+2*self.base.dimension*scale.log())

    def mean_shift_kl(self,new_mean,old_mean,previous_raw,new_previous_mean,old_previous_mean,fresh):
        new=self.conditional_mean(new_mean,previous_raw,new_previous_mean,fresh)
        old=self.conditional_mean(old_mean,previous_raw,old_previous_mean,fresh)
        return self.base.mean_shift_kl(new,old)/self.scale(new,fresh).square()
