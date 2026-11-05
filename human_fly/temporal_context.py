"""Explicit per-world command history for conditional exploration collection."""
import torch


class CommandHistory:
    def __init__(self,worlds,observation_dim,command_dim,std=.02):
        if std<=0:raise ValueError('Positive command scale required')
        self.std=std
        self.observation=torch.zeros((worlds,observation_dim),dtype=torch.float32)
        self.raw=torch.zeros((worlds,command_dim),dtype=torch.float32)
        self.mean=torch.zeros_like(self.raw)
        self.fresh=torch.ones(worlds,dtype=torch.bool)

    def snapshot(self):
        return {key:getattr(self,key).clone() for key in ('observation','raw','mean','fresh')}

    def advance(self,observation,raw,mean):
        for name,value in (('observation',observation),('raw',raw),('mean',mean)):
            if value.shape!=getattr(self,name).shape:raise ValueError('History shape mismatch')
            getattr(self,name).copy_(value.detach())
        self.fresh.fill_(False)

    def reset(self,mask=None):
        if mask is None:mask=torch.ones_like(self.fresh)
        if mask.shape!=self.fresh.shape or mask.dtype!=torch.bool:raise ValueError('History reset needs a world mask')
        for name in ('observation','raw','mean'):getattr(self,name)[mask]=0.
        self.fresh[mask]=True

    def critic_auxiliary(self,remaining_fraction):
        if not 0<=remaining_fraction<=1:raise ValueError('Invalid rollout phase')
        residual=torch.where(self.fresh[:,None],torch.zeros_like(self.raw),(self.raw-self.mean)/self.std)
        return torch.cat((residual,self.fresh[:,None].float(),torch.full((len(self.fresh),1),remaining_fraction)),dim=1)
