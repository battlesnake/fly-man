"""Conventional twin/target-critic SAC engineering for the versioned graph actor."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

VERSION='task-graph-sac-v1'


def bellman_target(reward, terminated, next_q, next_log_probability, *, gamma, alpha):
    # External truncation is deliberately absent: its actual next state bootstraps.
    if terminated.dtype != torch.bool or not (reward.shape == terminated.shape == next_q.shape == next_log_probability.shape):
        raise ValueError('Bellman fields must share batch by one shape and a boolean physical-terminal flag')
    return reward+gamma*(~terminated).to(reward.dtype)*(next_q-alpha*next_log_probability)


class TwinCritic(nn.Module):
    def __init__(self, mean, scale, *, seed, widths=(256,256)):
        super().__init__()
        self.register_buffer('mean',mean.detach().clone())
        self.register_buffer('scale',scale.detach().clone())
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            def network():
                return nn.Sequential(nn.Linear(2304+138,widths[0]),nn.ReLU(),
                    nn.Linear(widths[0],widths[1]),nn.ReLU(),nn.Linear(widths[1],1))
            self.q1,self.q2=network(),network()

    def forward(self, raw, group):
        if raw.ndim!=2 or raw.shape[-1]!=2304 or group.shape!=(len(raw),138):
            raise ValueError('Critics consume current physical/command input and 138 executed groups')
        normalized=torch.cat((((raw[:,:2289]-self.mean)/self.scale).clamp(-10.,10.),raw[:,2289:]),dim=-1)
        x=torch.cat((normalized,group),dim=-1)
        return self.q1(x),self.q2(x)


class TaskSAC:
    def __init__(self, actor, *, seed, widths=(256,256), learning_rate=3e-4,
                 gamma=.99, tau=.005, initial_alpha=.01, target_entropy=-138.):
        if not 0 < gamma < 1 or not 0 < tau <= 1 or initial_alpha<=0 or learning_rate<=0:
            raise ValueError('Invalid SAC settings')
        self.actor=actor
        self.device=next(actor.parameters()).device
        self.critic=TwinCritic(actor.features.mean.cpu(),actor.features.scale.cpu(),seed=seed,widths=widths).to(self.device)
        self.target=copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha=nn.Parameter(torch.tensor(initial_alpha,device=self.device).log())
        self.actor_optimizer=torch.optim.Adam(actor.parameters(),lr=learning_rate)
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=learning_rate)
        self.alpha_optimizer=torch.optim.Adam([self.log_alpha],lr=learning_rate)
        self.generator=torch.Generator(device=self.device).manual_seed(seed+1)
        self.gamma,self.tau,self.target_entropy=gamma,tau,target_entropy
        self.updates=0
        self.config=dict(version=VERSION,actor=copy.deepcopy(actor.config),seed=seed,widths=list(widths),
            learning_rate=learning_rate,gamma=gamma,tau=tau,initial_alpha=initial_alpha,target_entropy=target_entropy)

    def update(self, batch):
        raw,group,following,reward,terminated=(batch[k] for k in ('observation','executed_group','next_observation','reward','terminated'))
        if (raw.shape!=following.shape or reward.shape!=(len(raw),1) or terminated.shape!=reward.shape
                or terminated.dtype!=torch.bool or any(not torch.isfinite(t).all() for t in (raw,group,following,reward))
                or group.shape!=(len(raw),138) or group.abs().max()>1):
            raise ValueError('Malformed or nonfinite replay batch')
        with torch.no_grad():
            nxt=self.actor.sample(following,generator=self.generator)
            q1,q2=self.target(following,nxt['group'])
            target=bellman_target(reward,terminated,torch.minimum(q1,q2),nxt['log_prob'],
                                  gamma=self.gamma,alpha=self.log_alpha.exp())
        q1,q2=self.critic(raw,group)
        critic_loss=F.mse_loss(q1,target)+F.mse_loss(q2,target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self._finite_gradients(self.critic.parameters())
        self.critic_optimizer.step()
        self.critic_optimizer.zero_grad(set_to_none=True)

        self.critic.requires_grad_(False)
        try:
            sampled=self.actor.sample(raw,generator=self.generator)
            q1,q2=self.critic(raw,sampled['group'])
            actor_loss=(self.log_alpha.exp().detach()*sampled['log_prob']-torch.minimum(q1,q2)).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self._finite_gradients(self.actor.parameters())
            self.actor_optimizer.step()
        finally:
            self.critic.requires_grad_(True)
        alpha_loss=-(self.log_alpha*(sampled['log_prob'].detach()+self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self._finite_gradients([self.log_alpha])
        self.alpha_optimizer.step()
        with torch.no_grad():
            for target_parameter,live in zip(self.target.parameters(),self.critic.parameters()):
                target_parameter.lerp_(live,self.tau)
        for module in (self.actor,self.critic,self.target):
            if any(not torch.isfinite(p).all() for p in module.parameters()):
                raise FloatingPointError('Nonfinite updated parameters; exclude this learner')
        if not torch.isfinite(self.log_alpha): raise FloatingPointError('Nonfinite temperature')
        self.updates+=1
        return dict(update=self.updates,critic_loss=float(critic_loss.detach()),actor_loss=float(actor_loss.detach()),
            alpha_loss=float(alpha_loss.detach()),alpha=float(self.log_alpha.exp().detach()),
            target_mean=float(target.mean()),group_saturation_fraction=float((sampled['group'].detach().abs()>=.999).float().mean()))

    @staticmethod
    def _finite_gradients(parameters):
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
            raise FloatingPointError('Nonfinite gradient; exclude this learner')

    def snapshot(self):
        return copy.deepcopy(dict(config=self.config,actor=self.actor.state_dict(),critic=self.critic.state_dict(),
            target=self.target.state_dict(),log_alpha=self.log_alpha.detach(),actor_optimizer=self.actor_optimizer.state_dict(),
            critic_optimizer=self.critic_optimizer.state_dict(),alpha_optimizer=self.alpha_optimizer.state_dict(),
            sampling_rng=self.generator.get_state(),updates=self.updates))

    def restore(self, snapshot):
        if snapshot['config']!=self.config:raise ValueError('Changed SAC method/configuration')
        # Validate every fixed field before mutating any learned state.
        own=self.snapshot()
        for component,names in (('actor',('features.mean','features.scale','features.group_index',
                                        'features.core.input_nodes','features.core.output_nodes')),
                                ('critic',('mean','scale')),('target',('mean','scale'))):
            for name in names:
                if not torch.equal(own[component][name].cpu(),snapshot[component][name].cpu()):
                    raise ValueError(f'Changed fixed SAC buffer {component}.{name}')
        self.actor.load_checked(dict(config=self.config['actor'],state_dict=snapshot['actor']))
        self.critic.load_state_dict(snapshot['critic']);self.target.load_state_dict(snapshot['target'])
        with torch.no_grad():self.log_alpha.copy_(snapshot['log_alpha'])
        for name in ('actor_optimizer','critic_optimizer','alpha_optimizer'):
            getattr(self,name).load_state_dict(snapshot[name])
        self.generator.set_state(snapshot['sampling_rng'].cpu())
        self.updates=int(snapshot['updates'])
