"""Same SAC arithmetic with explicit synchronization boundaries between phases."""
import torch
from torch.nn import functional as F
from human_fly.task_sac import TaskSAC, bellman_target


class PacedTaskSAC(TaskSAC):
    def __init__(self, *args, pacer, **kwargs):
        super().__init__(*args, **kwargs)
        self.pacer=pacer

    def update(self, batch):
        raw,group,following,reward,terminated=(batch[k] for k in ('observation','executed_group','next_observation','reward','terminated'))
        with self.pacer.block():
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
        with self.pacer.block():
            self.critic_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            self._finite_gradients(self.critic.parameters())
            self.critic_optimizer.step()
            self.critic_optimizer.zero_grad(set_to_none=True)

        self.critic.requires_grad_(False)
        try:
            with self.pacer.block():
                sampled=self.actor.sample(raw,generator=self.generator)
                q1,q2=self.critic(raw,sampled['group'])
                actor_loss=(self.log_alpha.exp().detach()*sampled['log_prob']-torch.minimum(q1,q2)).mean()
            with self.pacer.block():
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self._finite_gradients(self.actor.parameters())
                self.actor_optimizer.step()
        finally:
            self.critic.requires_grad_(True)
        with self.pacer.block():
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
            metrics=dict(update=self.updates,critic_loss=float(critic_loss.detach()),actor_loss=float(actor_loss.detach()),
                alpha_loss=float(alpha_loss.detach()),alpha=float(self.log_alpha.exp().detach()),
                target_mean=float(target.mean()),group_saturation_fraction=float((sampled['group'].detach().abs()>=.999).float().mean()))
        return metrics
