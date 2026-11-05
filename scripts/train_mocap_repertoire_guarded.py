"""Separate whole-batch, distance-bounded mocap actor update; not v1 mutation."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from human_fly.bounded_update import bounded_optimizer_step, fixed_gaussian_kl
from human_fly.imitation import losses
from human_fly.ppo import gaussian_log_prob, clipped_objective
import scripts.train_mocap_repertoire as base

METHOD = 'whole-batch-analytic-kl-bound-v1'
QUAL = Path('artifacts/verification/mocap-bounded-learning-20261104')


class GuardedLearner(base.Learner):
    def optimize(self, batch):
        with torch.no_grad(): old_mean = self.actor.latent_actions(batch['x']).detach().clone()
        mean = self.actor.latent_actions(batch['x'])
        objective, _ = clipped_objective(gaussian_log_prob(batch['raw'], mean, self.std), batch['logp'], batch['advantage'])
        index = torch.randint(len(self.x), (32,), generator=self.generator)
        anchor = sum(losses(self.actor(self.x[index]), self.y[index]))
        loss = objective+.05*anchor
        if not torch.isfinite(loss): raise ValueError('Nonfinite bounded actor objective')
        self.opt.zero_grad(set_to_none=True); loss.backward()
        parameters = [p for p in self.actor.parameters() if p.requires_grad]
        nn.utils.clip_grad_norm_(parameters, 1.)
        def distance():
            return fixed_gaussian_kl(old_mean, self.actor.latent_actions(batch['x']), self.std)
        guard = bounded_optimizer_step(parameters, self.opt, distance, limit=.02, attempts=12)
        if float(distance()) > .02000001: raise ValueError('Analytic batch KL bound failed')
        value_losses = []
        for _ in range(3):
            order = torch.randperm(len(batch['x']), generator=self.generator)
            for start in range(0, len(order), 128):
                idx = order[start:start+128]
                values = self.critic(batch['cx'][idx])[:, 0]
                value_loss = .5*(values-batch['target'][idx]).square().mean()
                if not torch.isfinite(value_loss): raise ValueError('Nonfinite bounded-method critic objective')
                self.vopt.zero_grad(set_to_none=True); value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.); self.vopt.step()
                value_losses.append(float(value_loss.detach()))
        self.step += len(batch['x'])
        return {'actor_loss': float(loss.detach()), 'walking_anchor': float(anchor.detach()),
                'value_loss': float(np.mean(value_losses)), **guard}

    def checkpoint(self):
        return {**super().checkpoint(), 'optimizer_method': METHOD}

    def restore(self, saved):
        if saved.get('optimizer_method') != METHOD: raise ValueError('Cannot resume a different optimizer method')
        super().restore(saved)


def main():
    base.Learner = GuardedLearner
    base.QUAL = QUAL
    base.main()


if __name__ == '__main__': main()
