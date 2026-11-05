"""Fixed public-mocap pretraining pilot; native CPU, graph-only muscle control."""
import argparse
import copy
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch import nn

from human_fly.imitation import checkpoint_policy, losses
from human_fly.mocap_learning import MotionEnv, InvalidPhysics, VERSION, TRAIN_IDS
from human_fly.ppo import advantages, gaussian_log_prob, clipped_objective, atomic_save
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256

QUAL = Path('artifacts/verification/mocap-learning-20261104')
STEPS = 65536
WARMUP = 4096


class Learner:
    def __init__(self, saved, anchors, seed=711):
        torch.manual_seed(seed)
        self.actor = checkpoint_policy(saved, backend='compiled')
        for name, value in self.actor.named_parameters():
            value.requires_grad_(name.startswith(('encoder.', 'decoder.')))
        self.critic = nn.Sequential(nn.Linear(2471, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
        self.opt = torch.optim.Adam([p for p in self.actor.parameters() if p.requires_grad], lr=3e-5)
        self.vopt = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
        self.rng = np.random.default_rng(seed)
        self.generator = torch.Generator().manual_seed(seed+1)
        self.x, self.y, self.encoded = anchors
        self.step = self.returned = self.warmup_step = 0
        self.episodes = 0
        self.saved = saved
        self.env = None
        self.observation = None
        self.std = .04
        self.episode_rows = []

    def warmup(self):
        index = torch.randint(len(self.x), (32,), generator=self.generator)
        predicted = self.actor(self.x[index])
        weights = torch.full((700,), 700/(2*600)); weights[:100] = 700/(2*100)
        a, b = losses(predicted, self.y[index], weights)
        c = (torch.tanh(self.actor.encoder(self.x[index]))-self.encoded[index]).square().mean()
        loss = a+b+.01*c
        self.opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_([p for p in self.actor.parameters() if p.requires_grad], 1.)
        self.opt.step(); self.warmup_step += 1
        if not torch.isfinite(loss): raise ValueError('Nonfinite warmup loss')
        return float(loss.detach())

    def reset(self):
        clip = TRAIN_IDS[int(self.rng.integers(len(TRAIN_IDS)))]
        rate = float(self.rng.uniform(.9, 1.1))
        phase = float(self.rng.uniform(0, max(0., self.env.references[clip].duration-.6)))
        self.observation = self.env.reset(clip, rate, phase)
        self.episodes += 1

    def collect(self, count=512):
        if self.env is None: self.env = MotionEnv()
        if self.observation is None: self.reset()
        rows = {k: [] for k in ('x', 'cx', 'raw', 'logp', 'reward', 'value', 'next_value', 'terminal', 'ended')}
        for _ in range(count):
            x = self.observation.copy(); cx = self.env.critic_observe(x)
            assert x.shape == (2301,) and cx.shape == (2471,)
            with torch.no_grad():
                mean = self.actor.latent_actions(torch.from_numpy(x)[None])
                raw = mean+self.std*torch.randn(mean.shape, generator=self.generator)
                logp = gaussian_log_prob(raw, mean, self.std)
                action = self.actor.expand_actions(raw.clamp(-1, 1))[0].numpy()
                value = self.critic(torch.from_numpy(cx)[None])[0, 0]
            next_x, reward, failed, finished = self.env.step(action)
            ended = failed or finished
            with torch.no_grad():
                next_value = 0. if ended else float(self.critic(torch.from_numpy(self.env.critic_observe(next_x))[None])[0, 0])
            for key, v in dict(x=x, cx=cx, raw=raw[0].numpy(), logp=float(logp), reward=reward,
                               value=float(value), next_value=next_value, terminal=ended, ended=ended).items():
                rows[key].append(v)
            self.returned += 1
            self.observation = next_x
            if ended:
                self.episode_rows.append({**self.env.stats, 'failed': failed, 'finished': finished,
                                          'seconds': float(self.env.data.time), **self.env.last_terms})
                self.reset()
        batch = {k: np.asarray(v, dtype=np.float32) for k, v in rows.items()}
        adv, targets = advantages(batch['reward'], batch['value'], batch['next_value'],
                                  batch['terminal'], batch['ended'], gamma=.99, lam=.95)
        batch['advantage'] = (adv-adv.mean())/(adv.std()+1e-8)
        batch['target'] = targets
        return {k: torch.from_numpy(v) for k, v in batch.items()}

    def optimize(self, batch):
        metrics = []
        n = len(batch['x'])
        stop_actor = False
        for _ in range(3):
            order = torch.randperm(n, generator=self.generator)
            for start in range(0, n, 128):
                idx = order[start:start+128]
                mean = self.actor.latent_actions(batch['x'][idx])
                objective, kl = clipped_objective(gaussian_log_prob(batch['raw'][idx], mean, self.std),
                                                   batch['logp'][idx], batch['advantage'][idx])
                ai = torch.randint(len(self.x), (32,), generator=self.generator)
                anchor = sum(losses(self.actor(self.x[ai]), self.y[ai]))
                actor_loss = objective+.05*anchor
                values = self.critic(batch['cx'][idx])[:, 0]
                value_loss = .5*(values-batch['target'][idx]).square().mean()
                if not all(torch.isfinite(v) for v in (actor_loss, value_loss, kl)):
                    raise ValueError('Nonfinite PPO objective')
                if float(kl.detach()) > .03: stop_actor = True
                if not stop_actor:
                    self.opt.zero_grad(set_to_none=True); actor_loss.backward()
                    nn.utils.clip_grad_norm_([p for p in self.actor.parameters() if p.requires_grad], 1.)
                    self.opt.step()
                self.vopt.zero_grad(set_to_none=True); value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.); self.vopt.step()
                metrics.append([float(v.detach()) for v in (actor_loss, value_loss, kl, anchor)])
        self.step += n
        return dict(zip(('actor_loss', 'value_loss', 'kl', 'walking_anchor'), np.mean(metrics, axis=0).tolist()))

    def checkpoint(self):
        return {**self.saved, 'algorithm': VERSION, 'config': self.actor.config, 'state_dict': self.actor.state_dict(),
                'critic': self.critic.state_dict(), 'optimizer': self.opt.state_dict(), 'value_optimizer': self.vopt.state_dict(),
                'rng': copy.deepcopy(self.rng.bit_generator.state), 'generator': self.generator.get_state(),
                'torch_rng': torch.get_rng_state(), 'step': self.step, 'returned': self.returned,
                'warmup_step': self.warmup_step, 'episodes': self.episodes,
                'resume_scope': 'Exact parameters/optimizers/RNG/counters; fresh physical episodes, not simulator continuation'}

    def restore(self, saved):
        if saved['algorithm'] != VERSION: raise ValueError('Wrong method')
        self.actor.load_state_dict(saved['state_dict']); self.critic.load_state_dict(saved['critic'])
        self.opt.load_state_dict(saved['optimizer']); self.vopt.load_state_dict(saved['value_optimizer'])
        self.rng.bit_generator.state = saved['rng']; self.generator.set_state(saved['generator'])
        torch.set_rng_state(saved['torch_rng'])
        for key in ('step', 'returned', 'warmup_step', 'episodes'): setattr(self, key, saved[key])
        self.observation = None


def load_anchors(root=QUAL):
    with np.load(root/'anchors.npz') as a:
        return tuple(torch.from_numpy(a[k].copy()) for k in ('x', 'y', 'encoded'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--seconds', type=float, default=1600.)
    args = parser.parse_args(); torch.set_num_threads(2)
    report = json.loads((QUAL/'report.json').read_text()); assert report['passed']
    for path, digest in report['source_sha256'].items(): assert sha256(Path(path)) == digest, path
    for name in ('initializer.pt', 'anchors.npz'): assert sha256(QUAL/name) == report['artifacts'][name]
    initial = torch.load(QUAL/'initializer.pt', map_location='cpu', weights_only=True)
    learner = Learner(initial, load_anchors())
    if args.resume:
        segment = json.loads((args.resume.parent/'result.json').read_text())
        assert not (args.resume.parent/'failure.json').exists() and not segment['completed_endpoint']
        assert sha256(args.resume) == segment['checkpoint_sha256']
        saved = torch.load(args.resume, map_location='cpu', weights_only=True)
        assert saved['qualification_sha256'] == sha256(QUAL/'report.json')
        learner.restore(saved)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); deadline = min(time.time()+args.seconds, float(os.environ.get('HUMAN_FLY_JOB_DEADLINE_EPOCH', 'inf'))-15)
    stop = False
    def request_stop(*_):
        nonlocal stop
        stop = True
    for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, request_stop)
    history = []
    def save():
        path = args.output/f'checkpoint-{learner.step:06}-warm{learner.warmup_step:05}.pt'
        atomic_save({**learner.checkpoint(), 'qualification_sha256': sha256(QUAL/'report.json')}, path)
        return path
    try:
        while learner.warmup_step < WARMUP and time.time() < deadline and not stop:
            loss = learner.warmup()
            if learner.warmup_step % 512 == 0:
                save(); print(json.dumps({'warmup_step': learner.warmup_step, 'loss': loss}), flush=True)
        while learner.warmup_step == WARMUP and learner.step < STEPS and time.time() < deadline-30 and not stop:
            batch = learner.collect(min(512, STEPS-learner.step)); metrics = learner.optimize(batch)
            row = {'step': learner.step, 'returned': learner.returned, 'elapsed_seconds': time.monotonic()-started, **metrics}
            history.append(row); print(json.dumps(row), flush=True)
            if learner.step % 4096 == 0: save()
        path = save()
        result = {'completed_endpoint': learner.step == STEPS and learner.warmup_step == WARMUP,
                  'steps': learner.step, 'returned': learner.returned, 'warmup_steps': learner.warmup_step,
                  'checkpoint': str(path), 'checkpoint_sha256': sha256(path), 'history': history,
                  'episodes': learner.episode_rows, 'elapsed_seconds': time.monotonic()-started,
                  'created_at': datetime.now(ZONE).isoformat(), 'scope': 'Native seven-motion pretraining; physical admission pending.'}
        (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    except BaseException as exc:
        path = save()
        if isinstance(exc, InvalidPhysics):
            np.savez_compressed(args.output/'invalid-state.npz', before=exc.before, after=exc.after, warnings=exc.warnings)
        (args.output/'failure.json').write_text(json.dumps({'error': repr(exc), 'steps': learner.step, 'returned': learner.returned,
                                                         'warmup_steps': learner.warmup_step, 'unselectable_checkpoint': str(path)})+'\n')
        raise


if __name__ == '__main__': main()
