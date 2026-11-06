"""Shared sequence fitting for fresh architecture controls; no online teacher."""
import copy

import numpy as np
import torch

VERSION = 'common-sequence-fit-v1'


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


class SequenceWindows:
    """Uniform episode/start sampling, with past context and right padding only.

    Caller supplies admitted episode arrays (possibly read-only memory maps),
    plus a sealed content fingerprint. Failed rows cannot enter this interface.
    """
    def __init__(self, episodes, fingerprint, context=32, targets=32):
        if not episodes or not fingerprint or context < 0 or targets < 1:
            raise ValueError('Require admitted contiguous sequences and fingerprint')
        for x, y in episodes:
            if x.ndim != 2 or x.shape[1] != 2304 or y.shape != (len(x), 138) or not len(x):
                raise ValueError('Wrong episode dimensions')
        self.episodes, self.fingerprint = episodes, fingerprint
        self.context, self.targets = context, targets

    def sample(self, generator, batch_size):
        length = self.context + self.targets
        x = np.zeros((batch_size, length, 2304), np.float32)
        y = np.zeros((batch_size, length, 138), np.float32)
        mask = np.zeros((batch_size, length), bool)
        selections = []
        for row in range(batch_size):
            episode = int(torch.randint(len(self.episodes), (), generator=generator))
            raw, target = self.episodes[episode]
            anchor = int(torch.randint(len(raw), (), generator=generator))
            start, stop = max(0, anchor-self.context), min(len(raw), anchor+self.targets)
            x[row, :stop-start] = raw[start:stop]
            y[row, :stop-start] = target[start:stop]
            mask[row, anchor-start:stop-start] = True
            selections.append((episode, start, anchor, stop))
        return (torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask), selections)


class CommonFit:
    """Identical optimizer, sequence sampler and physical-muscle loss for controls."""
    def __init__(self, actor, bank, *, device='cpu', batch_size=4, lr=3e-5,
                 sample_seed=61106001, pacer=None):
        self.actor = actor.to(device)
        self.bank, self.device, self.pacer = bank, device, pacer
        self.batch_size, self.lr = batch_size, lr
        self.generator = torch.Generator().manual_seed(sample_seed)
        self.optimizer = torch.optim.Adam(actor.parameters(), lr=lr, foreach=False)
        self.weights = torch.full((700,), 700/(2*600), device=device)
        self.weights[:100] = 700/(2*100)
        self.updates = self.target_frames = 0

    def update(self):
        from contextlib import nullcontext
        x, target, mask, selected = self.bank.sample(self.generator, self.batch_size)
        target_count = int(mask.sum())
        with self.pacer.block() if self.pacer is not None else nullcontext():
            predicted, _ = self.actor.sequence(x.to(self.device))
            expected = target.to(self.device)[..., self.actor.group_index]
            mask = mask.to(self.device)[..., None]
            action = ((predicted-expected).square()*self.weights*mask).sum()/(700*target_count)
            activation = ((torch.sigmoid(5*(predicted-.5))-torch.sigmoid(5*(expected-.5))).square()
                          * self.weights*mask).sum()/(700*target_count)
            loss = action+activation
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite shared supervised loss')
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1., error_if_nonfinite=True)
            self.optimizer.step()
            self.updates += 1
            self.target_frames += target_count
        return dict(update=self.updates, target_frames=self.target_frames, selections=selected,
                    action_mse=float(action.detach()), excitation_mse=float(activation.detach()),
                    gradient_norm=float(norm))

    def checkpoint(self):
        return dict(version=VERSION, config=copy.deepcopy(self.actor.config),
                    bank_sha256=self.bank.fingerprint, context=self.bank.context, targets=self.bank.targets,
                    batch_size=self.batch_size, lr=self.lr, device=self.device,
                    state_dict=cpu_copy(self.actor.state_dict()), optimizer=cpu_copy(self.optimizer.state_dict()),
                    generator=self.generator.get_state().clone(), torch_rng=torch.get_rng_state().clone(),
                    cuda_rng=torch.cuda.get_rng_state(0).clone() if self.device=='cuda:0' else None,
                    updates=self.updates, target_frames=self.target_frames)

    def restore(self, saved):
        expected = dict(version=VERSION, config=self.actor.config, bank_sha256=self.bank.fingerprint,
                        context=self.bank.context, targets=self.bank.targets, batch_size=self.batch_size,
                        lr=self.lr, device=self.device)
        for name, value in expected.items():
            if saved[name] != value:
                raise ValueError('Changed common fitting method: '+name)
        if not isinstance(saved['updates'], int) or saved['updates'] < 0 or saved['target_frames'] < 0:
            raise ValueError('Invalid fitting counters')
        parameters = dict(self.actor.named_parameters())
        current = self.actor.state_dict()
        if current.keys() != saved['state_dict'].keys():
            raise ValueError('Changed actor state fields')
        for name, value in saved['state_dict'].items():
            if not torch.isfinite(value).all():
                raise ValueError('Nonfinite actor state: '+name)
            if name not in parameters and not torch.equal(current[name].detach().cpu(), value.cpu()):
                raise ValueError('Changed fixed actor buffer: '+name)
        self.actor.load_state_dict(saved['state_dict'])
        # Optimizer restoration may otherwise alias the caller's CPU tensors.
        self.optimizer.load_state_dict(cpu_copy(saved['optimizer']))
        self.generator.set_state(saved['generator'])
        torch.set_rng_state(saved['torch_rng'])
        if self.device=='cuda:0':
            torch.cuda.set_rng_state(saved['cuda_rng'], 0)
        self.updates, self.target_frames = saved['updates'], saved['target_frames']
