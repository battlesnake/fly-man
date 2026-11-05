"""Transition-weighted auxiliary load loss; analysis only, never a motor actor."""
from pathlib import Path

import torch
from torch.nn import functional as F

from human_fly.state_sequence_predictor import StateSequencePredictor, dataset as previous_dataset, DATA, feature
from human_fly.load_sequence_predictor import AUX_WEIGHT
from human_fly.short_predictor import ShortPredictor, VERSION as BASE_VERSION, TARGET

ROOT = Path('artifacts/dynamics/transition-sequence-predictor-20261105')
QUAL = Path('artifacts/verification/transition-sequence-predictor-20261105')
VERSION = 'transition-weighted-load-sequence-predictor-v1'
SAMPLER = 'recorded32-intervention32-equal-mixture-normalization-v1'
TRANSITION_WEIGHT = 4.


def dataset():
    rows, norms, metadata = previous_dataset()
    return rows, norms, {**metadata, 'load_transition_weight': TRANSITION_WEIGHT,
                        'load_transition_rule': 'both-adjacent-labelled-change-first-censored-weight-sum-normalization-v1'}


def transition_weights(labels, mask):
    assert labels.shape == mask.shape and labels.ndim == 3 and mask.dtype == torch.bool
    selected = labels[mask]
    if not torch.isfinite(selected).all() or not ((selected == 0) | (selected == 1)).all():
        raise ValueError('Invalid labelled load state')
    # Missing labels are never loaded/unloaded states or transition observations.
    transitions = mask[:, 1:] & mask[:, :-1] & (labels[:, 1:] != labels[:, :-1])
    weights = torch.ones_like(labels)
    weights[:, 1:] += (TRANSITION_WEIGHT - 1) * transitions
    return weights * mask


def transition_load_loss(logits, labels, mask):
    assert logits.shape == labels.shape == mask.shape
    weights = transition_weights(labels, mask)
    if not mask.any():
        return logits.sum() * 0
    selected_weights = weights[mask]
    losses = F.binary_cross_entropy_with_logits(logits[mask], labels[mask], reduction='none')
    return (losses * selected_weights).sum() / selected_weights.sum()


class TransitionSequencePredictor(StateSequencePredictor):
    def update(self):
        if self.updates >= TARGET:
            raise ValueError('Fixed endpoint complete')
        physical_losses, contact_losses = [], []
        boundary = self.metadata['original_fit_windows']
        for model, optimizer, generator in zip(self.models, self.optimizers, self.generators):
            idx = torch.cat([torch.randint(boundary, (32,), generator=generator),
                             boundary + torch.randint(len(self.x) - boundary, (32,), generator=generator)])
            prediction, logits = model.both(self.x[idx])
            physical = (prediction - self.y[idx]).square().mean()
            contact = transition_load_loss(logits, self.load[idx], self.load_mask[idx])
            loss = physical + AUX_WEIGHT * contact
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite prediction loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            physical_losses.append(float(physical.detach()))
            contact_losses.append(float(contact.detach()))
        self.updates += 1
        return dict(iteration=self.updates, member_updates=3*self.updates, member_mse=physical_losses,
                    member_load_bce=contact_losses, mixture_counts=[32,32])

    def checkpoint(self):
        return {**super().checkpoint(), 'algorithm': VERSION}

    def restore(self, saved):
        if saved.get('algorithm') != VERSION or saved.get('sampler') != SAMPLER:
            raise ValueError('Changed transition-weighted method')
        ShortPredictor.restore(self, {**saved, 'algorithm': BASE_VERSION})
