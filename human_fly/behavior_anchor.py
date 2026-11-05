"""Preserve initializer actions on separate, physically visited training states."""
import json
from pathlib import Path
import numpy as np
import torch

from human_fly.stage0 import sha256


def load_behavior_anchor(path, observation_dim, action_dim):
    path=Path(path)
    metadata=json.loads(path.with_suffix('.json').read_text())
    if metadata.get('format')!='initializer-behavior-v1' or metadata.get('data_sha256')!=sha256(path):
        raise ValueError('Invalid or modified initializer behavior archive')
    if sha256(Path(metadata['checkpoint']))!=metadata['checkpoint_sha256']:
        raise ValueError('Initializer checkpoint no longer matches behavior provenance')
    with np.load(path) as archive:
        x=archive['observations'].astype(np.float32,copy=False)
        y=archive['actions'].astype(np.float32,copy=False)
    if x.ndim!=2 or y.ndim!=2 or x.shape!=(metadata['rows'],observation_dim) or y.shape!=(len(x),action_dim):
        raise ValueError('Behavior anchor dimensions differ from the actor')
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Behavior archive must contain finite training rows')
    if sum(e['rows'] for e in metadata['episodes'])!=len(x):
        raise ValueError('Behavior provenance row counts disagree')
    return torch.from_numpy(x),torch.from_numpy(y),metadata


def behavior_kl(predicted, target, std):
    """Equal-variance Gaussian KL in independent controller command dimensions."""
    if not np.isfinite(std) or std<=0:
        raise ValueError('A positive finite behavior scale is required')
    if predicted.shape!=target.shape or predicted.ndim!=2:
        raise ValueError('Behavior targets must match independent command outputs')
    return .5*((predicted-target)/std).square().sum(-1).mean()


def actor_parameters(policy, scope):
    if scope not in ('all','decoder','balance_encoder','impact_decoder','stability_decoder','coordinate_decoder') or (scope!='all' and getattr(policy,scope,None) is None):
        raise ValueError('Unsupported actor adaptation scope')
    selected=[]
    for name,parameter in policy.named_parameters():
        enabled=scope=='all' or name.startswith(scope+'.')
        parameter.requires_grad_(enabled)
        if enabled: selected.append(parameter)
    if not selected: raise ValueError('Actor adaptation must train at least one parameter')
    return selected


def soft_command_prior(predicted, target):
    """Weak per-command prior for the separately declared stability experiment."""
    if predicted.ndim!=2 or predicted.shape!=target.shape:
        raise ValueError('Command prior requires matching batch/command dimensions')
    return .01*((predicted-target)/.05).square().mean()
