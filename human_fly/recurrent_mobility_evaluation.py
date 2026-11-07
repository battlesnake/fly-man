"""Complete-endpoint-only recurrent evaluation adapter; native gate still required."""
import json
from pathlib import Path

import torch

from human_fly.recurrent_mobility_run import ROOT, SETTINGS, load_spec
from human_fly.task_replay import digest


class RecurrentMeanActor:
    """The recorder owns hidden state, starting with None once per physical case.

    There is no reset on command switches, and no hidden mutable actor cache that
    could accidentally leak activity between paired cases. Evaluation uses the
    deterministic mean, not the training exploration RNG.
    """
    def __init__(self, model):
        self.model = model

    def step(self, raw, hidden=None):
        if hidden is None:
            hidden = self.model.core.initial_state(raw.shape[0])
        mean, _, _, hidden = self.model.step(raw, hidden)
        return mean.tanh()[:, self.model.group_index], hidden


def require_complete(result, verified, *, spec_sha, result_sha):
    if (result.get('status') != 'complete' or result.get('failed') is not False
        or result.get('mode') != 'production' or result.get('spec_sha256') != spec_sha
        or verified.get('passed') is not True or verified.get('result_sha256') != result_sha
        or result.get('learning_decisions') != SETTINGS['learning_decisions']
        or result.get('updates') != 8192 or result.get('rollouts') != 512
        or result.get('partial_rows') != 0 or result.get('update_cursor') != 0):
        raise ValueError('Require the verified fixed complete recurrent endpoint')


def load_complete_actor(training):
    spec_path = ROOT/'spec.json'
    spec = load_spec(spec_path); training = Path(training)
    if training.parent.resolve() != (ROOT/'segments').resolve() or (training/'failure.json').exists():
        raise ValueError('Foreign or failed recurrent endpoint')
    result = json.loads((training/'result.json').read_text())
    verified = json.loads((training/'verified.json').read_text())
    require_complete(result, verified, spec_sha=digest(spec_path), result_sha=digest(training/'result.json'))
    for name, sha in result['checkpoint_artifacts'].items():
        if digest(training/name) != sha: raise ValueError(f'Changed checkpoint: {name}')
    saved = torch.load(training/'learner.pt', map_location='cpu', weights_only=True)
    if saved['mode'] != 'production' or saved['spec_sha256'] != digest(spec_path):
        raise ValueError('Engineering or foreign recurrent actor')
    if saved['learner']['updates'] != 8192 or saved['learner']['rows'] or saved['learner']['prepared'] is not None:
        raise ValueError('Incomplete recurrent optimizer')
    from scripts.train_recurrent_mobility import make_model
    model, _ = make_model(spec['settings'])
    model.load_checked(saved['learner']); model.eval()
    # Never use final training hidden state to initialize a development case.
    return RecurrentMeanActor(model), result, spec
