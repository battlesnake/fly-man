"""Same coverage fit with learned neuron excitability and positive gain."""
from pathlib import Path

import torch

from human_fly.coverage_cpu_fit import CoverageCPUFit, VERSION as BASE_VERSION
from human_fly.coverage_cpu_fit import DATA, TARGET, data

VERSION = 'free-body-intrinsic-coverage-cpu-v1'
RULE = 'encoder-decoder-neuron-gain-bias-v1'
ROOT = Path('artifacts/repertoire/intrinsic-graph-fit-20261105')
QUAL = Path('artifacts/verification/intrinsic-graph-fit-20261105')


class IntrinsicGraphFit(CoverageCPUFit):
    def __init__(self, bank, coverage, coverage_sha):
        super().__init__(bank, coverage, coverage_sha)
        for name, parameter in self.actor.named_parameters():
            parameter.requires_grad_(name.startswith(('encoder.', 'decoder.')) or name in ('raw_gain', 'bias'))
        self.optimizer = torch.optim.Adam(
            [p for p in self.actor.parameters() if p.requires_grad], lr=3e-5)

    def checkpoint(self):
        return {**super().checkpoint(), 'algorithm': VERSION,
                'trainable_rule': RULE,
                'scope': 'Fixed 16384-update intrinsic graph coverage fit; no intermediate selection.'}

    def restore(self, saved):
        if saved.get('algorithm') != VERSION or saved.get('trainable_rule') != RULE:
            raise ValueError('Changed intrinsic graph method/trainable rule')
        # Parent validates all unchanged data/device/counter fields and restores
        # the new optimizer's full parameter set. Never alter the saved artifact.
        super().restore({**saved, 'algorithm': BASE_VERSION})
