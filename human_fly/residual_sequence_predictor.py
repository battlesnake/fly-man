"""Known current-velocity output shortcut; analysis only, never a motor actor."""
from pathlib import Path

import torch

from human_fly.load_sequence_predictor import LoadSequenceModel
from human_fly.transition_sequence_predictor import TransitionSequencePredictor, dataset as previous_dataset, DATA, feature
from human_fly.short_predictor import ShortPredictor, VERSION as BASE_VERSION

ROOT = Path('artifacts/dynamics/residual-sequence-predictor-20261106')
QUAL = Path('artifacts/verification/residual-sequence-predictor-20261106')
VERSION = 'current-velocity-residual-load-sequence-predictor-v1'
SAMPLER = 'recorded32-intervention32-equal-mixture-normalization-v1'
RULE = 'world-calcn-h-times-v0-original-loss-scale-zero-residual-mean-v1'
VELOCITY = [2347, 2348, 2349, 2361, 2362, 2363]


def dataset():
    rows, norms, metadata = previous_dataset()
    return rows, norms, {**metadata, 'heel_output_rule': RULE}


class ResidualSequenceModel(LoadSequenceModel):
    def __init__(self, norms):
        super().__init__()
        self.register_buffer('velocity_mean', torch.from_numpy(norms['x_mean'][VELOCITY].copy()))
        self.register_buffer('velocity_std', torch.from_numpy(norms['x_std'][VELOCITY].copy()))
        self.register_buffer('output_mean', torch.from_numpy(norms['y_mean'].reshape(10, 9).copy()))
        self.register_buffer('output_std', torch.from_numpy(norms['y_std'].reshape(10, 9).copy()))
        self.register_buffer('horizons', torch.arange(1, 11, dtype=torch.float32)*.02)

    def offset(self, x):
        velocity = x[:, VELOCITY]*self.velocity_std + self.velocity_mean
        baseline = self.horizons[None, :, None]*velocity[:, None, :]
        heel = (baseline-self.output_mean[None, :, :6])/self.output_std[None, :, :6]
        return torch.cat([heel, torch.zeros_like(heel[:, :, :3])], dim=-1).reshape(-1, 90)

    def both(self, x):
        residual, load = super().both(x)
        return residual+self.offset(x), load


class ResidualSequencePredictor(TransitionSequencePredictor):
    def __init__(self, rows, norms, metadata):
        assert torch.__version__ == '2.10.0+cpu' and torch.version.cuda is None
        self.rows = rows; self.norms = norms; self.metadata = metadata; self.updates = 0
        self.models = []; self.optimizers = []; self.generators = []
        for seed in (56001, 56002, 56003):
            torch.manual_seed(seed)
            model = ResidualSequenceModel(norms)
            self.models.append(model)
            self.optimizers.append(torch.optim.Adam(model.parameters(), lr=3e-4))
            self.generators.append(torch.Generator().manual_seed(seed+100))
        self.x = torch.from_numpy(rows['fit']['x']); self.y = torch.from_numpy(rows['fit']['y'])
        self.load = torch.from_numpy(rows['fit']['load']); self.load_mask = torch.from_numpy(rows['fit']['load_mask'])

    def checkpoint(self):
        return {**super().checkpoint(), 'algorithm': VERSION}

    def restore(self, saved):
        if saved.get('algorithm') != VERSION or saved.get('sampler') != SAMPLER:
            raise ValueError('Changed velocity-residual method')
        if len(saved.get('models', [])) != 3:
            raise ValueError('Changed ensemble')
        for model, state in zip(self.models, saved['models']):
            for name, expected in model.named_buffers():
                actual = state.get(name)
                if not isinstance(actual, torch.Tensor) or not torch.equal(actual, expected):
                    raise ValueError('Changed fixed velocity reconstruction')
        ShortPredictor.restore(self, {**saved, 'algorithm': BASE_VERSION})
