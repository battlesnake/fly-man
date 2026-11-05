"""Explicit current-state balance inputs for the phase-free graph actor."""
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from human_fly.free_balance_features import BalanceFeatures, VERSION as FEATURE_VERSION
from human_fly.student_coverage_fit import StudentCoverageFit, VERSION as BASE_VERSION, TARGET
from human_fly.student_coverage_fit import data as base_data
from human_fly.imitation import checkpoint_policy
from human_fly.stage0 import sha256
from human_fly.teacher_distillation import TeacherWorld

VERSION = 'free-body-explicit-balance-cpu-v1'
ROOT = Path('artifacts/repertoire/free-balance-fit-20261105')
QUAL = Path('artifacts/verification/free-balance-fit-20261105')
ARCHIVE = Path('artifacts/verification/free-balance-archive-20261105')
ARCHIVE_SHA = 'a9779d2a4b8d4723934315094fe5e4e2191de3c1d534583bb1f3718dfebf7e2a'
BASE_DIM = 2304


def archive():
    report = json.loads((ARCHIVE/'report.json').read_text())
    assert report['passed'] and report['total_rows'] == 16000 and report['invariance_checks'] == 12
    assert report['version'] == FEATURE_VERSION and not (ARCHIVE/'failure.json').exists()
    assert sha256(ARCHIVE/'features.npz') == report['archive_sha256'] == ARCHIVE_SHA
    for path, digest in report['source_sha256'].items():
        assert sha256(Path(path)) == digest, path
    with np.load(ARCHIVE/'features.npz') as saved:
        arrays = {key: saved[key].copy() for key in ('original', 'noisy', 'student', 'mean', 'std')}
    return arrays, report


def standardize(raw, arrays):
    raw = np.asarray(raw, dtype=np.float32)
    assert raw.shape[-1] == 16 and np.isfinite(raw).all()
    return np.clip((raw-arrays['mean'])/arrays['std'], -10, 10).astype(np.float32)


def data():
    bank, noise, noise_sha, student, student_sha, provenance = base_data()
    arrays, report = archive()
    assert student_sha == report['student_report_sha256'] and noise_sha == report['noisy_report_sha256']
    assert sha256(Path('artifacts/repertoire/feedback-distillation-20261105/teacher-bank.json')) == report['original_report_sha256']
    for row in report['sources']:
        assert sha256(Path(row['path'])) == row['sha256'], row['path']
    augmented = []
    for name, source in zip(('original', 'noisy', 'student'), (bank, noise, student)):
        extra = torch.from_numpy(standardize(arrays[name], arrays))
        assert extra.shape == (len(source[0]), 16)
        augmented.append((torch.cat((source[0], extra), dim=1), source[1]))
    return augmented[0], augmented[1], noise_sha, augmented[2], student_sha, provenance


class SplitBalanceEncoder(nn.Linear):
    """Keep the original dot-product shape at zero new weights."""
    def forward(self, observation):
        return (F.linear(observation[:, :BASE_DIM].contiguous(),
                         self.weight[:, :BASE_DIM].contiguous(), self.bias)
                + F.linear(observation[:, BASE_DIM:].contiguous(),
                           self.weight[:, BASE_DIM:].contiguous(), None))


def load_actor(saved, backend='compiled'):
    if (saved.get('feature_version') != FEATURE_VERSION or saved.get('balance_archive_sha256') != ARCHIVE_SHA
            or saved['config']['observation_dim'] != BASE_DIM+16):
        raise ValueError('Wrong balance observation interface or normalization')
    actor = checkpoint_policy(saved, backend=backend)
    # No new graph operator or bypass; split only the sensory matrix product.
    with torch.random.fork_rng(devices=[]):
        encoder = SplitBalanceEncoder(BASE_DIM+16, actor.encoder.out_features)
    encoder.load_state_dict(actor.encoder.state_dict())
    actor.encoder = encoder
    return actor


class FreeBalanceFit(StudentCoverageFit):
    def __init__(self, bank, noise, noise_sha, student, student_sha):
        super().__init__(bank, noise, noise_sha, student, student_sha)
        initial = copy.deepcopy(self.initial)
        initial['config']['observation_dim'] = BASE_DIM+16
        weight = initial['state_dict']['encoder.weight']
        initial['state_dict']['encoder.weight'] = torch.cat((weight, torch.zeros(weight.shape[0], 16)), dim=1)
        initial.update(feature_version=FEATURE_VERSION, balance_archive_sha256=ARCHIVE_SHA)
        self.actor = load_actor(initial)
        for name, parameter in self.actor.named_parameters():
            parameter.requires_grad_(name.startswith(('encoder.', 'decoder.')) or name in ('raw_gain', 'bias'))
        self.optimizer = torch.optim.Adam([p for p in self.actor.parameters() if p.requires_grad], lr=3e-5)

    def checkpoint(self):
        return {**super().checkpoint(), 'algorithm': VERSION, 'feature_version': FEATURE_VERSION,
                'balance_archive_sha256': ARCHIVE_SHA, 'encoder_rule': 'split2304-plus16-v1',
                'scope': 'Fresh fixed16384 explicit physical-balance input fit; no intermediate selection.'}

    def restore(self, saved):
        if (saved.get('algorithm') != VERSION or saved.get('feature_version') != FEATURE_VERSION
                or saved.get('balance_archive_sha256') != ARCHIVE_SHA
                or saved.get('encoder_rule') != 'split2304-plus16-v1'
                or saved.get('config') != self.actor.config):
            raise ValueError('Changed balance method, observation layout or normalization')
        super().restore({**saved, 'algorithm': BASE_VERSION})


class BalanceWorld(TeacherWorld):
    def __init__(self):
        super().__init__()
        self.balance_sensor = BalanceFeatures(self.model)
        self.balance_arrays, _ = archive()

    def observe(self):
        base = super().observe()
        extra = standardize(self.balance_sensor.sample(self.data), self.balance_arrays)
        return np.r_[base, extra].astype(np.float32)
