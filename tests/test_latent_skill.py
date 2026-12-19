"""Unit tests for the Frozen-graph-bal4 + Deadzone-Gated Mocap Skill Basis
(`skill_dim > 0`) FlyWire connectome student."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse
import torch

from human_fly.common_students import CommonStudent, causal_delta_step
from human_fly.connectome import PROCESSED
from human_fly.imitation_baseline import SPLIT
from scripts.eval_student import load_student


class TestLatentSkillStudent(unittest.TestCase):
    def test_zero_calm_parity_and_roundtrip(self):
        base = load_student('artifacts/claude/bc/graph-bal4/checkpoint.pt')
        matrix = sparse.load_npz(PROCESSED / 'incoming_l2.npz')
        groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        with np.load(SPLIT / 'normalization.npz') as norm:
            s_sparse = CommonStudent(
                'graph', groups, norm['mean'], norm['variance'],
                seed=base.config['seed'], matrix=matrix, graph_arithmetic='sparse',
                temporal_mode='causal_delta_v1', skill_dim=24, skill_hidden=128,
            )
            s_dense = CommonStudent(
                'graph', groups, norm['mean'], norm['variance'],
                seed=base.config['seed'], matrix=matrix, graph_arithmetic='dense',
                temporal_mode='causal_delta_v1', skill_dim=24, skill_hidden=128,
            )
        s_sparse.load_state_dict(base.state_dict(), strict=False)
        s_sparse.core.skill_vel6_mean.copy_(s_sparse.mean[86:92])
        s_sparse.core.skill_vel6_scale.copy_(s_sparse.scale[86:92])
        s_sparse.core.skill_gate_thresh.fill_(1.10)
        torch.nn.init.orthogonal_(s_sparse.core.skill_basis.weight, gain=1.0)
        torch.nn.init.normal_(s_sparse.core.skill_proposer[-1].weight, std=0.2)
        s_sparse.eval()

        # Calm synthetic state near mean (zero velocity error, upright): gate MUST be exact 0.0 -> 0.0 diff vs graph-bal4!
        raw_calm = torch.zeros((4, 2304), dtype=torch.float32)
        raw_calm[:, :2289] = s_sparse.mean
        raw_calm[:, 1] = 1.0  # heading +X
        raw_calm[:, 4] = 1.0  # left +Y
        raw_calm[:, 86] = 1.0  # vx = 1.0 m/s
        raw_calm[:, 87:92] = 0.0
        raw_calm[:, 2301] = 1.0  # cmd_vx = 1.0 m/s
        raw_calm[:, 2302] = 0.0  # cmd_vy = 0.0 m/s

        with torch.no_grad():
            y_base, _ = base.step(raw_calm)
            y_skill, mem = s_sparse.step(raw_calm, None)
            max_calm_err = float((y_base - y_skill).abs().max())
        self.assertEqual(max_calm_err, 0.0, f'Expected exact 0.0 calm parity vs graph-bal4, got {max_calm_err}')

        # Shoved state (vy = 1.35 m/s): gate > 0 -> non-zero FlyWire skill injection, sparse == dense!
        raw_shove = raw_calm.clone()
        raw_shove[:, 87] = 1.35
        s_dense.load_state_dict(s_sparse.state_dict(), strict=True)
        s_dense.eval()
        with torch.no_grad():
            y_sp, _ = s_sparse.step(raw_shove, mem)
            y_dn, _ = s_dense.step(raw_shove, mem)
            y_b2, _ = base.step(raw_shove)
        self.assertGreater(float((y_sp - y_b2).abs().max()), 1e-4, 'Expected skill basis to activate on severe shove')
        self.assertLess(float((y_sp - y_dn).abs().max()), 1e-5, 'Sparse and dense compiled FlyWire graphs must match')

        # Round-trip save & load via eval_student.load_student
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / 'test-skill.pt'
            save_cfg = dict(s_sparse.config, graph_arithmetic='sparse')
            torch.save(dict(learner=dict(config=save_cfg, state_dict=s_sparse.state_dict())), ckpt)
            reloaded = load_student(str(ckpt))
            with torch.no_grad():
                y_rel, _ = reloaded.step(raw_shove, mem)
            self.assertLess(float((y_rel - y_sp).abs().max()), 1e-6)

    def test_skill_version_4_omni_parity_and_roundtrip(self):
        base = load_student('artifacts/claude/bc/graph-bal4/checkpoint.pt')
        matrix = sparse.load_npz(PROCESSED / 'incoming_l2.npz')
        groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        with np.load(SPLIT / 'normalization.npz') as norm:
            s_sparse = CommonStudent(
                'graph', groups, norm['mean'], norm['variance'],
                seed=base.config['seed'], matrix=matrix, graph_arithmetic='sparse',
                temporal_mode='causal_delta_v1', skill_dim=36, skill_hidden=160, skill_version=4,
            )
            s_dense = CommonStudent(
                'graph', groups, norm['mean'], norm['variance'],
                seed=base.config['seed'], matrix=matrix, graph_arithmetic='dense',
                temporal_mode='causal_delta_v1', skill_dim=36, skill_hidden=160, skill_version=4,
            )
        s_sparse.load_state_dict(base.state_dict(), strict=False)
        s_sparse.core.skill_gate_thresh.fill_(1.15)
        s_sparse.core.skill_max_amp.fill_(5.0)
        torch.nn.init.orthogonal_(s_sparse.core.skill_basis.weight, gain=1.0)
        torch.nn.init.normal_(s_sparse.core.skill_proposer[-1].weight, std=0.2)
        s_sparse.eval()

        # Calm state: heading +X, upright (r21=1.0), vx=1.0, feet centered under pelvis -> instab < 1.15 -> exact 0.0 diff!
        raw_calm = torch.zeros((4, 2304), dtype=torch.float32)
        raw_calm[:, :2289] = s_sparse.mean
        raw_calm[:, 1:7] = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        raw_calm[:, 86] = 1.0
        raw_calm[:, 87:92] = 0.0
        raw_calm[:, 2277:2283] = torch.tensor([0.05, -0.08, -0.92, 0.05, 0.08, -0.92])
        raw_calm[:, 2301] = 1.0
        raw_calm[:, 2302] = 0.0

        with torch.no_grad():
            y_base, _ = base.step(raw_calm)
            y_skill, mem = s_sparse.step(raw_calm, None)
            max_calm_err = float((y_base - y_skill).abs().max())
        self.assertEqual(max_calm_err, 0.0, f'Expected exact 0.0 calm parity in v4, got {max_calm_err}')

        # Test all 3 mixed failure triggers: (0) yaw spin, (1) zero-momentum lateral XCoM offset, (2) backward velocity
        raw_mixed = raw_calm.clone()
        # Row 0: pure push-induced yaw (40 deg right yaw + wz = -2.2 rad/s, upright, vx=1.0)
        c40, s40 = 0.766044, -0.642788
        raw_mixed[0, 1:7] = torch.tensor([c40, -s40, s40, c40, 0.0, 1.0])
        raw_mixed[0, 91] = -2.2
        # Row 1: momentum-drained outward sideways XCoM offset outside right stance foot (vx=0.55, vy=-0.05, COM 0.16m right of right foot)
        raw_mixed[1, 86] = 0.55
        raw_mixed[1, 87] = -0.05
        raw_mixed[1, 2277:2283] = torch.tensor([0.0, 0.16, -0.95, 0.0, 0.28, -0.85])
        # Row 2: backward shove (vx = -0.45 m/s, upright)
        raw_mixed[2, 86] = -0.45

        s_dense.load_state_dict(s_sparse.state_dict(), strict=True)
        s_dense.eval()
        with torch.no_grad():
            y_sp, _ = s_sparse.step(raw_mixed[:3], mem[:3])
            y_dn, _ = s_dense.step(raw_mixed[:3], mem[:3])
            y_b2, _ = base.step(raw_mixed[:3])
        for row_i, label in enumerate(('yaw_spin', 'zero_mom_xcom_lat', 'backward_shove')):
            diff_i = float((y_sp[row_i] - y_b2[row_i]).abs().max())
            self.assertGreater(diff_i, 1e-4, f'Expected v4 skill gate to open on {label}, got diff={diff_i}')
        self.assertLess(float((y_sp - y_dn).abs().max()), 1e-5, 'Sparse and dense v4 FlyWire graphs must match')

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / 'test-skill-v4.pt'
            save_cfg = dict(s_sparse.config, graph_arithmetic='sparse')
            torch.save(dict(learner=dict(config=save_cfg, state_dict=s_sparse.state_dict())), ckpt)
            reloaded = load_student(str(ckpt))
            self.assertEqual(reloaded.core.skill_version, 4)
            with torch.no_grad():
                y_rel, _ = reloaded.step(raw_mixed[:3], mem[:3])
            self.assertLess(float((y_rel - y_sp).abs().max()), 1e-6)

    def test_skill_version_5_recovery_decoder_parity_and_roundtrip(self):
        base = load_student('artifacts/claude/bc/graph-bal4/checkpoint.pt')
        matrix = sparse.load_npz(PROCESSED / 'incoming_l2.npz')
        groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        with np.load(SPLIT / 'normalization.npz') as norm:
            s_sparse = CommonStudent(
                'graph', groups, norm['mean'], norm['variance'],
                seed=base.config['seed'], matrix=matrix, graph_arithmetic='sparse',
                temporal_mode='causal_delta_v1', skill_dim=48, skill_hidden=192, skill_version=5,
            )
            s_dense = CommonStudent(
                'graph', groups, norm['mean'], norm['variance'],
                seed=base.config['seed'], matrix=matrix, graph_arithmetic='dense',
                temporal_mode='causal_delta_v1', skill_dim=48, skill_hidden=192, skill_version=5,
            )
        s_sparse.load_state_dict(base.state_dict(), strict=False)
        s_sparse.core.skill_gate_thresh.fill_(1.20)
        s_sparse.core.skill_max_amp.fill_(5.0)

        # At init (skill_proposer[-1]==0 and recovery_decoder==0), even shoved states preserve graph-bal4 (except >6.0 tetanic clamp)!
        raw_calm = torch.zeros((2, 2304), dtype=torch.float32)
        raw_calm[:, :2289] = s_sparse.mean
        raw_calm[:, 1:7] = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        raw_calm[:, 86] = 1.0
        raw_calm[:, 2277:2283] = torch.tensor([0.05, -0.08, -0.92, 0.05, 0.08, -0.92])
        raw_calm[:, 2301] = 1.0

        # Non-zero weights in both skill_basis/proposer AND recovery_decoder: calm diff MUST still be exact 0.0!
        torch.nn.init.orthogonal_(s_sparse.core.skill_basis.weight, gain=2.0)
        torch.nn.init.normal_(s_sparse.core.skill_proposer[-1].weight, std=0.2)
        torch.nn.init.normal_(s_sparse.core.recovery_decoder.weight, std=0.15)
        s_sparse.eval()
        with torch.no_grad():
            y_base, _ = base.step(raw_calm)
            y_skill, mem = s_sparse.step(raw_calm, None)
        self.assertEqual(float((y_base - y_skill).abs().max()), 0.0)

        raw_shove = raw_calm.clone()
        raw_shove[:, 86] = -0.60  # backward shove
        s_dense.load_state_dict(s_sparse.state_dict(), strict=True)
        s_dense.eval()
        with torch.no_grad():
            y_sp, _ = s_sparse.step(raw_shove, mem)
            y_dn, _ = s_dense.step(raw_shove, mem)
            y_b2, _ = base.step(raw_shove)
        self.assertGreater(float((y_sp - y_b2).abs().max()), 1e-2)
        self.assertLess(float((y_sp - y_dn).abs().max()), 1e-5)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / 'test-skill-v5.pt'
            save_cfg = dict(s_sparse.config, graph_arithmetic='sparse')
            torch.save(dict(learner=dict(config=save_cfg, state_dict=s_sparse.state_dict())), ckpt)
            reloaded = load_student(str(ckpt))
            self.assertEqual(reloaded.core.skill_version, 5)
            self.assertIsNotNone(reloaded.core.recovery_decoder)
            with torch.no_grad():
                y_rel, _ = reloaded.step(raw_shove, mem)
            self.assertLess(float((y_rel - y_sp).abs().max()), 1e-6)

    def test_skill_version_7_fast_gate_and_unsat_bounds(self):
        base = load_student('artifacts/claude/bc/graph-bal4/checkpoint.pt')
        matrix = sparse.load_npz(PROCESSED / 'incoming_l2.npz')
        groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        with np.load(SPLIT / 'normalization.npz') as norm:
            s_sparse = CommonStudent(
                'graph', groups, norm['mean'], norm['variance'],
                seed=base.config['seed'], matrix=matrix, graph_arithmetic='sparse',
                temporal_mode='causal_delta_v1', skill_dim=48, skill_hidden=192, skill_version=7,
            )
            s_dense = CommonStudent(
                'graph', groups, norm['mean'], norm['variance'],
                seed=base.config['seed'], matrix=matrix, graph_arithmetic='dense',
                temporal_mode='causal_delta_v1', skill_dim=48, skill_hidden=192, skill_version=7,
            )
        s_sparse.load_state_dict(base.state_dict(), strict=False)
        s_sparse.core.skill_gate_thresh.fill_(1.25)
        s_sparse.core.skill_gate_scale.fill_(0.55)
        s_sparse.core.skill_max_amp.fill_(5.0)
        torch.nn.init.orthogonal_(s_sparse.core.skill_basis.weight, gain=2.5)
        torch.nn.init.normal_(s_sparse.core.skill_proposer[-1].weight, std=0.3)
        # Deliberately test extreme recovery_decoder weights (std=5.0) to prove v7 NEVER saturates |u| > 2.0 at g=1!
        torch.nn.init.normal_(s_sparse.core.recovery_decoder.weight, std=5.0)
        s_sparse.eval()

        raw_calm = torch.zeros((2, 2304), dtype=torch.float32)
        raw_calm[:, :2289] = s_sparse.mean
        raw_calm[:, 1:7] = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        raw_calm[:, 86] = 1.0
        raw_calm[:, 2277:2283] = torch.tensor([0.05, -0.08, -0.92, 0.05, 0.08, -0.92])
        raw_calm[:, 2301] = 1.0

        with torch.no_grad():
            y_base, _ = base.step(raw_calm)
            y_skill, mem = s_sparse.step(raw_calm, None)
        self.assertEqual(float((y_base - y_skill).abs().max()), 0.0, 'v7 calm gate=0 must be bit-identical to graph-bal4')

        # Early deceleration trigger (vx = +0.55 m/s -> slow_instab = (0.675 - 0.55)/0.08 = 1.56 > 1.25; v6 missed this!)
        # and upper-body shoulder impact trigger (ub_vel > 12.6 on cols 122:171)!
        raw_early = raw_calm.clone()
        raw_early[0, 86] = 0.55
        raw_early[1, 130:146] = s_sparse.mean[130:146] + 3.5 * s_sparse.scale[130:146]
        s_dense.load_state_dict(s_sparse.state_dict(), strict=True)
        s_dense.eval()
        with torch.no_grad():
            y_sp, _ = s_sparse.step(raw_early, mem)
            y_dn, _ = s_dense.step(raw_early, mem)
            y_b2, _ = base.step(raw_early)
            nx_full = s_sparse.normalize(raw_early)
            ro_full = s_sparse.core.graph_features(nx_full, force_open_gate=True)
            u_full = s_sparse.core.base_commands_pre_tanh(nx_full, ro_full, sk_gate=torch.ones((2, 1)))
        self.assertGreater(float((y_sp[0] - y_b2[0]).abs().max()), 1e-2, 'v7 must wake up at vx=0.55 m/s')
        self.assertGreater(float((y_sp[1] - y_b2[1]).abs().max()), 1e-2, 'v7 must wake up on shoulder impact velocity')
        self.assertLess(float((y_sp - y_dn).abs().max()), 1e-5, 'v7 sparse and dense FlyWire graphs must match')
        self.assertLessEqual(float(u_full.abs().max()), 1.70, 'v7 pre-tanh logits at gate=1 must stay strictly unsaturated (<= 1.70)')


if __name__ == '__main__':
    unittest.main()
