"""Unit tests for BatchedPopulationGraph exact multi-candidate FlyWire parity."""
import json
from pathlib import Path
import unittest

import numpy as np
from scipy import sparse
import torch

from human_fly.common_students import CommonStudent
from human_fly.connectome import PROCESSED
from scripts.gpu_warp_cem import BatchedPopulationGraph, build_pop_params, sample_perturbation


class WarpCemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix = sparse.load_npz(PROCESSED / 'incoming_l2.npz')
        cls.groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        rng = np.random.default_rng(7)
        cls.mean = rng.standard_normal(2289).astype(np.float32) * 0.1
        cls.var = np.ones(2289, dtype=np.float32)

    def test_population_candidate_zero_and_perturbed_match_individual_students(self):
        student = CommonStudent(
            'graph', self.groups, self.mean, self.var, seed=19,
            matrix=self.matrix, graph_arithmetic='dense', temporal_mode='causal_delta_v1',
        )
        with torch.no_grad():
            student.core.temporal_encoder.weight.normal_(0.0, 0.03)
        student.eval()

        pop_graph = BatchedPopulationGraph(student)
        center = pop_graph.base_vector()
        gen = torch.Generator().manual_seed(101)
        deltas = [sample_perturbation(center, None, gen, torch.device('cpu')) for _ in range(2)]
        pop_params = build_pop_params(center, deltas, sigma=0.05, lookahead=None)  # P = 5

        e_cnt = 3
        p_cnt = 5
        raw_e = torch.randn((e_cnt, 2304))
        raw_pe = raw_e.repeat(p_cnt, 1)  # candidate-major tiling: (P, E, 2304)

        # Step 1 & Step 2 to test causal_delta_v1 memory propagation too!
        actions_1, mem_1 = pop_graph.forward_population(raw_pe, pop_params, memory=None)
        raw_e2 = raw_e + 0.1 * torch.randn_like(raw_e)
        raw_pe2 = raw_e2.repeat(p_cnt, 1)
        actions_2, _ = pop_graph.forward_population(raw_pe2, pop_params, memory=mem_1)

        # Candidate 0 (rows 0..e_cnt) must match unperturbed `student.step`
        s_act1, s_mem1 = student.step(raw_e, None)
        s_act2, _ = student.step(raw_e2, s_mem1)
        self.assertLess(float((actions_1[:e_cnt] - s_act1).abs().max()), 1e-5)
        self.assertLess(float((actions_2[:e_cnt] - s_act2).abs().max()), 1e-5)

        # Candidate 1 (+sigma * deltas[0], rows e_cnt..2*e_cnt) must match a student written with that perturbation!
        pert_vec = {k: center[k] + 0.05 * deltas[0][k] for k in center}
        pop_graph.write_into_student(pert_vec)
        p_act1, p_mem1 = student.step(raw_e, None)
        p_act2, _ = student.step(raw_e2, p_mem1)
        self.assertLess(float((actions_1[e_cnt:2 * e_cnt] - p_act1).abs().max()), 1e-5)
        self.assertLess(float((actions_2[e_cnt:2 * e_cnt] - p_act2).abs().max()), 1e-5)


if __name__ == '__main__':
    unittest.main()
