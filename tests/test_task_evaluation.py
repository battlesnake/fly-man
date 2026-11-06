import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from human_fly.task_evaluation import (TaskMeanActor, TaskReviewWorld, ReviewWorld,
    case_matrix, command_metrics, require_complete)
from human_fly.task_objective import command


class DummyActor(torch.nn.Module):
    def deterministic(self, raw):
        return torch.full((len(raw), 700), .125)


class TaskEvaluationTests(unittest.TestCase):
    def test_reject_intermediate_failed_engineering_endpoint(self):
        row = dict(status='complete', failed=False, mode='production', spec_sha256='s',
                   learning_decisions=100000, updates=99488)
        verified = dict(passed=True, result_sha256='r')
        require_complete(row, verified, spec_sha='s', result_sha='r')
        for key, value in (('status', 'ordinary-deadline'), ('failed', True), ('mode', 'engineering'),
                           ('learning_decisions', 99999), ('updates', 99487), ('spec_sha256', 'x')):
            bad = dict(row); bad[key] = value
            with self.assertRaises(ValueError): require_complete(bad, verified, spec_sha='s', result_sha='r')

    def test_mean_adapter_refuses_clock_and_hidden_state(self):
        adapter = TaskMeanActor(DummyActor())
        raw = torch.zeros(2, 2304)
        raw[:, 2289:] = torch.from_numpy(command((1., 0.)))
        output, hidden = adapter.step(raw)
        torch.testing.assert_close(output, torch.full((2, 700), .125), rtol=0, atol=0)
        self.assertIsNone(hidden)
        with self.assertRaises(ValueError): adapter.step(raw, torch.ones(1))
        raw[:, -1] = 1
        with self.assertRaisesRegex(ValueError, 'clock'): adapter.step(raw)

    def test_target_routing_only_changes_command_after_reset(self):
        world = object.__new__(TaskReviewWorld)
        sentinel = np.arange(10)
        world.physical_fixture = sentinel.copy()
        case = dict(task_velocity=[.5, 0.])
        def reset_stub(instance, _): instance.command = np.ones(15)
        with patch.object(ReviewWorld, 'set_case', reset_stub): world.set_case(case)
        np.testing.assert_array_equal(world.command, command((.5, 0.)))
        np.testing.assert_array_equal(world.physical_fixture, sentinel)

    def test_command_metrics_use_requested_speed_and_event_boundary(self):
        t = np.array([0., 1., 2.]); c = np.array([[0., 0., 0.], [.5, 0., 0.], [9., 0., 0.]])
        v = np.array([[.5, 0., 0.], [.5, 0., 0.], [9., 0., 0.]])
        slow = command_metrics(t, c, v, 1., [.5, 0.])
        stop = command_metrics(t, c, v, 1., [0., 0.])
        self.assertEqual(slow['commanded_com_velocity_error_m_s'], 0.)
        self.assertEqual(slow['horizontal_displacement_error_m'], 0.)
        self.assertEqual(stop['commanded_com_velocity_error_m_s'], .5)
        self.assertEqual(stop['horizontal_displacement_error_m'], .5)

    def test_matrix_reuses_physical_cases_without_duplicate_ids(self):
        rows = case_matrix()['cases']
        self.assertEqual(len(rows), 700)
        self.assertEqual(len({r['id'] for r in rows}), 700)
        self.assertEqual({r['source_seed'] for r in rows}, set(range(40, 50)))
        walk = {r['original_case_id']: r for r in rows if r['task_group'] == 'walk'}
        self.assertEqual(len(walk), 500)
        for r in rows[500:]:
            reference = walk[r['original_case_id']]
            self.assertEqual(r['condition'], 'calm')
            for key in ('source_seed', 'source_index', 'pulses', 'pair', 'rng_seed'):
                self.assertEqual(reference[key], r[key])


if __name__ == '__main__': unittest.main()
