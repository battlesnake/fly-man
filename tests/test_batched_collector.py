import unittest

import torch

from human_fly.batched_collector import Frontier, PolicyOutput, collect, storage_plan


class Backend:
    """Synthetic mutable views; no simulator or learned policy."""
    def __init__(self):
        self.obs = torch.tensor([[0.], [10.]])
        self.calls = 0
        self.resets = []

    def step(self, action):
        self.calls += 1
        action.fill_(999)  # Must not mutate the recorded action.
        self.obs += 1
        return (self.obs, torch.ones(2),
                torch.tensor([self.calls == 1, False]),
                torch.tensor([False, self.calls == 2]))

    def reset(self, indices):
        self.resets.append(indices.tolist())
        self.obs[indices, 0] = 100 + indices.float()
        return self.obs[indices]


def policy(obs, memory):
    return PolicyOutput(obs + memory, obs[:, 0] * 0, obs[:, 0], memory + 1)


def initial(backend):
    return Frontier(backend.obs, torch.zeros(2, dtype=torch.int64),
                    torch.zeros(2, dtype=torch.int64), torch.zeros(2, 1))


def run(backend, state=None, steps=3, **kwargs):
    return collect(initial(backend) if state is None else state, steps=steps,
        action_size=1, max_retained_bytes=100000, policy=kwargs.pop('policy', policy),
        value_fn=lambda obs: obs[:, 0], backend=backend, gamma=1., lam=1., **kwargs)


class CollectorTests(unittest.TestCase):
    def test_aliasing_boundaries_memory_and_returns(self):
        backend = Backend()
        result = run(backend)
        d = result.data
        self.assertEqual(d['observation'][:, :, 0].tolist(), [[0, 10], [100, 11], [101, 101]])
        self.assertEqual(d['action'][:, :, 0].tolist(), [[0, 10], [100, 12], [102, 101]])
        self.assertEqual(d['next_value'].tolist(), [[0, 11], [101, 12], [102, 102]])
        self.assertEqual(d['episode_ids'].tolist(), [[0, 0], [1, 0], [1, 1]])
        self.assertEqual(d['ticks'].tolist(), [[0, 0], [0, 1], [1, 0]])
        self.assertEqual(d['memory'][:, :, 0].tolist(), [[0, 0], [0, 1], [1, 0]])
        self.assertEqual(d['advantage'].tolist(), [[1, 4], [4, 2], [2, 2]])
        self.assertEqual(backend.resets, [[0], [1]])
        # Retained payload calculation includes outputs and final frontier.
        tensors = [*d.values(), result.frontier.observation, result.frontier.ticks,
                   result.frontier.episode_ids, result.frontier.memory]
        self.assertEqual(result.retained_bytes, sum(x.numel()*x.element_size() for x in tensors))
        backend.obs.fill_(-999)
        self.assertEqual(result.frontier.observation.tolist(), [[102], [102]])

    def test_chunk_frontier_preserves_forward_sequence(self):
        full = run(Backend())
        backend = Backend()
        first = run(backend, steps=1)
        second = run(backend, first.frontier, steps=2)
        for key in full.data:
            # GAE is intentionally truncated at collector chunk boundaries.
            if key not in ('advantage', 'return'):
                torch.testing.assert_close(torch.cat([first.data[key], second.data[key]]), full.data[key])
        for key in ('observation', 'ticks', 'episode_ids', 'memory'):
            torch.testing.assert_close(getattr(second.frontier, key), getattr(full.frontier, key))

    def test_budget_refuses_before_callbacks_including_memory(self):
        backend = Backend()
        state = initial(backend)
        state.memory = torch.zeros(2, 138639)
        required = storage_plan(state, 64, 700)
        self.assertGreater(required, 70_000_000)
        def forbidden(*args):
            self.fail('Callback occurred before budget refusal')
        with self.assertRaisesRegex(ValueError, 'retained bytes'):
            collect(state, steps=64, action_size=700, max_retained_bytes=required-1,
                    policy=forbidden, value_fn=forbidden, backend=backend)
        self.assertEqual(backend.calls, 0)

    def test_policy_failure_before_step_and_backend_failure_before_reset(self):
        backend = Backend()
        def bad_policy(obs, memory):
            return PolicyOutput(obs * float('nan'), torch.zeros(2), torch.zeros(2), memory)
        with self.assertRaisesRegex(ValueError, 'policy action'):
            run(backend, policy=bad_policy)
        self.assertEqual(backend.calls, 0)
        original = backend.step
        def bad_step(action):
            obs, reward, term, trunc = original(action)
            return torch.cat([obs, obs], dim=1), reward, term, trunc
        backend.step = bad_step
        with self.assertRaisesRegex(ValueError, 'layout'):
            run(backend)
        self.assertEqual(backend.calls, 1)
        self.assertEqual(backend.resets, [])

    def test_partial_reset_failure_propagates_without_retry(self):
        backend = Backend()
        def failed_reset(indices):
            backend.resets.append(indices.tolist())
            raise RuntimeError('partial reset')
        backend.reset = failed_reset
        with self.assertRaisesRegex(RuntimeError, 'partial reset'):
            run(backend)
        self.assertEqual(backend.calls, 1)
        self.assertEqual(backend.resets, [[0]])


if __name__ == '__main__':
    unittest.main()
