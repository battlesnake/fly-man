import unittest
import torch

from human_fly.batched_reset import restore_worlds


class ResetTests(unittest.TestCase):
    def fixture(self):
        fields = {'q': torch.arange(12.).reshape(3, 4), 'ticks': torch.tensor([4, 5, 6])}
        templates = {'q': torch.tensor([[20., 21., 22., 23.], [30., 31., 32., 33.]]),
                     'ticks': torch.tensor([0, 1])}
        return fields, templates, torch.tensor([0, 1, -1, 2, 0, 999], dtype=torch.int32), torch.tensor([5], dtype=torch.int32)

    def test_world_zero_shared_count_holes_and_unaffected_world(self):
        f, t, owners, count = self.fixture()
        original = {k: v.clone() for k, v in f.items()}
        calls = []
        def upstream(mask):
            calls.append(mask.tolist())
            for v in f.values(): v[mask] = 0
            owners[:5] = 0  # Deliberately clobber owners; snapshot must restore.
            count.zero_()
        restore_worlds(f, t, torch.tensor([2, 0]), torch.tensor([1, 1]),
            contact_worldids=owners, contact_count=count, reset_fn=upstream, max_temporary_bytes=10000)
        self.assertEqual(calls, [[True, False, True]])
        for key in f:
            torch.testing.assert_close(f[key][1], original[key][1])
            torch.testing.assert_close(f[key][[2, 0]], t[key][[1, 1]])
        self.assertEqual(owners.tolist(), [-1, 1, -1, -1, -1, 999])
        self.assertEqual(count.tolist(), [5])

    def test_aliased_templates_are_snapshotted_before_mutation(self):
        f, _, owners, count = self.fixture()
        old = f['q'].clone()
        restore_worlds(f, f, torch.tensor([0, 2]), torch.tensor([2, 0]),
            contact_worldids=owners, contact_count=count,
            reset_fn=lambda mask: f['q'].__setitem__(mask, 0), max_temporary_bytes=10000)
        torch.testing.assert_close(f['q'], old[[2, 1, 0]])

    def test_invalid_and_over_budget_refuse_before_mutation(self):
        for mode in ('duplicate', 'budget', 'owner', 'nonfinite', 'layout'):
            with self.subTest(mode=mode):
                f, t, owners, count = self.fixture()
                worlds, choices, budget = torch.tensor([0]), torch.tensor([0]), 10000
                if mode == 'duplicate': worlds, choices = torch.tensor([0, 0]), torch.tensor([0, 1])
                if mode == 'budget': budget = 0
                if mode == 'owner': owners[0] = 3
                if mode == 'nonfinite': t['q'][0, 0] = float('nan')
                if mode == 'layout': t['q'] = t['q'][:, :2]
                old = f['q'].clone()
                with self.assertRaises(ValueError):
                    restore_worlds(f, t, worlds, choices, contact_worldids=owners, contact_count=count,
                        reset_fn=lambda mask: self.fail('Unexpected reset'), max_temporary_bytes=budget)
                torch.testing.assert_close(f['q'], old)

    def test_empty_noop_and_partial_failure_not_retried(self):
        f, t, owners, count = self.fixture()
        empty = torch.empty(0, dtype=torch.int64)
        restore_worlds(f, t, empty, empty, contact_worldids=owners, contact_count=count,
            reset_fn=lambda mask: self.fail('Empty reset'), max_temporary_bytes=10000)
        calls = []
        def fail(mask):
            calls.append(1); count.zero_(); raise RuntimeError('partial reset')
        with self.assertRaisesRegex(RuntimeError, 'partial reset'):
            restore_worlds(f, t, torch.tensor([0]), torch.tensor([0]), contact_worldids=owners,
                contact_count=count, reset_fn=fail, max_temporary_bytes=10000)
        self.assertEqual(calls, [1]); self.assertEqual(count.tolist(), [0])


if __name__ == '__main__': unittest.main()
