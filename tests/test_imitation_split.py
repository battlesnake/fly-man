import unittest
import numpy as np
from human_fly.imitation_split import split_episodes, training_moments


class SplitTests(unittest.TestCase):
    def rows(self):
        return [dict(episode=i, offset=2*i, rows=2, source_sha256=str(i//2)) for i in range(8)]

    def test_whole_families_and_order_independence(self):
        rows = self.rows()
        a = split_episodes(rows, 1)
        b = split_episodes(list(reversed(rows)), 1)
        self.assertEqual({r['episode'] for r in a['validation']}, {r['episode'] for r in b['validation']})
        self.assertFalse({r['source_sha256'] for r in a['train']} & {r['source_sha256'] for r in a['validation']})
        self.assertEqual(len(a['validation']), 2)

    def test_duplicate_overlap_and_gap_refused(self):
        for field, value in [('episode', 0), ('offset', 0), ('offset', 3)]:
            rows = self.rows()
            rows[1][field] = value
            with self.assertRaises(ValueError):
                split_episodes(rows, 1)

    def test_validation_cannot_change_normalizer(self):
        parts = split_episodes(self.rows(), 1)
        raw = np.arange(32, dtype=np.float32).reshape(16, 2)
        before = training_moments(raw, parts['train'], 2)
        for row in parts['validation']:
            raw[row['offset']:row['offset']+row['rows']] = np.nan
        after = training_moments(raw, parts['train'], 2)
        np.testing.assert_array_equal(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        selected = np.concatenate([raw[r['offset']:r['offset']+r['rows']] for r in parts['train']])
        np.testing.assert_allclose(after[0], selected.mean(0))
        np.testing.assert_allclose(after[1], selected.var(0), rtol=1e-6)
        self.assertEqual(after[2], len(selected))


if __name__ == '__main__':
    unittest.main()
