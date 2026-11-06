import copy
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from human_fly.task_replay import BYTES_PER_ROW, TaskReplay


def row(tick, *, terminated=False, truncated=False):
    return dict(tick=tick, observation=np.full(2304, tick - 1., dtype=np.float32),
                next_observation=np.full(2304, tick, dtype=np.float32),
                sampled_group=np.zeros(138), executed_group=np.zeros(138), reward=.25,
                terminated=terminated, truncated=truncated, bootstrap=not terminated)


class ReplayTests(unittest.TestCase):
    def replay(self, capacity=3):
        return TaskReplay(capacity, max_bytes=capacity * BYTES_PER_ROW, seed=17)

    def test_allocation_refuses_before_large_allocation(self):
        with self.assertRaisesRegex(ValueError, 'byte budget'):
            TaskReplay(1_000_000_000, max_bytes=BYTES_PER_ROW, seed=0)
        replay = self.replay()
        self.assertEqual(replay.nbytes, BYTES_PER_ROW * 3)

    def test_boundary_continuity_and_tail_refusal_are_atomic(self):
        replay = self.replay()
        replay.append(row(1), episode_id=0)
        bad = [row(1), row(3), row(2, terminated=True, truncated=True)]
        changed = row(2); changed['observation'][5] = 100
        bad.append(changed)
        missing = row(2); del missing['next_observation']
        bad.append(missing)
        wrong = row(2); wrong['executed_group'][2] = .1
        bad.append(wrong)
        nonfinite = row(2); nonfinite['reward'] = float('inf')
        bad.append(nonfinite)
        wrong_bootstrap = row(2); wrong_bootstrap['bootstrap'] = False
        bad.append(wrong_bootstrap)
        before = copy.deepcopy(replay.arrays)
        for value in bad:
            with self.assertRaises((KeyError, ValueError)):
                replay.append(value, episode_id=0)
            self.assertEqual(replay.total, 1)
            for name in before: np.testing.assert_array_equal(before[name], replay.arrays[name])
        replay.append(row(2, terminated=True), episode_id=0)
        with self.assertRaisesRegex(ValueError, 'post-boundary'):
            replay.append(row(3), episode_id=0)
        replay.append(row(1, truncated=True), episode_id=1)
        replay.append(row(1), episode_id=2)
        self.assertEqual(replay.total, 4)

    def test_ring_overwrite_and_batch_copy(self):
        replay = self.replay()
        for tick in range(1, 6): replay.append(row(tick), episode_id=0)
        self.assertEqual(replay.size, 3)
        self.assertEqual(set(replay.arrays['row_id']), {2, 3, 4})
        batch = replay.sample(3)
        for value in batch.values(): value[...] = 0
        self.assertEqual(set(replay.arrays['row_id']), {2, 3, 4})
        self.assertFalse(np.any(replay.arrays['observation'] == 0))

    def test_disk_rng_and_continuation_exact(self):
        replay = self.replay()
        for tick in range(1, 6): replay.append(row(tick), episode_id=0)
        replay.sample(2)
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as folder:
            prefix = Path(folder) / 'state'
            sha = replay.save(prefix)
            restored = TaskReplay.restore(prefix, max_bytes=replay.nbytes, expected_metadata_sha256=sha)
            for _ in range(3):
                expected, actual = replay.sample(3), restored.sample(3)
                for name in expected: np.testing.assert_array_equal(expected[name], actual[name])
            for item in (replay, restored): item.append(row(6, truncated=True), episode_id=0)
            for name in replay.arrays:
                np.testing.assert_array_equal(replay.arrays[name], restored.arrays[name])
            with self.assertRaisesRegex(ValueError, 'never overwrite'): replay.save(prefix)
            with self.assertRaisesRegex(ValueError, 'metadata changed'):
                TaskReplay.restore(prefix, max_bytes=replay.nbytes, expected_metadata_sha256='0' * 64)
            with open(prefix.with_suffix('.npz'), 'r+b') as stream:
                stream.seek(80); stream.write(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'arrays'):
                TaskReplay.restore(prefix, max_bytes=replay.nbytes, expected_metadata_sha256=sha)


if __name__ == '__main__': unittest.main()
