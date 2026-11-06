import json
from pathlib import Path
import tempfile
import unittest

from human_fly.common_data_packing import (
    audited_exclusions, digest, select_episodes, write_numpy_header, write_verified_block,
)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='common-large-data-')
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def episode(self, index, *, admitted=True, chart=False):
        folder = self.root / 'episodes' / f'{index:05d}'
        folder.mkdir(parents=True)
        (folder / 'sequence.npz').write_bytes(b'fixture evidence')
        row = dict(episode=index, completed=True, admitted=admitted,
                   admitted_rows=2 if admitted else 0, invalid=None,
                   teacher_chart_error={'message': 'chart limit'} if chart else None,
                   spec={'stratum': ('calm', 'wind')[index % 2]},
                   sequence_sha256=digest(folder / 'sequence.npz'))
        (folder / 'metrics.json').write_text(json.dumps(row))
        return row

    def test_nested_selection_skips_failures_without_changing_order(self):
        for index in range(8):
            self.episode(index, admitted=index != 1)
        small, _, _ = select_episodes(self.root, 4, {}, strata=('calm', 'wind'), horizon=2)
        large, _, _ = select_episodes(self.root, 8, {}, strata=('calm', 'wind'), horizon=2)
        self.assertEqual([r['episode'] for r in small], [0, 3])
        self.assertEqual([r['episode'] for r in large], [0, 2, 3, 5])

    def test_missing_contiguous_episode_refuses_later_data(self):
        self.episode(0); self.episode(3)
        with self.assertRaisesRegex(ValueError, 'episode 1'):
            select_episodes(self.root, 4, {}, strata=('calm', 'wind'), horizon=2)

    def test_chart_failure_requires_unchanged_explicit_exclusion(self):
        for index in range(4):
            self.episode(index, admitted=index != 1, chart=index == 1)
        with self.assertRaisesRegex(ValueError, 'requires a valid exclusion'):
            select_episodes(self.root, 4, {}, strata=('calm', 'wind'), horizon=2)
        folder = self.root / 'episodes/00001'
        report = self.root / 'audit.json'
        report.write_text(json.dumps(dict(completed=True, chart_exclusions=[dict(
            episode=1, all_fit_mask_false=True, metrics_sha256=digest(folder / 'metrics.json'),
            sequence_sha256=digest(folder / 'sequence.npz'))])))
        approvals = audited_exclusions(self.root, [report])
        selected, excluded, _ = select_episodes(self.root, 4, approvals, strata=('calm', 'wind'), horizon=2)
        self.assertEqual([r['episode'] for r in selected], [0, 3])
        self.assertEqual([r['episode'] for r in excluded], [1])
        (folder / 'sequence.npz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Changed audited'):
            audited_exclusions(self.root, [report])

    def test_numerical_invalid_is_never_an_exclusion_override(self):
        self.episode(0)
        path = self.root / 'episodes/00000/metrics.json'
        row = json.loads(path.read_text()); row['invalid'] = {'reason': 'nonfinite'}
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, 'numerically invalid'):
            select_episodes(self.root, 4, {0: {}}, strata=('calm', 'wind'), horizon=2)

    def test_streamed_numpy_file_matches_real_memory_mapped_input(self):
        import numpy as np
        path = self.root / 'streamed.npy'
        values = np.arange(48, dtype=np.float32).reshape(12, 4)
        with path.open('xb+') as stream:
            write_numpy_header(stream, values.shape)
            for block in np.split(values, 3):
                write_verified_block(stream, block)
        loaded = np.load(path, mmap_mode='r')
        self.assertEqual(loaded.dtype, np.float32)
        np.testing.assert_array_equal(values, loaded)


if __name__ == '__main__':
    unittest.main()
