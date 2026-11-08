"""Saved-report continuation inputs only; no fitting or plotting."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from scripts.summarize_imitation_losses import digest, verified_passes


class SegmentInputs(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ['TMPDIR'])
        self.addCleanup(self.temp.cleanup)
        self.roots = [Path(self.temp.name)/s for s in ('segment1', 'segment2')]
        for p in self.roots: p.mkdir()
        self.config = 'c'*64
        self.split = {'partitions': {part: [dict(rows=n, source_sha256=part, stratum='calm')]
                                     for part, n in [('train', 4), ('validation', 3)]}}
        self.saved = {}
        for root, update in zip(self.roots, [0, 10]):
            for part, rows in self.split['partitions'].items():
                row_hash = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                metrics = {k: dict(rows=rows[0]['rows'], action_mse=.4, excitation_mse=.1, loss=.5)
                           for k in ('all', 'source:'+part, 'stratum:calm')}
                value = dict(complete=True, update=update, partition=part, rows=rows[0]['rows'], episodes=1,
                             identity=dict(model_sha256=f'{self.config}:update:{update}', rows_sha256=row_hash), metrics=metrics)
                path = root/f'loss-{update}-{part}.json'
                path.write_text(json.dumps(value)); self.saved[path] = path.read_bytes()

    def load(self):
        return verified_passes(self.roots, self.split, self.config, [0, 10])

    def test_disjoint_passes_keep_exact_provenance_without_copying(self):
        passes, hashes = self.load()
        self.assertEqual(sorted(passes['validation']), [0, 10])
        self.assertEqual(hashes, {str(p): digest(p) for p in self.saved})
        self.assertEqual({p:p.read_bytes() for p in self.saved}, self.saved)
        self.assertEqual(sum(len(list(p.iterdir())) for p in self.roots), 4)

    def test_missing_or_duplicate_pass_refused_even_if_identical(self):
        original = self.roots[0]/'loss-0-train.json'
        duplicate = self.roots[1]/original.name
        duplicate.write_bytes(original.read_bytes())
        with self.assertRaisesRegex(ValueError, 'found 2'): self.load()
        duplicate.unlink(); original.unlink()
        with self.assertRaisesRegex(ValueError, 'found 0'): self.load()

    def test_changed_identity_or_group_count_in_later_segment_refused(self):
        path = self.roots[1]/'loss-10-validation.json'
        for field in ('identity', 'count'):
            with self.subTest(field=field):
                value = json.loads(self.saved[path])
                if field == 'identity': value['identity']['model_sha256'] = 'different-model'
                else: value['metrics']['source:validation']['rows'] = 2
                path.write_text(json.dumps(value))
                with self.assertRaises(ValueError): self.load()


if __name__ == '__main__': unittest.main()
