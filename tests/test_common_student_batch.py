import json
import os
from pathlib import Path
import tempfile
import unittest
from human_fly.common_review_batch import digest
from scripts.run_common_student_batch import next_segment


class CommonStudentBatchTest(unittest.TestCase):
    def test_fixed_endpoint_continuations(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR'], prefix='common-batch-') as tmp:
            root = Path(tmp)
            self.assertIsNone(next_segment(root, 'graph', 'campaign', 100)['resume'])
            first = root/'runs/graph/training'; first.mkdir(parents=True)
            with self.assertRaises(ValueError): next_segment(root, 'graph', 'campaign', 100)
            (first/'checkpoint.pt').write_bytes(b'fixture')
            result = dict(spec_sha256='campaign', run='graph', target_updates=100, updates=40,
                          checkpoint_sha256=digest(first/'checkpoint.pt'), complete=False, reason='ordinary-deadline')
            (first/'result.json').write_text(json.dumps(result))
            choice = next_segment(root, 'graph', 'campaign', 100)
            self.assertEqual(choice['resume'], str(first/'checkpoint.pt'))
            self.assertEqual(Path(choice['output']).name, 'training-resume-1')
            second = Path(choice['output']); second.mkdir()
            (second/'checkpoint.pt').write_bytes(b'endpoint')
            result.update(updates=100, complete=True, reason='complete', checkpoint_sha256=digest(second/'checkpoint.pt'))
            (second/'result.json').write_text(json.dumps(result))
            self.assertTrue(next_segment(root, 'graph', 'campaign', 100)['complete'])
            (second/'failure.json').write_text('{}')
            with self.assertRaises(ValueError): next_segment(root, 'graph', 'campaign', 100)

    def test_failed_reason_and_changed_identity_refused(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR'], prefix='common-batch-') as tmp:
            root = Path(tmp); first = root/'runs/graph/training'; first.mkdir(parents=True)
            (first/'checkpoint.pt').write_bytes(b'fixture')
            result = dict(spec_sha256='campaign', run='graph', target_updates=100, updates=40,
                          checkpoint_sha256=digest(first/'checkpoint.pt'), complete=False, reason='signal')
            (first/'result.json').write_text(json.dumps(result))
            with self.assertRaises(ValueError): next_segment(root, 'graph', 'campaign', 100)
            result.update(reason='ordinary-deadline', spec_sha256='changed')
            (first/'result.json').write_text(json.dumps(result))
            with self.assertRaises(ValueError): next_segment(root, 'graph', 'campaign', 100)


if __name__ == '__main__': unittest.main()
