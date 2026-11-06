import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from human_fly.common_review_batch import completed_endpoint, completed_case, digest


class CommonReviewBatchTest(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(dir=os.environ['TMPDIR'], prefix='common-review-test-')
        self.root = Path(self.scratch.name)

    def tearDown(self): self.scratch.cleanup()

    def write(self, path, data): path.write_text(json.dumps(data))

    def test_complete_endpoint_only(self):
        spec = self.root/'campaign.json'
        self.write(spec, {'runs': {'graph': {'target_updates': 16384}}})
        (self.root/'checkpoint.pt').write_bytes(b'fixture only, never an actor')
        result = dict(complete=True, run='graph', updates=16384, target_updates=16384,
                      spec_sha256=digest(spec), checkpoint_sha256=digest(self.root/'checkpoint.pt'))
        self.write(self.root/'result.json', result)
        self.assertEqual(completed_endpoint(self.root, spec)[1], result)
        for change in ({'complete': False}, {'updates': 16383}, {'target_updates': 8}, {'spec_sha256': 'wrong'}):
            self.write(self.root/'result.json', {**result, **change})
            with self.assertRaises(ValueError): completed_endpoint(self.root, spec)
        self.write(self.root/'result.json', result)
        (self.root/'failure.json').write_text('{}')
        with self.assertRaises(ValueError): completed_endpoint(self.root, spec)

    def test_review_shard_identity_and_content(self):
        case, identity = {'id': 'calm-000'}, {'checkpoint_sha256': 'fixture'}
        (self.root/'traces.npz').write_bytes(b'fixture trace')
        report = dict(completed=True, engineering=False, case=case, files={'traces.npz': digest(self.root/'traces.npz')})
        self.write(self.root/'metrics.json', report); self.write(self.root/'identity.json', identity)
        self.assertEqual(completed_case(self.root, case, identity), report)
        with self.assertRaises(ValueError): completed_case(self.root, case, {'checkpoint_sha256': 'other'})
        (self.root/'traces.npz').write_bytes(b'changed')
        with self.assertRaises(ValueError): completed_case(self.root, case, identity)


if __name__ == '__main__': unittest.main()
