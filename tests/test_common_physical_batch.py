import json
import os
from pathlib import Path
import tempfile
import unittest

from human_fly.common_review_batch import digest
from scripts.run_common_physical_batch import completed_training


class PhysicalBatchTests(unittest.TestCase):
    def test_active_partial_and_failed_actors_never_admitted(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as tmp:
            folder=Path(tmp)/'runs/graph';p=folder/'training';p.mkdir(parents=True)
            self.assertIsNone(completed_training(folder,'campaign',100))
            (p/'checkpoint.pt').write_bytes(b'fixture')
            result=dict(complete=False,run='graph',spec_sha256='campaign',target_updates=100,
                        updates=40,reason='ordinary-deadline',checkpoint_sha256=digest(p/'checkpoint.pt'))
            (p/'result.json').write_text(json.dumps(result))
            self.assertIsNone(completed_training(folder,'campaign',100))
            (p/'failure.json').write_text('{}')
            with self.assertRaises(ValueError):completed_training(folder,'campaign',100)

    def test_only_intact_complete_endpoint_admitted(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as tmp:
            folder=Path(tmp)/'runs/graph';p=folder/'training';p.mkdir(parents=True)
            (p/'checkpoint.pt').write_bytes(b'endpoint')
            result=dict(complete=True,run='graph',spec_sha256='campaign',target_updates=100,
                        updates=100,reason='complete',checkpoint_sha256=digest(p/'checkpoint.pt'))
            (p/'result.json').write_text(json.dumps(result))
            self.assertEqual(completed_training(folder,'campaign',100),p)
            (p/'checkpoint.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError):completed_training(folder,'campaign',100)
            order=list(range(18));self.assertFalse(set(order[::2])&set(order[1::2]))
            self.assertEqual(sorted(order[::2]+order[1::2]),order)


if __name__=='__main__':unittest.main()
