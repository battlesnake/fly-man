import json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from human_fly.common_review_batch import digest
from scripts.run_common_fresh_retry import choose,dispatch
from scripts.run_common_student_batch import next_segment


class FreshRetry(unittest.TestCase):
    def test_failed_original_is_never_resumed_and_second_failed_attempt_refuses(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR'],prefix='fresh-retry-') as tmp:
            root=Path(tmp);run='graph-1600000-61106112'
            old=root/'runs'/run/'training';old.mkdir(parents=True)
            (old/'failure.json').write_text('{}');(old/'checkpoint.pt').write_bytes(b'forbidden')
            record=dict(campaign=str(root/'campaign.json'),campaign_sha256='sealed',run=run,retry_root=str(root/'fresh-retry-1'))
            with self.assertRaises(ValueError):next_segment(root,run,'sealed',100)
            fresh=choose(record,root,run,'sealed',100)
            self.assertIsNone(fresh['resume']);self.assertEqual(fresh['updates'],0)
            self.assertEqual(Path(fresh['output']),root/'fresh-retry-1/runs'/run/'training')
            new=Path(fresh['output']);new.mkdir(parents=True);(new/'failure.json').write_text('{}')
            with self.assertRaises(ValueError):choose(record,root,run,'sealed',100)
            self.assertEqual((old/'checkpoint.pt').read_bytes(),b'forbidden')

    def test_only_fresh_attempts_normal_deadline_can_resume(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR'],prefix='fresh-retry-') as tmp:
            root=Path(tmp);run='graph';record=dict(campaign=str(root/'campaign.json'),campaign_sha256='sealed',run=run,retry_root=str(root/'fresh-retry-1'))
            new=Path(choose(record,root,run,'sealed',100)['output']);new.mkdir(parents=True)
            (new/'checkpoint.pt').write_bytes(b'valid fresh checkpoint')
            (new/'result.json').write_text(json.dumps(dict(spec_sha256='sealed',run=run,target_updates=100,updates=40,checkpoint_sha256=digest(new/'checkpoint.pt'),complete=False,reason='ordinary-deadline')))
            result=choose(record,root,run,'sealed',100)
            self.assertEqual(result['resume'],str(new/'checkpoint.pt'));self.assertEqual(result['updates'],40)
            other=choose(record,root,'mlp','sealed',100)
            self.assertEqual(Path(other['output']),root/'runs/mlp/training');self.assertIsNone(other['resume'])
            with self.assertRaises(ValueError):choose(record,root,run,'changed',100)

    def test_dispatch_routes_existing_batch_and_restores_globals(self):
        import scripts.run_common_student_batch as batch
        original_root,original_selector=batch.ROOT,batch.next_segment
        record=dict(campaign='/example/campaign.json',campaign_sha256='sealed',run='graph',retry_root='/example/fresh-retry-1')
        captured=[]
        def run():
            import sys
            captured.append((batch.ROOT,sys.argv[1:]))
            self.assertEqual(batch.next_segment(Path('/example'),'graph','sealed',100)['output'],'/example/fresh-retry-1/runs/graph/training')
        with patch('scripts.run_common_fresh_retry.validate_receipt',return_value=(record,{})),patch.object(batch,'main',side_effect=run):
            dispatch('receipt','output',120)
        self.assertEqual(captured,[(Path('/example'),['--output','output','--seconds','120'])])
        self.assertEqual(batch.ROOT,original_root);self.assertIs(batch.next_segment,original_selector)


if __name__=='__main__':unittest.main()
