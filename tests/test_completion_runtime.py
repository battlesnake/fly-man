import json
import os
from pathlib import Path
import tempfile
import unittest
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from scripts.prefix_review_alarm import runtime_outcome,outcome


class CompletionRuntimeTests(unittest.TestCase):
    def test_real_interrupted_training_wakes_before_deadline(self):
        p=Path('artifacts/runtime/20261104T022920-3515825.jsonl')
        self.assertEqual(runtime_outcome(p),'training-supervision-ended')
        now=datetime.now(ZoneInfo('Europe/Tallinn'))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(outcome(now,now+timedelta(hours=1),Path(tmp),runtime_record=p),'training-supervision-ended')

    def test_partial_record_and_live_identity_are_not_failure(self):
        ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'runtime.jsonl';start={'event':'start','supervisor_pid':os.getpid(),'supervisor_start_ticks':ticks}
            p.write_text(json.dumps(start)+'\n'+ '{"event":')
            self.assertIsNone(runtime_outcome(p))
            start['supervisor_start_ticks']=str(int(ticks)+1);p.write_text(json.dumps(start)+'\n')
            self.assertEqual(runtime_outcome(p),'runtime-supervisor-exited')

    def test_gone_process_and_completed_result_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);p=r/'runtime.jsonl';p.write_text(json.dumps({'event':'start','supervisor_pid':999999999,'supervisor_start_ticks':'1'})+'\n')
            self.assertEqual(runtime_outcome(p),'runtime-supervisor-exited')
            (r/'training').mkdir();(r/'training/result.json').write_text('{}')
            now=datetime.now(ZoneInfo('Europe/Tallinn'))
            self.assertEqual(outcome(now,now+timedelta(hours=1),r,runtime_record=p),'training-segment-finished')

    def test_malformed_complete_lines_are_review_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'runtime.jsonl';p.write_text('{"event":"start"}\nnot-json\n{"event":"vram"}\n')
            self.assertEqual(runtime_outcome(p),'runtime-log-unreadable')
