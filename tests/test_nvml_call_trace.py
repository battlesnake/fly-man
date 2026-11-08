import json
from pathlib import Path
import tempfile
import unittest

from human_fly.nvml_telemetry import CallTrace


class TraceTests(unittest.TestCase):
    def test_order_result_and_error_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trace.jsonl'
            trace=CallTrace(path)
            self.assertEqual(trace.call('value',lambda x:x+1,4),5)
            error=RuntimeError('driver fault')
            def fail():raise error
            with self.assertRaises(RuntimeError) as caught:trace.call('memory',fail)
            self.assertIs(caught.exception,error)
            trace.close()
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r['event'] for r in rows],['begin','end','begin','error'])
            self.assertEqual([r['sequence'] for r in rows],[1,1,2,2])
            self.assertTrue(all(a['monotonic']<=b['monotonic'] for a,b in zip(rows,rows[1:])))
            self.assertEqual(rows[-1]['call'],'memory')
            with self.assertRaises(FileExistsError):CallTrace(path)

    def test_disabled_does_not_write_or_change_return(self):
        trace=CallTrace()
        value=object()
        self.assertIs(trace.call('value',lambda:value),value)
        self.assertIsNone(trace.stream)
        trace.close()
