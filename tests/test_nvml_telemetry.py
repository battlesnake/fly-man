import json
import sys
import time
import unittest
from human_fly.nvml_telemetry import Reader, memory_bound


class TelemetryTests(unittest.TestCase):
    def test_inventory_and_reserved_memory(self):
        good=dict(count=1,uuid='expected',total=100,free=60,used=20)
        self.assertEqual(memory_bound(good,'expected'),40)
        for change in [dict(count=0),dict(count=2),dict(count=True),dict(uuid='wrong'),dict(total=0),
                       dict(free=-1),dict(free=101),dict(free=None),dict(free=True)]:
            with self.assertRaises(RuntimeError):memory_bound({**good,**change},'expected')

    def reader(self, body, timeout=.3):
        return Reader('expected',timeout=timeout,command=[sys.executable,'-u','-c',body])

    def test_persistent_queries_and_helper_cleanup(self):
        sample=json.dumps(dict(count=1,uuid='expected',total=100,free=60))
        with self.reader('import sys\nfor _ in sys.stdin: print('+repr(sample)+',flush=True)') as r:
            self.assertEqual([r.read(),r.read()],[40,40]);proc=r.proc
        self.assertIsNotNone(proc.poll())

    def test_partial_or_stalled_response_times_out_and_is_killed(self):
        for prefix in ['',"print('{',end='',flush=True);"]:
            started=time.monotonic()
            with self.reader('import time;input();'+prefix+'time.sleep(30)') as r:
                with self.assertRaisesRegex(TimeoutError,'Linux diagnostics'):r.read()
                with self.assertRaisesRegex(RuntimeError,'failed previously'):r.read()
            self.assertIsNotNone(r.proc.poll());self.assertLess(time.monotonic()-started,2)

    def test_failures_never_supply_a_memory_sample(self):
        for reply in ['not json',json.dumps(dict(error='driver failure')),'{}']:
            with self.reader('input();print('+repr(reply)+',flush=True)') as r:
                with self.assertRaises((RuntimeError,ValueError)):r.read()
