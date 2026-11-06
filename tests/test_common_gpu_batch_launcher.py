"""No-CUDA tests of admission refusal and propagation of shutdown bounds."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import start_common_gpu_batch as launcher


class GPUAdmissionTests(unittest.TestCase):
    def exercise(self, remaining, in_window):
        with tempfile.TemporaryDirectory(dir='/home/mark/tmp/human-fly/tmp',prefix='gpu-batch-admission-') as directory:
            path=Path(directory)/'job.json'
            path.write_text(json.dumps(dict(launcher_sha256='sealed',campaign_sha256='sealed',
                campaign='declared.json',output='batch-output',shutdown_epoch=1000+remaining+45)))
            with patch.object(launcher,'digest',return_value='sealed'), \
                 patch.object(launcher,'validate_campaign'), \
                 patch.object(launcher.time,'time',return_value=1000), \
                 patch.object(launcher,'accepts_new_batch',return_value=in_window), \
                 patch.object(launcher.subprocess,'run') as run:
                run.return_value.returncode=0
                try:
                    launcher.worker(path)
                except SystemExit as exit:
                    self.assertEqual(exit.code,0)
                result=json.loads((path.parent/'worker-result.json').read_text())
                return run.call_args,result

    def test_expired_or_daytime_admission_never_starts_runtime(self):
        for remaining,night in ((239,True),(1000,False)):
            call,result=self.exercise(remaining,night)
            self.assertIsNone(call)
            self.assertEqual(result,dict(reason='admission_too_late',optimizer_updates=0))

    def test_short_night_budget_reaches_runtime_and_learner(self):
        call,result=self.exercise(420,True)
        command=call.args[0]
        self.assertIn('human_fly.runtime',command)
        self.assertIn('--gpu',command)
        self.assertNotIn('--gpu-daytime',command)
        self.assertEqual([command[i+1] for i,s in enumerate(command) if s=='--seconds'],['405','345'])
        self.assertEqual(call.kwargs['timeout'],420)
        self.assertEqual(result['returncode'],0)


if __name__=='__main__':
    unittest.main()
