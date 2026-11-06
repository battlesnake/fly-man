"""New operational runner checks only; zero physics and optimizer work."""
import json
import os
from pathlib import Path
import subprocess
import time
import unittest

import numpy as np
import torch

from human_fly.common_students import tensor_differences
from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest
from human_fly.task_run import QUAL, SOURCES, declare, load_spec


def main():
    started = time.monotonic()
    QUAL.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, physical_decisions=0, optimizer_updates=0,
                  source_sha256={p: digest(p) for p in SOURCES}, child_exits=[])
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        torch.set_num_threads(1)
        suite = unittest.defaultTestLoader.discover('tests', pattern='test_task_run.py')
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        report['tests'] = result.testsRun
        assert result.wasSuccessful(), 'Runner admission tests failed'
        spec = declare('engineering')
        prior = None
        for segment in (1, 2):
            folder = QUAL / 'run' / 'segments' / f'segment-{segment:04d}'
            console = QUAL / f'cli-{segment}.log'
            with console.open('x') as out:
                child = subprocess.run(['.venv/bin/python', '-m', 'scripts.train_native_task', '--spec', str(spec),
                    '--segment', str(segment), '--seconds', '120', '--engineering-zero'],
                    stdout=out, stderr=subprocess.STDOUT, timeout=120)
            report['child_exits'].append(child.returncode)
            assert child.returncode == 0, console.read_text()[-4000:]
            data = json.loads((folder / 'result.json').read_text())
            assert data['status'] == 'engineering-zero' and not data['failed']
            assert data['learning_decisions'] == data['updates'] == data['segment_world_decisions'] == data['teacher_queries'] == 0
            for p, h in data['checkpoint_artifacts'].items(): assert digest(folder / p) == h, p
            # The parent actually observed the child exit; production needs separate AIRA/service evidence.
            write_json(folder / 'verified.json', dict(passed=True, engineering_only=True,
                       actual_child_exit=child.returncode, result_sha256=digest(folder / 'result.json')))
            saved = torch.load(folder / 'learner.pt', map_location='cpu', weights_only=True)
            if prior is not None:
                diff = tensor_differences(prior, saved)
                report['checkpoint_differences'] = diff
                assert not diff, json.dumps(diff[:8])
                first = QUAL / 'run' / 'segments' / 'segment-0001'
                for archive in ('replay.npz', 'episodes/000000/final.npz'):
                    with np.load(first / archive) as a, np.load(folder / archive) as b:
                        assert set(a.files) == set(b.files)
                        for name in a.files: np.testing.assert_array_equal(a[name], b[name])
                a = json.loads((first / 'episodes/000000/final.json').read_text())
                b = json.loads((folder / 'episodes/000000/final.json').read_text())
                a.pop('arrays_sha256'); b.pop('arrays_sha256')
                assert a == b
            prior = saved
        load_spec(spec)
        report.update(passed=True, zero_work_cli_restore_exact=True, production_weights=False,
                      engineering_spec_sha256=digest(spec), interpretation='Operational CPU routing only; no production learning or GPU admission.')
    except BaseException as exc:
        report['error'] = repr(exc)
        write_json(QUAL / 'failure.json', dict(error=repr(exc), automatic_retry=False))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        write_json(QUAL / 'report.json', report)
        print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
