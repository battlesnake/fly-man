"""CPU-only prerequisite for one fixed, bounded GPU engineering qualification."""
import json
import os
from pathlib import Path
import time
import unittest

from human_fly.sequence_bank import digest,write_json
from scripts.task_sac_gpu_runtime import ROOT,SOURCES


def main():
    started=time.monotonic();ROOT.mkdir(parents=True,exist_ok=False)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    suite=unittest.defaultTestLoader.discover('tests',pattern='test_task_sac_pacing.py')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(passed=result.wasSuccessful(),tests=result.testsRun,
        new_fixture_updates=2 if result.wasSuccessful() else None,physical_decisions=0,gpu_operations=0,
        source_sha256={p:digest(p) for p in SOURCES},pause_sha256=digest('ops/work-paused.md'),
        hold_sha256=digest('ops/gpu-hold.md'),elapsed_seconds=time.monotonic()-started)
    write_json(ROOT/'report.json',report)
    if not result.wasSuccessful():raise RuntimeError('CPU pacing/routing prerequisite failed; no GPU admission')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
