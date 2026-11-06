"""Receipt-bound admission of ONE engineering GPU qualification, no production CLI."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from unittest.mock import patch

from human_fly import runtime
from human_fly.sequence_bank import digest
from human_fly.work_window import ZONE, accepts_new_batch

QUALIFICATION_MODULE='scripts.qualify_task_sac_cuda'
ROOT=Path('artifacts/verification/task-sac-gpu-routing-20261107')
SOURCES=['scripts/task_sac_gpu_runtime.py','scripts/qualify_task_sac_cuda.py',
         'scripts/check_task_sac_pacing.py','scripts/task_sac_cpu_actions.py',
         'human_fly/task_sac_pacing.py','human_fly/task_sac.py','human_fly/task_graph_actor.py',
         'human_fly/runtime.py','human_fly/pacing.py','human_fly/cuda.py',
         'tests/test_task_sac_pacing.py','ops/task-sac-cuda-20261107.md']


def qualification_arguments():
    return argparse.Namespace(gpu=False,gpu_daytime=True,gpu_work_ms=5.,gpu_pause_ms=10.,
        overnight=True,verify_cpu=False,verify_cpu_selective=False,seconds=240.,
        command=['/home/mark/tmp/human-fly/venv-cuda/bin/python','-m',QUALIFICATION_MODULE])


def main():
    import sys
    if len(sys.argv)!=1:raise ValueError('Fixed qualification only; no arbitrary command or production route')
    receipt=json.loads((ROOT/'report.json').read_text())
    verified=json.loads((ROOT/'verified.json').read_text())
    assert receipt['passed'] and verified['passed'] and digest(ROOT/'report.json')==verified['report_sha256']
    assert set(receipt['source_sha256'])==set(SOURCES)
    for p,h in receipt['source_sha256'].items():assert digest(p)==h,p
    assert digest('ops/work-paused.md')==receipt['pause_sha256']
    assert digest('ops/gpu-hold.md')==receipt['hold_sha256']
    if not accepts_new_batch(datetime.now(ZONE)):raise ValueError('Initial new-method check is night-only, still paced')
    # A temporary in-process registration of the sealed engineering module only.
    # Existing runtime source, all other entrypoints, watchdog and cleanup stay intact.
    with patch.object(runtime,'PACED_MODULES',runtime.PACED_MODULES|{QUALIFICATION_MODULE}):
        raise SystemExit(runtime.run(qualification_arguments()))


if __name__=='__main__':main()
