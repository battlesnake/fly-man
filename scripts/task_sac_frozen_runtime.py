"""Sealed four-input inference-only diagnostic, using the unchanged supervisor."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from unittest.mock import patch
from human_fly import runtime
from human_fly.sequence_bank import digest
from human_fly.work_window import ZONE,accepts_new_batch
from scripts.task_sac_gpu_runtime import qualification_arguments

REQUEST=Path('artifacts/verification/task-sac-cuda-20261107/failure-audit/frozen-request.json')
MODULE='scripts.check_task_sac_frozen_actions'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dry-run',action='store_true');args=parser.parse_args()
    request=json.loads(REQUEST.read_text())
    for p,h in {**request['source_sha256'],**request['evidence_sha256']}.items():assert digest(p)==h,p
    assert digest('ops/work-paused.md')==request['pause_sha256'] and digest('ops/gpu-hold.md')==request['hold_sha256']
    if not accepts_new_batch(datetime.now(ZONE)):raise ValueError('Diagnostic is night-only, still paced')
    launch=qualification_arguments();launch.command[-1]=MODULE;launch.seconds=60.
    with patch.object(runtime,'PACED_MODULES',runtime.PACED_MODULES|{MODULE}):
        runtime.require_paced_entrypoint(launch.command)
        if args.dry_run:print(json.dumps(dict(verified=True,arguments=vars(launch),production_admitted=False)));return
        raise SystemExit(runtime.run(launch))


if __name__=='__main__':main()
