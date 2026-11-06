"""Fixed read-audit/fresh timing diagnostic route; no production command accepted."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from unittest.mock import patch

from human_fly import runtime
from human_fly.sequence_bank import digest
from human_fly.work_window import ZONE,accepts_new_batch
from scripts.task_sac_gpu_runtime import qualification_arguments

REQUEST=Path('artifacts/verification/task-sac-cuda-20261107/failure-audit/profile-request.json')
MODULE='scripts.profile_task_sac_cuda'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dry-run',action='store_true');args=parser.parse_args()
    request=json.loads(REQUEST.read_text())
    for p,h in request['source_sha256'].items():assert digest(p)==h,p
    for p,h in request['evidence_sha256'].items():assert digest(p)==h,p
    assert digest('ops/work-paused.md')==request['pause_sha256'] and digest('ops/gpu-hold.md')==request['hold_sha256']
    audit=json.loads(Path(request['audit_verified']).read_text());assert audit['completed']
    if not accepts_new_batch(datetime.now(ZONE)):raise ValueError('New timing diagnostic is night-only and paced')
    launch=qualification_arguments();launch.command[-1]=MODULE;launch.seconds=120.
    with patch.object(runtime,'PACED_MODULES',runtime.PACED_MODULES|{MODULE}):
        runtime.require_paced_entrypoint(launch.command)
        if args.dry_run:
            print(json.dumps(dict(verified=True,arguments=vars(launch),qualification_admitted=False)));return
        raise SystemExit(runtime.run(launch))


if __name__=='__main__':main()
