"""Qualified complete mobility endpoint only;600 immutable paired case shards."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import time
from unittest.mock import patch

import torch

from human_fly.mobility_evaluation import PLAN, MobilityReviewWorld, load_complete_actor, record_mobility_case
from human_fly.mobility_review_reporting import prepare_output, saved_and_remaining, save_case_receipt, summarize
from human_fly.mobility_run import ROOT, load_spec
from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest
from human_fly.work_window import ZONE

QUAL=Path('artifacts/verification/mobility-review-runner-20261107')
NATIVE=Path('artifacts/verification/mobility-native-review-20261107')
VIEWER=Path('artifacts/verification/mobility-review-viewer-20261107')
SOURCES=('human_fly/mobility_review_reporting.py','scripts/review_mobility.py',
         'scripts/qualify_mobility_review_runner.py','tests/test_mobility_review_reporting.py',
         'ops/mobility-review-runner-20261107.md')


def checked_qualification(folder):
    report=json.loads((folder/'report.json').read_text());verified=json.loads((folder/'verified.json').read_text())
    if not report['passed'] or not verified['passed'] or digest(folder/'report.json')!=verified['report_sha256']:
        raise ValueError(f'Unverified qualification: {folder}')
    for p,h in report['source_sha256'].items():
        if digest(p)!=h:raise ValueError(f'Changed qualification source: {p}')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',type=Path,required=True);parser.add_argument('--seconds',type=float,default=600.)
    args=parser.parse_args()
    if not 120<=args.seconds<=1200 or os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Bound CPU-only review')
    checked_qualification(QUAL);native=checked_qualification(NATIVE);checked_qualification(PLAN)
    # Saved-trace visualization must also be ready before production evaluation.
    # It has not been implemented/qualified when this runner was prepared.
    checked_qualification(VIEWER)
    assert native['native_adapter_qualified'] and digest(PLAN/'cases.json')==native['cases_sha256']
    cases=json.loads((PLAN/'cases.json').read_text())['cases'];assert len(cases)==600
    torch.set_num_threads(1)
    actor,endpoint,spec=load_complete_actor(args.training)
    root=ROOT/'development';root.mkdir(parents=True,exist_ok=True)
    identity=dict(spec_sha256=digest(ROOT/'spec.json'),training=str(args.training),
        checkpoint_sha256=endpoint['checkpoint_artifacts']['learner.pt'],cases_sha256=native['cases_sha256'],
        runner_qualification_sha256=digest(QUAL/'report.json'),native_qualification_sha256=digest(NATIVE/'report.json'),
        viewer_qualification_sha256=digest(VIEWER/'report.json'),source_sha256={p:digest(p) for p in SOURCES})
    with (root/'review.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare_output(root,identity)
        # Any existing partial or changed shard refuses before constructing a world.
        rows,todo=saved_and_remaining(root,cases,identity)
        world=None;started=time.monotonic()
        def interrupted(signum,frame):raise RuntimeError(f'Review interrupted by signal{signum}; preserve partial case')
        signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
        try:
            if todo:
                old=json.loads(Path('artifacts/verification/common-native-review-20261106/report.json').read_text())
                for source in old['development_sources'].values():assert digest(source['path'])==source['sha256']
                world=MobilityReviewWorld()
                with ExitStack() as stack:
                    stack.enter_context(patch.object(world.teacher,'predict',side_effect=AssertionError('Teacher forbidden')))
                    stack.enter_context(patch('human_fly.teacher_distillation.reference_fields',side_effect=AssertionError('Reference query forbidden')))
                    for case in todo:
                        if time.monotonic()-started>=args.seconds-90:break
                        load_spec(ROOT/'spec.json')
                        folder=root/'cases'/case['id']
                        row=record_mobility_case(world,actor,case,folder)
                        save_case_receipt(folder,row,identity);rows.append(row)
                        write_json(root/'progress.json',dict(completed_cases=len(rows),target_cases=600,last_case=case['id']))
            result=dict(complete=len(rows)==600,completed_cases=len(rows),target_cases=600,identity=identity,
                teacher_queries=0 if world is None else world.teacher_calls,elapsed_seconds=time.monotonic()-started)
            if result['complete']:
                result.update(summarize(rows,cases));write_json(root/'report.json',result)
            else:result['reason']='ordinary-deadline'
            stamp=datetime.now(ZONE).strftime('%Y%m%dT%H%M%S%f')
            write_json(root/'segments'/(stamp+'.json'),result);print(json.dumps(result),flush=True)
        except BaseException as exc:
            write_json(root/'failure.json',dict(error=repr(exc),completed_cases=len(rows),automatic_retry=False));raise
        finally:
            if world is not None:world.close()


if __name__=='__main__':main()
