"""Two disjoint bounded CPU lanes for the already-qualified physical reviews."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

from human_fly.common_review_batch import completed_endpoint, digest
from human_fly.runtime import seconds_available
from human_fly.work_window import accepts_new_batch
from scripts.run_common_student_batch import next_segment

ROOT=Path('artifacts/repertoire/common-students-20261106')


def completed_training(folder, campaign_hash, target):
    """Read only complete result records; never adopt an active or failed fit."""
    folder=Path(folder)
    for path in folder.glob('training*'):
        if not path.is_dir():continue
        if (path/'failure.json').exists():raise ValueError('Failed fit requires explicit review')
        if not (path/'result.json').exists():return None
    selection=next_segment(folder.parent.parent,folder.name,campaign_hash,target)
    return Path(selection['training']) if selection['complete'] else None


def write(path, data):
    pending=path.with_suffix('.pending');pending.write_text(json.dumps(data,indent=2)+'\n');pending.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lane',type=int,choices=(0,1),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=1440)
    args=parser.parse_args()
    if not 180<=args.seconds<=1440:raise ValueError('Bound CPU batch')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only review requires CUDA hidden')
    available=seconds_available(datetime.now(ZoneInfo('Europe/Tallinn')),args.seconds+30)
    deadline=time.monotonic()+min(args.seconds,available-30)
    spec_path=ROOT/'campaign.json';spec=json.loads(spec_path.read_text());spec_hash=digest(spec_path)
    for kind in ('graph','mlp','gru'):
        report=json.loads((ROOT/f'runs/{kind}-160000-61106111/development/report.json').read_text())
        if not report['complete'] or report['completed_cases']!=500:raise ValueError('Finish the first paired review before batch scheduling')
    args.output.mkdir(parents=True,exist_ok=False)
    lock=(ROOT/f'physical-lane-{args.lane}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    report=dict(complete=False,lane=args.lane,campaign_sha256=spec_hash,segments=[],skipped_complete=[],pending_fits=[],
                source_sha256={p:digest(p) for p in [__file__,'scripts/prepare_common_review_output.py',
                 'scripts/review_common_student.py','scripts/run_common_student_batch.py',
                 'ops/common-physical-batching-20261106.md']})
    started=time.monotonic()
    try:
        for run in spec['order'][args.lane::2]:
            for path,expected in spec['pause_marker_sha256'].items():assert digest(path)==expected,'Pause/hold changed'
            if not accepts_new_batch(datetime.now(ZoneInfo('Europe/Tallinn'))):
                report['reason']='night_launch_window_ended';break
            training=completed_training(ROOT/'runs'/run,spec_hash,spec['runs'][run]['target_updates'])
            if training is None:
                report['pending_fits'].append(run);continue
            _,endpoint,_=completed_endpoint(training,spec_path)
            output=training.parent/'development'
            if (output/'failure.json').exists():raise ValueError('Failed physical review requires explicit audit')
            if (output/'report.json').exists():
                done=json.loads((output/'report.json').read_text())
                assert done['complete'] and done['completed_cases']==500
                assert done['identity']['checkpoint_sha256']==endpoint['checkpoint_sha256']
                assert done['identity']['campaign_sha256']==spec_hash and done['run']==run
                report['skipped_complete'].append(run);continue
            remaining=deadline-time.monotonic()
            if remaining<180:
                report['reason']='ordinary-batch-deadline';break
            common=['--training',str(training),'--output',str(output)]
            launch=dict(run=run,training=str(training),output=str(output))
            report['active']=launch;write(args.output/'progress.json',report)
            with (args.output/(run+'.log')).open('x') as console:
                subprocess.run(['.venv/bin/python','-m','scripts.prepare_common_review_output',*common],
                               check=True,timeout=min(45,remaining),stdout=console,stderr=subprocess.STDOUT)
                remaining=deadline-time.monotonic()
                subprocess.run(['.venv/bin/python','-m','scripts.review_common_student',*common,
                                '--seconds',str(min(600,remaining-30))],check=True,timeout=remaining,
                               stdout=console,stderr=subprocess.STDOUT)
            segments=sorted((output/'segments').glob('202*.json'));assert segments
            result=json.loads(segments[-1].read_text());assert result['run']==run
            report['segments'].append(dict(**launch,complete=result['complete'],completed_cases=result['completed_cases'],
                                          segment_sha256=digest(segments[-1])))
            report.pop('active');write(args.output/'progress.json',report)
            if not result['complete']:
                assert result['reason']=='ordinary-deadline'
                report['reason']='ordinary-review-deadline';break
        else:
            report['complete']=not report['pending_fits'];report['reason']='lane_complete' if report['complete'] else 'waiting_for_fixed_endpoints'
        report['elapsed_seconds']=time.monotonic()-started;write(args.output/'result.json',report)
    except BaseException as error:
        report.update(error=repr(error),elapsed_seconds=time.monotonic()-started);write(args.output/'failure.json',report);raise
    finally:
        lock.close()


if __name__=='__main__':main()
