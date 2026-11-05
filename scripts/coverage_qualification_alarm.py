"""Bounded review of the queued CUDA qualification; never launches compute."""
import argparse
from datetime import datetime
import fcntl
import json
import subprocess
import time

from scripts.nightly_alarm import ROOT,CODEX,THREAD
from scripts.weighted_feedback_alarm import digest,process_matches
from human_fly.work_window import ZONE

QUAL=ROOT/'artifacts/verification/noise-coverage-fit-20261105'
PILOT=ROOT/'artifacts/repertoire/noise-coverage-fit-20261105'
PAUSE=ROOT/'ops/work-paused.md'
SCOPES=('human-fly-coverage-cuda-qualification-20261105','human-fly-coverage-cuda-qualification-retry-20261105')


def outcome(args,deadline):
    if digest(PAUSE)!=args.pause_sha256:return 'pause-marker-changed'
    if (PILOT/'pipeline-complete.json').exists():return 'review-already-completed'
    if (QUAL/'report.json').exists():
        try:r=json.loads((QUAL/'report.json').read_text())
        except json.JSONDecodeError:r=None
        if r is not None:return 'qualification-finished'
    if not process_matches(args.supervisor_pid,args.start_ticks,args.scope):return 'qualification-supervisor-exited'
    if datetime.now(ZONE)>=deadline:return 'qualification-review-deadline'
    return None


def message(args,reason):
    return f'''Scheduled coverage CUDA qualification review ({datetime.now(ZONE).isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. Check actual
Tallinn time,latest user messages,ops/work-paused.md,ops/gpu-hold.md,latest progress
and ops/next-review-request.md. This alarm grants no permission. No sub-agents.
Inspect BOTH owned AIRA scopes and queued requests and active continuations.

Read ops/noise-coverage-fit-20261105.md. This monitors ONLY qualification scope
{args.scope}, supervisor{args.supervisor_pid}/startticks{args.start_ticks}.
Console artifacts/runtime/{args.scope.removeprefix('human-fly-')}-console.log;
report artifacts/verification/noise-coverage-fit-20261105/report.json. A queued
job is not complete. Check actual report/runtime/VRAM,never duplicate it. Any
engineering failure must be preserved; no engineering actor may seed production.

The new fixed endpoint is16384 supervised updates from fresh7d09,first2048 original
teacher rows,then64original/64qualified noisy-state continuation rows per batch.
Source is scripts.train_coverage_fit; production root
artifacts/repertoire/noise-coverage-fit-20261105. Production may start only after
actual48-update original/mixed exact optimizer/RNG and CPU/CUDA parity qualification
passes. Use /home/mark/tmp/human-fly/venv-cuda/bin/python for CUDA children;
repository .venv is CPU-only. The original mislaunch failed before updates and
is preserved under noise-coverage-fit-20261105-cpu-environment-failure. Do not
repeat or duplicate the corrected retry. CPU guard tests30/30 and GPU preflight
are already complete. Use3GiB
host/VRAM reservations,1200/1260/1290/1320s learner/runtime/outer/AIRA bounds,
--gpu overnight,allocator2GB,aggregate7GB watchdog/8GB cap. Bind a completion
watcher to actual runtime. New entrypoint is night-only,not qualified for daytime.

At complete16384 use scripts.review_coverage_fit on CPU3GiB. Calm6s>=6/8 with zero
invalid,only then mild pulses6s>=6/8,only then calm30s>=6/8; all required. Build
build_feedback_distillation_preview --coverage,check actual clip count using
software browser,inspect falls. Preserve pins/final tests. No intermediate choice
or failed actor resume. Normal deadlines continue only the same fixed endpoint.

Both earlier4096 fits are rejected0/8 and fully reviewed. Noisy-teacher control,
6400 decisions,8/8 noisy sources,64/64 pure branches,4800 admitted rows andten-run
viewer are complete; do not repeat. This is privileged teacher evidence,not graph
skills. Continue measured iteration after failures. Stop new experiments08:15,
jobs08:25,report08:30. Heavy jobs require AIRA,bounds and scratch under/home/mark/tmp.
Record actual outcomes,costs,artifacts and active ownership in progress.md.
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--supervisor-pid',type=int,required=True);p.add_argument('--start-ticks',required=True)
    p.add_argument('--deadline',required=True);p.add_argument('--pause-sha256',required=True)
    p.add_argument('--scope',choices=SCOPES,required=True)
    p.add_argument('--alarm-name',default='qualification-alarm')
    p.add_argument('--dry-run',action='store_true');a=p.parse_args();deadline=datetime.fromisoformat(a.deadline)
    assert deadline.tzinfo and 0<(deadline-datetime.now(ZONE)).total_seconds()<=3600
    assert a.alarm_name and all(c in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in a.alarm_name)
    result=dict(process_matches=process_matches(a.supervisor_pid,a.start_ticks,a.scope),
                pause_matches=digest(PAUSE)==a.pause_sha256,deadline=deadline.isoformat(),
                current_outcome=outcome(a,deadline),message=message(a,'dry-run'))
    if a.dry_run:print(json.dumps(result,indent=2));return
    PILOT.mkdir(parents=True,exist_ok=True)
    with (PILOT/(a.alarm_name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=PILOT/(a.alarm_name+'-result.json')
        if path.exists():return
        while True:
            reason=outcome(a,deadline)
            if reason:break
            time.sleep(20)
        result=dict(reason=reason,created_at=datetime.now(ZONE).isoformat(),queued=False)
        if reason not in ('pause-marker-changed','review-already-completed'):
            try:
                r=subprocess.run([CODEX,'queue','--resume','--thread',THREAD,'--message',message(a,reason)],
                                 cwd=ROOT,timeout=60,capture_output=True,text=True)
                result.update(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,queued=r.returncode==0)
            except subprocess.TimeoutExpired:result['error']='Queue timed out; delivery unknown; no automatic retry.'
        path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
