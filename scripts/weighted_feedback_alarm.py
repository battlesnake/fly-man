"""Bounded same-thread review for this pilot, including queued AIRA admission."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time

from human_fly.work_window import ZONE
from scripts.nightly_alarm import ROOT,CODEX,THREAD

PILOT=ROOT/'artifacts/repertoire/correction-weighted-fit-20261105'
QUAL=ROOT/'artifacts/verification/correction-weighted-fit-20261105'
PAUSE=ROOT/'ops/work-paused.md'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def process_matches(pid,ticks,name):
    try:
        stat=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:return False
    return stat[0]!='Z' and stat[19]==str(ticks) and name.encode() in cmd and any(b'aira' in c for c in cmd[:2])


def outcome(args,deadline):
    if digest(PAUSE)!=args.pause_sha256:return 'pause-marker-changed'
    if (PILOT/'pipeline-complete.json').exists():return 'review-already-completed'
    directory=QUAL if args.stage=='qualification' else PILOT/args.segment
    if (directory/'failure.json').exists():return args.stage+'-failed'
    path=directory/('report.json' if args.stage=='qualification' else 'result.json')
    if path.exists():
        try:report=json.loads(path.read_text())
        except json.JSONDecodeError:report=None
        if report is not None:return args.stage+'-finished'
    if not process_matches(args.supervisor_pid,args.start_ticks,args.scope):return 'supervisor-exited'
    if datetime.now(ZONE)>=deadline:return 'review-deadline'
    return None


def message(args,reason):
    return f'''Scheduled correction-weighted feedback review ({datetime.now(ZONE).isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. This alarm adds
no permission. Check actual Tallinn time, latest user messages, ops/work-paused.md,
ops/gpu-hold.md, latest docs/progress.md and ops/next-review-request.md. Inspect BOTH
AIRA scopes and queued requests; never duplicate an active continuation. No sub-agents.

Read ops/correction-weighted-fit-20261105.md. This watcher monitors ONLY
{args.stage}, scope {args.scope}, supervisor {args.supervisor_pid}, segment {args.segment}.
Check actual console/result/failure and ownership; a queued job is not completed.
Qualification root: artifacts/verification/correction-weighted-fit-20261105.
Production root: artifacts/repertoire/correction-weighted-fit-20261105.
The new 26-update changed-sampler qualification must pass before fresh production.
Do not repeat it if complete. It reuses sealed native/base qualification and checks
exact optimizer/RNG restoration; all engineering weights are excluded.

The fixed production method is exactly4096 supervised updates from initializer7d09…,
never the rejected770… or collection-only b6ef… actor. First2048 use original teacher
rows; last2048 use64 original/32 first-takeover/32 later-teacher rows. All commands
pass through the fixed graph; physical-state actor has no clock/phase/reference.
Existing4800+3825 teacher labels are reused; no new data collection or DAgger round.
Launch scripts.train_weighted_feedback --output <root>/training --seconds1500 only
after qualification and source/hash checks. CPU2GiB,1500/1560/1590/1620s learner/
runtime/outer/AIRA limits, runtime --overnight. At a normal deadline resume ONLY
this fixed endpoint with exact optimizer/RNG and verified checkpoint. Failed actors
cannot resume and intermediates cannot be selected. Bind any continuation watcher
to the actual owned host supervisor/start ticks; do not duplicate an existing one.

At complete4096 endpoint use scripts.review_weighted_feedback --training <actual
completed segment> in bounded2GiB CPU AIRA/runtime. Same eight six-second calm
starts40–47, >=6/8 admission and zero invalids; conditional8 mild pulses only after
admission. Preserve full falls and final-test separation; retained pins unchanged.
Build scripts.build_feedback_distillation_preview --weighted --output <root>/viewer,
then scripts/check_mocap_preview.mjs <viewer> <actual build clip count> physical in
software rendering. Inspect actual screenshots. Short-screen admission does not
establish robust walking, large-impulse recovery or the requested repertoire.

Prior feedback fit is COMPLETE/REJECTED0/8; all physics and frozen fit-error audit
are complete. First-takeover action error was about10x ordinary teacher error;
that motivates the new weight, not a causal diagnosis or guarantee. The old36-run
gallery v1/v2/v3 passed browser interaction checks, but the latter floor grids
failed visual inspection. An8m nearby grid and selected-clip checker are prepared;
v4 build/visual verification may still be pending. Read latest progress; do not
repeat old physics or mislabel a viewer as visually accepted. Teacher adapter and
closed-loop controls are complete (8/8 matched,16/16 teaching bank), privileged
teacher results, not graph skills. Both earlier mocap endpoints are rejected.

CPU/light work remains authorized. GPU hold expired5Nov01:00 unless superseded;
night00:30–08:30 permits unpaced GPU only with verified monitoring and8GB aggregate
cap. Daytime GPU requires synchronized5ms work/10ms pauses,<10GB. This overnight
batch stops experiments08:15,jobs08:25,reports08:30. AIRA for heavy jobs, bounded
timeouts, task scratch under/home/mark/tmp. No unrelated jobs or paid compute.
Continue measured research/iteration if the hypothesis fails; record results,
costs, artifacts, ownership and concrete next steps in progress.md and this chat.
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('qualification','training'),required=True)
    p.add_argument('--scope',required=True);p.add_argument('--supervisor-pid',type=int,required=True)
    p.add_argument('--start-ticks',required=True);p.add_argument('--deadline',required=True)
    p.add_argument('--pause-sha256',required=True);p.add_argument('--segment',default='training')
    p.add_argument('--alarm-name',required=True);p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();deadline=datetime.fromisoformat(a.deadline)
    assert deadline.tzinfo and 0<(deadline-datetime.now(ZONE)).total_seconds()<=3600
    for value in (a.segment,a.alarm_name,a.scope):assert value and all(c in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in value)
    assert a.scope.startswith('human-fly-weighted-fit-') and a.segment.startswith('training')
    if a.dry_run:
        print(json.dumps(dict(process_matches=process_matches(a.supervisor_pid,a.start_ticks,a.scope),
                             pause_matches=digest(PAUSE)==a.pause_sha256,current_outcome=outcome(a,deadline),
                             deadline=deadline.isoformat(),command=[CODEX,'queue','--resume','--thread',THREAD],
                             message=message(a,'dry-run')),indent=2));return
    PILOT.mkdir(parents=True,exist_ok=True)
    with (PILOT/(a.alarm_name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=PILOT/(a.alarm_name+'-result.json')
        if path.exists():return
        while True:
            reason=outcome(a,deadline)
            if reason:break
            time.sleep(20)
        result=dict(reason=reason,created_at=datetime.now(ZONE).isoformat(),queued=False,
                    scope=a.scope,supervisor_pid=a.supervisor_pid,start_ticks=a.start_ticks)
        if reason not in ('pause-marker-changed','review-already-completed'):
            try:
                r=subprocess.run([CODEX,'queue','--resume','--thread',THREAD,'--message',message(a,reason)],
                                 cwd=ROOT,timeout=60,capture_output=True,text=True)
                result.update(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,queued=r.returncode==0)
            except subprocess.TimeoutExpired:result['error']='Queue timed out; delivery unknown; no automatic retry.'
        path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
