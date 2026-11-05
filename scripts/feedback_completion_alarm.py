"""Bounded same-thread review watcher, including AIRA's pre-admission queue."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time

from scripts.nightly_alarm import ROOT,CODEX,THREAD
from human_fly.work_window import ZONE

PILOT=ROOT/'artifacts/repertoire/feedback-distillation-20261105'
PAUSE=ROOT/'ops/work-paused.md'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def process_matches(pid,ticks):
    try:
        parts=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    except FileNotFoundError:return False
    return parts[0]!='Z' and parts[19]==str(ticks) and 'aira' in command and 'human-fly-feedback-final-review-2g-20261105' in command


def outcome(now,deadline,pid,ticks,pause_hash):
    if digest(PAUSE)!=pause_hash:return 'pause-marker-changed'
    if (PILOT/'pipeline-complete.json').exists():return 'review-already-completed'
    review=PILOT/'final-review'
    if (review/'failure.json').exists():return 'physical-review-failed'
    if (review/'report.json').exists():
        try:report=json.loads((review/'report.json').read_text())
        except json.JSONDecodeError:report={}
        if report.get('completed'):return 'physical-review-completed'
    if not process_matches(pid,ticks):return 'review-supervisor-exited'
    if now>=deadline:return 'review-deadline'
    return None


def message(reason,now):
    return f'''Scheduled feedback-distillation review ({now.isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. This alarm
adds no permission. Check actual Tallinn time, latest user messages,
ops/work-paused.md, ops/gpu-hold.md, docs/progress.md and ops/next-review-request.md.
Inspect BOTH AIRA scopes and queued requests and active continuations. Do not
duplicate the pending review. No sub-agents. Respect later gaming/stop requests.

Read ops/feedback-distillation-20261105.md. The fixed4096 supervised endpoint is
COMPLETE, SHA770ec4766176d6ab589b5c8dc3e75ea7f2f84349e887ce283ba7159682ec01cd,
at artifacts/repertoire/feedback-distillation-20261105/training-stage2/checkpoint-004096.pt.
Both stages, all optimizer/RNG checks,16 teacher walks,initial0/8 physical review,
63 teacher takeover branches/51 admitted/3825 labels and coverage audit are
complete. Do not repeat, resume the completed endpoint or select intermediates.
All graph commands use physical-only2304 inputs,no reference/phase/clock. Later
task-only learning must remove teacher/reference losses. No learned gain is
assumed from training or teacher performance.

This watcher monitors ONLY the endpoint physical review. Check final-review/
report.json/failure.json and artifacts/runtime/feedback-final-review-2g-20261105-console.log.
The original3GiB request was cancelled while QUEUED before any physics; its
single2GiB replacement is human-fly-feedback-final-review-2g-20261105,
supervisor1751667,session81621. It may still be queued/running. Never launch a
duplicate. CPU2GiB,600/630/660s runtime/outer/AIRA,--overnight. If no result,
inspect actual owned runtime rather than assuming completion. Qualification and
source/data hashes must remain unchanged; no failed actor may resume.

At complete review, inspect all eight calm results and conditional eight mild
pulses. Gate>=6/8 calm,not merely improvement over initializer0/8; no numerical
invalids. Then run scripts.build_feedback_distillation_preview and
scripts/check_mocap_preview.mjs <pilot>/viewer <viewer/build.json clip count>
physical in bounded CPU/AIRA with software Chrome. Inspect selected endpoint
success/fall and teacher-takeover screenshots. Gallery includes all teacher,
initial and endpoint trials plus two admitted/two failed teaching branches.
Save pipeline receipt and decision. A six-second pass is not sustained recovery,
strong-push control, a learned repertoire or checkpoint promotion. Retained pins
and unopened final tests stay unchanged. Continue measured research/iteration
if rejected; do not reopen failed gates or resume this actor after rejection.

Teacher adapter, constraint-covariance diagnosis and24-run teacher-control viewer
are complete. Both teacher controls8/8,then bank16/16; those are privileged
teacher results. See docs/mocap-learning-diagnostics.md and completed RL research.
The quaternion65k and broad262144 mocap actors are rejected and fully reviewed.
Requested normal/sport/dance/martial repertoire remains unfinished.

Use aira confine,bounded jobs,task scratch under/home/mark/tmp. CPU work is
authorized. GPU hold expired01:00 unless superseded; night00:30–08:30 permits
unpaced GPU with8GB aggregate project limit and verified watchdogs. Daytime
heavyGPU requires synchronized5ms work/10ms pauses and<10GB. This autonomous
batch stops experiments08:15,jobs08:25,report08:30. No unrelated jobs or paid
compute. Record actual evidence,costs,artifacts,next steps and report honestly.
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deadline',required=True);p.add_argument('--supervisor-pid',type=int,required=True)
    p.add_argument('--start-ticks',required=True);p.add_argument('--pause-sha256',required=True)
    p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    deadline=datetime.fromisoformat(a.deadline);now=datetime.now(ZONE)
    if deadline.tzinfo is None or not 0<(deadline-now).total_seconds()<=3600:raise ValueError('Aware deadline within one hour required')
    current=lambda:outcome(datetime.now(ZONE),deadline,a.supervisor_pid,a.start_ticks,a.pause_sha256)
    if a.dry_run:
        print(json.dumps(dict(deadline=deadline.isoformat(),pause_matches=digest(PAUSE)==a.pause_sha256,
                             process_matches=process_matches(a.supervisor_pid,a.start_ticks),current_outcome=current(),
                             command=[CODEX,'queue','--resume','--thread',THREAD],message=message('dry-run',now)),indent=2));return
    with (PILOT/'physical-completion-alarm.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=PILOT/'physical-completion-alarm-result.json'
        if path.exists():return
        while True:
            reason=current()
            if reason:break
            time.sleep(20)
        now=datetime.now(ZONE);result=dict(time=now.isoformat(),reason=reason,queued=False,
                                         supervisor_pid=a.supervisor_pid,start_ticks=a.start_ticks)
        if reason not in ('pause-marker-changed','review-already-completed'):
            try:
                done=subprocess.run([CODEX,'queue','--resume','--thread',THREAD,'--message',message(reason,now)],
                                    cwd=ROOT,timeout=60,capture_output=True,text=True)
                result.update(returncode=done.returncode,stdout=done.stdout,stderr=done.stderr,queued=done.returncode==0)
            except subprocess.TimeoutExpired:result['error']='Queue command timed out; delivery unknown; no retry.'
        path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
