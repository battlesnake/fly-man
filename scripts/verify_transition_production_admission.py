"""Read-only admission verification; completed training has its own review alarm."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time

from scripts.nightly_alarm import ROOT,CODEX,THREAD
from scripts.weighted_feedback_alarm import process_matches
from human_fly.work_window import ZONE

PILOT=ROOT/'artifacts/dynamics/transition-sequence-predictor-20261105'
QUAL=ROOT/'artifacts/verification/transition-sequence-predictor-20261105'
SCOPE='human-fly-transition-sequence-predictor-training-20261105'
PAUSE=ROOT/'ops/work-paused.md'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_launch():
    receipt=PILOT/'training-launch.json';launch=json.loads(receipt.read_text())
    assert not launch['engineering_check'] and launch['watcher_verified'] and launch['host_identity_verified']
    assert launch['scope']==SCOPE and launch['segment']=='artifacts/dynamics/transition-sequence-predictor-20261105/training'
    assert launch['launcher_sha256']==digest(ROOT/'scripts/start_transition_sequence_predictor_admission.py')
    operational=json.loads((PILOT/'admission-launcher-verification.json').read_text())
    assert operational['verified'] and operational['new_launcher_sha256']==launch['launcher_sha256']
    assert digest(ROOT/'ops/transition-admission-20261105.md')==operational['spec_sha256']
    qualified=json.loads((QUAL/'report.json').read_text());assert qualified['passed'] and not (QUAL/'failure.json').exists()
    for p,h in qualified['source_sha256'].items():assert digest(ROOT/p)==h,p
    for p,h in qualified['retained_pin_sha256'].items():
        pin=json.loads((ROOT/p).read_text());assert digest(ROOT/p)==h and digest(ROOT/pin['checkpoint'])==pin['checkpoint_sha256']
    runtime=ROOT/launch['runtime_record'];start=json.loads(runtime.read_text().splitlines()[0])
    assert start==launch['runtime_start'] and start['event']=='start' and not start['gpu']
    expected=['.venv/bin/python','-m','scripts.train_transition_sequence_predictor','--output',launch['segment'],'--seconds','900']
    assert start['command']==expected and not start['overnight']
    pid=int(start['supervisor_pid']);stat=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    assert stat[0]!='Z' and stat[19]==str(start['supervisor_start_ticks'])
    cgroup=Path(start['cgroup']);assert SCOPE in str(cgroup) and str(cgroup).endswith('@human-fly')
    assert str(cgroup).removeprefix('/sys/fs/cgroup') in Path(f'/proc/{pid}/cgroup').read_text()
    cap=int((cgroup/'memory.max').read_text());current=int((cgroup/'memory.current').read_text());peak=int((cgroup/'memory.peak').read_text())
    assert cap==2147483648 and 0<current<=cap
    props=subprocess.run(['systemctl','--user','show',launch['watcher_unit'],'--property=ActiveState','--property=MemoryMax','--property=RuntimeMaxUSec'],check=True,capture_output=True,text=True,timeout=20).stdout
    properties=dict(line.split('=',1) for line in props.splitlines());assert properties['ActiveState']=='active' and properties['MemoryMax']=='268435456'
    return dict(verified=True,created_at=datetime.now(ZONE).isoformat(),runtime_record=launch['runtime_record'],runtime_start=start,
                launch_receipt_sha256=digest(receipt),qualification_sha256=digest(QUAL/'report.json'),core_sources=len(qualified['source_sha256']),
                operational_launcher_sha256=launch['launcher_sha256'],retained_pins_verified=True,
                memory_current_bytes=current,memory_peak_bytes=peak,memory_cap_bytes=cap,watcher_unit=launch['watcher_unit'],watcher_properties=properties,
                gpu=False,scope='Process and resource verification only; no intermediate model evaluation')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--supervisor-pid',type=int,required=True);p.add_argument('--start-ticks',required=True)
    p.add_argument('--deadline',required=True);p.add_argument('--pause-sha256',required=True);p.add_argument('--dry-run',action='store_true');args=p.parse_args()
    deadline=datetime.fromisoformat(args.deadline);assert deadline.tzinfo and 0<(deadline-datetime.now(ZONE)).total_seconds()<=2100
    initial=dict(process_matches=process_matches(args.supervisor_pid,args.start_ticks,SCOPE),pause_matches=digest(PAUSE)==args.pause_sha256,deadline=deadline.isoformat(),scope=SCOPE)
    if args.dry_run:print(json.dumps(initial));return
    with (PILOT/'production-admission-verifier.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out=PILOT/'production-admission-verifier-result.json'
        if out.exists():return
        report={**initial,'verified':False,'review_queued':False}
        try:
            while True:
                if digest(PAUSE)!=args.pause_sha256:
                    report['reason']='pause-marker-changed';return
                path=PILOT/'training-launch.json'
                if path.exists():
                    try:launch=json.loads(path.read_text())
                    except json.JSONDecodeError:launch=None
                    if launch is not None:
                        if launch.get('error'):raise RuntimeError(launch['error'])
                        if launch.get('watcher_verified'):
                            verified=verify_launch();target=PILOT/'launch-verified.json';assert not target.exists()
                            target.write_text(json.dumps(verified,indent=2)+'\n');report.update(verified=True,reason='admission-and-endpoint-watcher-verified',verification_sha256=digest(target));return
                if not process_matches(args.supervisor_pid,args.start_ticks,SCOPE):raise RuntimeError('Owned AIRA supervisor exited before verified attachment')
                if datetime.now(ZONE)>=deadline:raise RuntimeError('Bounded admission verification deadline')
                time.sleep(15)
        except BaseException as exc:
            report.update(reason='admission-verification-needs-review',error=repr(exc))
            message=f'''Scheduled transition predictor admission review ({datetime.now(ZONE).isoformat()}).
Continue authorized Human Fly work; this adds no permission. Check actual time,
latest messages, pause/hold markers, progress and next-review. No duplicates or
sub-agents; inspect BOTH AIRA scopes and queued requests. Read
ops/transition-admission-20261105.md and ops/transition-sequence-predictor-20261105.md.
The bounded read-only verifier needs review: {exc!r}. Inspect actual
artifacts/dynamics/transition-sequence-predictor-20261105/training-launch.json,
training result/failure, runtime and production-admission-verifier-result.json.
Never assume training started or completed, and never duplicate an owned job.
Qualification and actual watcher check already passed; do not repeat them.
Use scripts.start_transition_sequence_predictor_admission for any valid continuation,
never the original600s helper. Same fresh20k/60k endpoint, fixed sources/data/gates;
failed actors cannot resume and intermediates cannot be selected. At full completion
use scripts.review_transition_sequence_predictor then six-plot inspection.
Preserve retained motor pins and final tests. CPU2GiB/one thread, bounded AIRA.
No GPU needed; honor later pauses. Record actual outcomes and continue measured work.'''
            try:
                result=subprocess.run([CODEX,'queue','--resume','--thread',THREAD,'--message',message],cwd=ROOT,capture_output=True,text=True,timeout=60)
                report.update(review_queued=result.returncode==0,queue_returncode=result.returncode,queue_stdout=result.stdout,queue_stderr=result.stderr)
            except subprocess.TimeoutExpired:
                report['queue_error']='Delivery unknown after timeout; no automatic retry.'
        finally:
            report['finished_at']=datetime.now(ZONE).isoformat();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
