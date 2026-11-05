"""Launch bounded CPU work and attach its actual-runtime watcher automatically."""
import argparse
from datetime import datetime,timedelta
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
PILOT=ROOT/'artifacts/dynamics/transition-sequence-predictor-20261105'
ZONE=ZoneInfo('Europe/Tallinn')


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def command(args,**kwargs):
    return subprocess.run(args,cwd=ROOT,capture_output=True,text=True,timeout=20,check=True,**kwargs)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--engineering-check',action='store_true');parser.add_argument('--resume',type=Path);parser.add_argument('--segment',default='training');args=parser.parse_args()
    import re
    if args.engineering_check:assert args.segment=='training' and args.resume is None
    elif args.resume:assert re.fullmatch(r'training-resume-[1-9][0-9]*',args.segment)
    else:assert args.segment=='training'
    pilot=PILOT;pilot.mkdir(parents=True,exist_ok=True)
    name='transition-sequence-predictor-watch-check-admission' if args.engineering_check else 'transition-sequence-predictor-'+args.segment
    scope=f'human-fly-{name}-20261105';unit=scope+'-review'
    segment=pilot/('training-watch-check-admission' if args.engineering_check else args.segment)
    if segment.exists():raise RuntimeError('Refusing duplicate segment')
    status=json.loads(command(['aira','confine','--list','--owner','human-fly','--json']).stdout)['data']
    if any(x.get('owner')=='human-fly' for k in ('scopes','queued') for x in status.get(k,[])):
        raise RuntimeError('Another Human Fly scope is active or queued')
    if not args.engineering_check:
        check=json.loads((pilot/'training-watch-check-admission-launch.json').read_text())
        assert check['watcher_verified'] and check['engineering_check'] and check['watcher_service_result']=='success'
        assert check['launcher_sha256']==digest(Path(__file__))
    pause=ROOT/'ops/work-paused.md';pause_sha=digest(pause)
    runtime_dir=ROOT/'artifacts/runtime';known=set(runtime_dir.glob('*.jsonl'))
    output=segment.relative_to(ROOT);console=runtime_dir/(name+'-20261105-console.log')
    # Lightweight launcher stays outside the heavy scope. The owned AIRA job and
    # its process subtree are independently bounded even after this launcher exits.
    learner=['.venv/bin/python','-m','scripts.train_transition_sequence_predictor','--output',str(output),'--seconds','0' if args.engineering_check else '900']
    if args.resume:learner.extend(['--resume',str(args.resume)])
    limits=(90,120,150) if args.engineering_check else (960,990,1020)
    job=['aira','confine','--name',scope,'--owner','human-fly','--memory-reserve','2G','--memory-max','2G','--timeout',f'{limits[2]}s','--',
         'timeout','--signal=TERM','--kill-after=15s',f'{limits[1]}s','env','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','CUDA_VISIBLE_DEVICES=',
         '.venv/bin/python','-m','human_fly.runtime','--seconds',str(limits[0]),'--',*learner]
    receipt=dict(engineering_check=args.engineering_check,watcher_verified=False,segment=str(output),scope=scope,console=str(console.relative_to(ROOT)),
                 launcher_sha256=digest(Path(__file__)),pause_sha256=pause_sha,command=job)
    record_path=pilot/(segment.name+'-launch.json');proc=None;unit_started=False
    def interrupted(*_):raise RuntimeError('Launch interrupted')
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupted)
    try:
        with console.open('x') as stream:proc=subprocess.Popen(job,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        receipt['aira_supervisor_pid']=proc.pid
        admission_deadline=time.monotonic()+1800;runtime=None
        while time.monotonic()<admission_deadline:
            if digest(pause)!=pause_sha:raise RuntimeError('Pause marker changed before watcher attachment')
            matches=[]
            for path in set(runtime_dir.glob('*.jsonl'))-known:
                try:first=json.loads(path.read_text().splitlines()[0])
                except (IndexError,json.JSONDecodeError):continue
                if first.get('event')=='start' and first.get('command')==learner:matches.append((path,first))
            if len(matches)>1:raise RuntimeError('Ambiguous runtime ownership')
            if matches:runtime,start=matches[0];break
            if proc.poll() is not None:raise RuntimeError('Owned job exited before runtime binding')
            time.sleep(.25)
        if runtime is None:raise RuntimeError('Bounded admission wait expired')
        assert not start['gpu'] and not start['overnight']
        cgroup=Path(start['cgroup']);assert scope in str(cgroup) and str(cgroup).endswith('@human-fly')
        pid=int(start['supervisor_pid']);stat=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        assert stat[0]!='Z' and stat[19]==str(start['supervisor_start_ticks'])
        assert str(cgroup).removeprefix('/sys/fs/cgroup') in Path(f'/proc/{pid}/cgroup').read_text()
        receipt.update(runtime_record=str(runtime.relative_to(ROOT)),runtime_start=start,host_identity_verified=True)
        deadline=datetime.fromisoformat(start['time'])+timedelta(seconds=limits[0]+180)
        alarm_name=segment.name+'-completion'
        alarm=['.venv/bin/python','-m','scripts.transition_sequence_predictor_review_alarm','--training',str(segment),'--runtime-record',str(runtime),
               '--deadline',deadline.isoformat(),'--pause-sha256',pause_sha,'--alarm-name',alarm_name]
        dry=json.loads(command([*alarm,'--dry-run']).stdout);assert dry['pause_matches'];receipt['watcher_dry_run']=dry
        if args.engineering_check:alarm.append('--verify-service')
        service=['systemd-run','--user','--unit',unit,'--property=RuntimeMaxSec=1300','--property=MemoryMax=256M',
                 '--property=CPUQuota=10%','--property=Nice=10',f'--working-directory={ROOT}',str(ROOT/alarm[0]),*alarm[1:]]
        receipt['watcher_start']=command(service).stdout;unit_started=True
        if args.engineering_check:
            verification=pilot/(alarm_name+'-service-check.json');end=time.monotonic()+30
            while not verification.exists() and time.monotonic()<end:time.sleep(.25)
            checked=json.loads(verification.read_text());assert checked['pause_matches'] and checked['runtime_record']==str(runtime)
            # Wait for systemd's final status, not merely the receipt write.
            while time.monotonic()<end:
                status=command(['systemctl','--user','show',unit,'--property=ActiveState','--property=Result','--property=ExecMainStatus']).stdout
                values=dict(line.split('=',1) for line in status.splitlines())
                if values.get('ActiveState')=='inactive':break
                time.sleep(.25)
            assert values=={'Result':'success','ExecMainStatus':'0','ActiveState':'inactive'},values
            receipt['watcher_service_result']='success'
        else:
            status=command(['systemctl','--user','show',unit,'--property=ActiveState','--property=MemoryMax','--property=RuntimeMaxUSec']).stdout
            values=dict(line.split('=',1) for line in status.splitlines());assert values['ActiveState']=='active' and values['MemoryMax']=='268435456',values
            receipt['watcher_properties']=values
        receipt.update(watcher_verified=True,watcher_unit=unit,deadline=deadline.isoformat(),created_at=datetime.now(ZONE).isoformat())
    except BaseException as exc:
        receipt['error']=repr(exc)
        if unit_started:
            subprocess.run(['systemctl','--user','stop',unit],cwd=ROOT,timeout=20,capture_output=True)
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=10)
        raise
    finally:
        record_path.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
