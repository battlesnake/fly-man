"""Durable bounded CPU qualification; existing generic exact-owner watcher."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time

from human_fly.recurrent_mobility_run import QUAL, service_bound
from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest
from human_fly.work_window import ZONE

PROJECT=Path(__file__).resolve().parents[1]
LIMITS={'full':(600,6),'native':(300,4),'runner':(900,6)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=tuple(LIMITS));p.add_argument('--worker',type=Path)
    p.add_argument('--verify',choices=tuple(LIMITS));a=p.parse_args()
    if a.worker:
        job=json.loads(a.worker.read_text());stage=job['stage']
        out=a.worker.parent/'worker-result.json'
        if digest(__file__)!=job['launcher_sha256']:raise ValueError('Launcher changed in queue')
        for name,sha in job['source_sha256'].items():
            if digest(name)!=sha:raise ValueError(f'Queued source changed:{name}')
        if digest('ops/work-paused.md')!=job['pause'] or digest('ops/gpu-hold.md')!=job['hold']:
            raise ValueError('Pause/hold changed')
        service_bound(datetime.now(ZONE))
        remaining=job['shutdown_epoch']-time.time()-45
        if remaining<LIMITS[stage][0]+15:
            write_json(out,dict(work_ran=False,returncode=0,reason='Late queue admission; zero work'));return
        cmd=['.venv/bin/python','-m','scripts.qualify_recurrent_mobility','--stage',stage]
        done=subprocess.run(cmd,timeout=LIMITS[stage][0])
        write_json(out,dict(work_ran=True,returncode=done.returncode,finished_at=datetime.now(ZONE).isoformat()))
        raise SystemExit(done.returncode)
    stage=a.verify or a.stage
    if not stage:raise ValueError('Require stage')
    name=f'human-fly-recurrent-{stage}-20261107'
    receipt=Path('artifacts/runtime')/f'recurrent-{stage}-20261107'
    if a.verify:
        service=dict(x.split('=',1) for x in subprocess.check_output(['systemctl','--user','show',name+'.service',
            '-p','ActiveState','-p','Result','-p','ExecMainStatus'],text=True).splitlines())
        if service!={'ActiveState':'inactive','Result':'success','ExecMainStatus':'0'}:raise ValueError(service)
        worker=json.loads((receipt/'worker-result.json').read_text());scope=json.loads((receipt/'scope.json').read_text())
        if not worker['work_ran'] or worker['returncode'] or not scope['ran'] or scope['exit'] or scope['terminated_by']!='normal':raise ValueError('No normal admitted exit')
        report=QUAL/stage/'report.json';data=json.loads(report.read_text())
        if not data['passed'] or (report.parent/'failure.json').exists():raise ValueError('Qualification failed')
        for path,sha in data['source_sha256'].items():
            if digest(path)!=sha:raise ValueError(f'Qualified source changed:{path}')
        target=report.parent/'verified.json'
        if target.exists():
            old=json.loads(target.read_text())
            if not old['passed'] or old['report_sha256']!=digest(report):raise ValueError('Verification changed')
        else:write_json(target,dict(passed=True,report_sha256=digest(report),service=service,scope=scope,
                    worker_sha256=digest(receipt/'worker-result.json'),verified_at=datetime.now(ZONE).isoformat()))
        print(json.dumps(dict(passed=True,stage=stage,report_sha256=digest(report))));return
    inventory=json.loads(subprocess.check_output(['aira','confine','--list','--json']))['data']
    if 'queued' not in inventory and inventory['slice_reserve']['queued']:raise ValueError('Queued ownership unavailable')
    for section in ('scopes','queued'):
        if any(x.get('owner')=='human-fly' and ('recurrent-' in x.get('name','') or 'mobility-segment' in x.get('name','')) for x in inventory.get(section,[])):
            raise ValueError('Recurrent or old mobility job already owned')
    if (QUAL/stage).exists():raise ValueError('Never overwrite/repeat existing engineering output')
    from scripts.qualify_recurrent_mobility import require
    if stage=='native':require('full')
    if stage=='runner':require('native')
    now=datetime.now(ZONE);shutdown=service_bound(now);seconds,memory=LIMITS[stage]
    if shutdown-now.timestamp()<seconds+90:raise ValueError('Insufficient bounded service time')
    receipt.mkdir(parents=True,exist_ok=False)
    from human_fly.recurrent_mobility_run import SOURCES
    job=receipt/'job.json'
    write_json(job,dict(stage=stage,shutdown_epoch=shutdown,launcher_sha256=digest(__file__),
        source_sha256={p:digest(p) for p in SOURCES+('scripts/qualify_recurrent_mobility.py',)},
        pause=digest('ops/work-paused.md'),hold=digest('ops/gpu-hold.md')))
    scratch=Path('/home/mark/tmp/human-fly/full-recurrent-mobility-20261107');scratch.mkdir(parents=True,exist_ok=True)
    command=['aira','confine','--name',name,'--owner','human-fly','--memory-reserve',f'{memory}G',
        '--memory-max',f'{memory}G','--timeout',f'{seconds+30}s','--summary-file',str(receipt/'scope.json'),
        '--','timeout','--signal=TERM','--kill-after=15s',f'{seconds+15}s','env','CUDA_VISIBLE_DEVICES=',
        'OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1',f'TMPDIR={scratch}',
        '.venv/bin/python','-m','scripts.start_recurrent_check','--worker',str(job)]
    subprocess.run(['systemd-run','--user','--unit',name,'--service-type=exec',
        f'--property=RuntimeMaxSec={int(shutdown-now.timestamp())}','--property=TimeoutStopSec=15',
        '--property=StandardOutput=append:'+str(PROJECT/receipt/'console.log'),'--property=StandardError=inherit',
        '--working-directory='+str(PROJECT),*command],check=True)
    pid=int(subprocess.check_output(['systemctl','--user','show',name+'.service','-p','MainPID','--value'],text=True))
    ticks=int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19])
    message=receipt/'message.txt'
    message.write_text(f'''Continue authorized full-recurrent Human Fly replacement. Check actual Tallinn time/latest messages/pause/hold/progress/handoff and BOTH owned host AIRA scopes/queue. No duplicates or agents. This watches ONLY {name}, PID{pid}/start{ticks}. Read ops/full-recurrent-mobility-20261107.md. Old shallow mobility stopped after verified segment14; no15/old weights. Inspect {receipt}/worker-result.json,scope.json,console.log and {QUAL/stage}/report.json/failure.json plus actual normal systemd exit. Run scripts.start_recurrent_check --verify {stage} only after normal exit. This is discarded {stage} engineering, no production/GPU admission from queue. Preserve failures, never repeat completed physics or passed checks blindly. Unit8checks already passed. Full/native/runner stages must ALL pass with source identities before scripts.start_recurrent_mobility --declare --segment1. Full138639nodes/15091983edges persistent recurrence/64stepBPTT, explicit partial-rollout/cursor/native/RNG restores. No actor skill or recovery claim from implementation tests. No production learner launched when this alarm armed. CPU only, bounded AIRA/task scratch; generic watcher. Pins/finals/oldbaseline/closed campaigns unchanged. Day CPU authorized; night08:15/08:25/08:30 limits. Continue substantive implementation and qualified fresh work under latest user authorization.\n''')
    manifest=receipt/'manifest.json'
    write_json(manifest,dict(scope=name,supervisor_pid=pid,start_ticks=ticks,
        deadline=datetime.fromtimestamp(shutdown-30,ZONE).isoformat(),pause_sha256=digest('ops/work-paused.md'),
        message_file=str(message),message_sha256=digest(message),result_file=str(receipt/'watch-result.json')))
    dry=json.loads(subprocess.check_output(['.venv/bin/python','-m','scripts.job_review_alarm','--manifest',str(manifest),'--dry-run'],text=True))
    assert dry['process_matches'] and dry['pause_matches']
    subprocess.run(['systemd-run','--user','--unit',name+'-watch',f'--property=RuntimeMaxSec={int(shutdown-now.timestamp())+60}',
        '--property=MemoryMax=256M','--property=CPUQuota=10%','--working-directory='+str(PROJECT),
        str(PROJECT/'.venv/bin/python'),'-m','scripts.job_review_alarm','--manifest',str(manifest)],check=True)
    write_json(receipt/'launch.json',dict(scope=name,supervisor_pid=pid,start_ticks=ticks,command=command,dry_run=dry))
    print(json.dumps(dict(scope=name,pid=pid,start_ticks=ticks,receipt=str(receipt))))


if __name__=='__main__':main()
