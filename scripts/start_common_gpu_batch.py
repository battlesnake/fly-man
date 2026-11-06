"""Bounded night-only scheduling for a declared common-student campaign."""
import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import time

from human_fly.common_review_batch import digest
from human_fly.runtime import GPU_UUID, VRAM_STOP_BYTES, single_device_vram
from human_fly.work_window import ZONE, accepts_new_batch
from scripts.common_campaign_entry import validate_campaign
from scripts.run_common_student_batch import CUDA_PYTHON, next_segment
from scripts.start_common_physical_lane import service_deadlines

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+'\n')


def worker(path):
    job = json.loads(path.read_text())
    assert digest(__file__) == job['launcher_sha256']
    assert digest(job['campaign']) == job['campaign_sha256']
    validate_campaign(job['campaign'])
    remaining = job['shutdown_epoch'] - time.time() - 45
    if remaining < 240 or not accepts_new_batch(datetime.now(ZONE)):
        write(path.parent/'worker-result.json', dict(reason='admission_too_late', optimizer_updates=0))
        return
    budget = min(1500, remaining-15)
    command = ['.venv/bin/python','-m','human_fly.runtime','--gpu','--seconds',str(budget),'--',
        CUDA_PYTHON,'-m','scripts.common_campaign_entry','fit-batch',
        '--campaign',job['campaign'],'--output',job['output'],'--seconds',str(min(1440,budget-60))]
    done = subprocess.run(command, cwd=ROOT, timeout=remaining)
    write(path.parent/'worker-result.json', dict(returncode=done.returncode, command=command))
    raise SystemExit(done.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path)
    parser.add_argument('--batch',type=int)
    parser.add_argument('--worker',type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.campaign is None or args.batch is None or args.batch < 1:
        raise ValueError('Require a declared campaign and new positive batch number')
    now = datetime.now(ZONE)
    shutdown, review_deadline, service_seconds = service_deadlines(now)
    campaign = args.campaign.resolve()
    allowed = ROOT/'artifacts/repertoire/common-students-20261106/large-dose/campaign.json'
    if campaign != allowed:
        raise ValueError('This launcher is restricted to the declared larger-data extension')
    spec = validate_campaign(campaign)
    campaign_hash = digest(campaign)
    if all(next_segment(campaign.parent,r,campaign_hash,spec['runs'][r]['target_updates'])['complete']
           for r in spec['order']):
        raise ValueError('Completed campaign must not repeat')
    inventory = json.loads(subprocess.check_output(['aira','confine','--list','--json']))['data']
    for section in ('scopes','queued'):
        for item in inventory[section]:
            if item.get('owner') == 'human-fly' and (section == 'queued' or item.get('supervisor_live')):
                if item.get('vram_bytes',0) or 'common-large-students' in item['name'] or 'common-students-batch' in item['name']:
                    raise ValueError('An owned GPU continuation is already running or queued')
    with (ROOT/'artifacts/runtime/compute.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    telemetry = subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.total,memory.free',
        '--format=csv,noheader,nounits'],text=True,timeout=3)
    used = single_device_vram(telemetry)
    if used >= VRAM_STOP_BYTES:
        raise ValueError('Whole-device VRAM already reaches the watchdog budget')
    pins = {}
    for path in ('configs/retained-controller.json','configs/readout-recovery-candidate.json'):
        pin = json.loads(Path(path).read_text())
        assert digest(pin['checkpoint']) == pin['checkpoint_sha256']
        pins[path] = pin['checkpoint_sha256']
    output = campaign.parent/'batches'/f'batch{args.batch}'
    assert not output.exists()
    # A missing or failed preceding batch requires explicit review, never bypass.
    for number in range(1,args.batch):
        previous = campaign.parent/'batches'/f'batch{number}'
        assert (previous/'verified.json').exists() and not (previous/'failure.json').exists()
        assert json.loads((previous/'verified.json').read_text())['passed']
    name = f'human-fly-common-large-students-batch{args.batch}-20261106'
    watch = name+'-review'
    receipt = ROOT/'artifacts/runtime'/watch.removeprefix('human-fly-')
    receipt.mkdir(exist_ok=False)
    job = receipt/'job.json'
    write(job,dict(campaign=str(campaign.relative_to(ROOT)),campaign_sha256=campaign_hash,
        output=str(output.relative_to(ROOT)),shutdown_epoch=shutdown.timestamp(),
        launcher_sha256=digest(__file__)))
    console = ROOT/'artifacts/runtime'/f'{name.removeprefix("human-fly-")}-console.log'
    command = ['aira','confine','--name',name,'--owner','human-fly','--memory-reserve','6G',
        '--memory-max','6G','--vram','4G','--timeout','1560s','--','timeout','--signal=TERM',
        '--kill-after=15s','1530s','env','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1',
        'CUBLAS_WORKSPACE_CONFIG=:4096:8','TMPDIR=/home/mark/tmp/human-fly/tmp',
        '.venv/bin/python','-m','scripts.start_common_gpu_batch','--worker',str(job)]
    subprocess.run(['systemd-run','--user','--unit',name,'--service-type=exec',
        f'--property=RuntimeMaxSec={service_seconds}','--property=TimeoutStopSec=20',
        '--property=StandardOutput=append:'+str(console),'--property=StandardError=inherit',
        '--working-directory='+str(ROOT),*command],check=True)
    info = subprocess.check_output(['systemctl','--user','show',name+'.service',
        '--property=MainPID,ActiveState,SubState,Result,RuntimeMaxUSec'],text=True)
    pid = int(next(line.split('=',1)[1] for line in info.splitlines() if line.startswith('MainPID=')))
    ticks = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19])
    assert name in Path(f'/proc/{pid}/cmdline').read_bytes().decode()
    message = receipt/'message.txt'
    message.write_text(f'''Continue authorized Human Fly design-reset work. Check current Tallinn time,
latest messages, pause/hold markers, progress/handoff and BOTH AIRA scopes/queued.
No duplicates or agents. Predictor series STOPPED; old qualifications/fits are
complete. This watches ONLY {name}, PID{pid}/start{ticks}.
Read ops/common-large-student-campaign-20261106.md. Campaign{campaign.relative_to(ROOT)},
batch{output.relative_to(ROOT)}, console{console.relative_to(ROOT)}.
Check actual worker/batch result/failure AND runtime finish; queued is not started.
Exactly9 fresh1.6M fits, graph/MLP/GRU×3seeds, each16384updates. Same qualified
math/body/norm/exposure; no rejected/engineering actor. Only verified ordinary
deadlines restore exact optimizer/RNG to the SAME endpoint. No intermediates.
At completed endpoints route prepare-review/review through common_campaign_entry
with this explicit campaign. All500 paired cases required; do not duplicate the
separate original18 review lanes. Inherited/label gains are not walking/recovery.
GPU unpaced night ONLY:3GB allocator,whole-device7GBwatchdog/8GBcap,6GiBhost/4GiB
VRAMreservation,1440/1500/1530/1560s and absolute service deadline{shutdown.isoformat()}.
Runtime owns cleanup; no daytime path for this fitter. Stop launches08:15/jobs08:25/
report08:30. Generic watcher reused. Verify every completed segment and save
batches/batchN/verified.json before a new bounded batch; use same launcher.
Collection and physical reviews may still be active; inspect before action.
Pins/finals unchanged. Main motor commands through graph; controls are diagnostic.
Preserve failures and record actual costs/results/ownership. No unrelated jobs,
priority stealing or paid compute. This alarm adds no permission.
''')
    manifest = receipt/'manifest.json'
    write(manifest,dict(supervisor_pid=pid,start_ticks=ticks,scope=name,
        deadline=review_deadline.isoformat(),pause_sha256=digest('ops/work-paused.md'),
        message_file=str(message.relative_to(ROOT)),message_sha256=digest(message),
        result_file=str((receipt/'result.json').relative_to(ROOT))))
    dry = subprocess.check_output(['.venv/bin/python','-m','scripts.job_review_alarm',
        '--manifest',str(manifest),'--dry-run'],text=True)
    (receipt/'host-dry-run.json').write_text(dry)
    assert json.loads(dry)['process_matches'] and json.loads(dry)['pause_matches']
    subprocess.run(['systemd-run','--user','--unit',watch,
        f'--property=RuntimeMaxSec={service_seconds-60}','--property=MemoryMax=256M',
        '--property=CPUQuota=10%','--working-directory='+str(ROOT),str(ROOT/'.venv/bin/python'),
        '-m','scripts.job_review_alarm','--manifest',str(manifest)],check=True)
    (receipt/'armed.txt').write_text(subprocess.check_output(['systemctl','--user','show',watch+'.service',
        '--property=MainPID,ActiveState,SubState,RuntimeMaxUSec,MemoryMax'],text=True))
    write(receipt/'launch.json',dict(command=command,service=name,state=info,source_sha256=digest(__file__),
        preflight_used_bytes=used,gpu_uuid=GPU_UUID,retained_pins=pins,
        runtime_sha256=digest('human_fly/runtime.py'),allocator_sha256=digest('human_fly/cuda.py')))
    print(json.dumps(dict(scope=name,supervisor_pid=pid,start_ticks=ticks,receipt=str(receipt))),flush=True)


if __name__=='__main__':
    main()
