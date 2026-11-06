"""Durable bounded launch of an existing CPU review lane; no method changes."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess
import time

from human_fly.common_review_batch import digest
from human_fly.work_window import ZONE, accepts_new_batch, compute_deadline

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / 'artifacts/repertoire/common-students-20261106'


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n')


def worker(path):
    record = json.loads(path.read_text())
    assert digest(__file__) == record['launcher_sha256']
    remaining = record['shutdown_epoch'] - time.time() - 45
    if remaining < 210 or not accepts_new_batch(datetime.now(ZONE)):
        write(path.parent / 'worker-result.json', dict(reason='admission_too_late', new_physical_decisions=0))
        return
    command = ['.venv/bin/python', '-m', 'scripts.run_common_physical_batch',
               '--lane', str(record['lane']), '--output', record['output'],
               '--seconds', str(min(1440, remaining - 30))]
    done = subprocess.run(command, cwd=ROOT, timeout=remaining)
    write(path.parent / 'worker-result.json', dict(returncode=done.returncode))
    raise SystemExit(done.returncode)


def service_deadlines(now):
    if not accepts_new_batch(now):
        raise ValueError('Outside the overnight launch window')
    shutdown = min(now + timedelta(minutes=55), compute_deadline(now))
    return shutdown, shutdown - timedelta(minutes=2), int((shutdown - now).total_seconds())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lane', type=int, choices=(0, 1))
    parser.add_argument('--batch', type=int)
    parser.add_argument('--worker', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.lane is None or args.batch is None or args.batch < 1:
        raise ValueError('Require lane and a new positive batch number')
    now = datetime.now(ZONE)
    if not accepts_new_batch(now):
        raise ValueError('Outside the overnight launch window')
    shutdown, review_deadline, service_seconds = service_deadlines(now)
    inventory = json.loads(subprocess.check_output(['aira', 'confine', '--list', '--json']))['data']
    token = f'common-physical-lane{args.lane}-'
    if any(x.get('owner') == 'human-fly' and token in x['name'] and
           (section == 'queued' or x.get('supervisor_live'))
           for section in ('scopes', 'queued') for x in inventory[section]):
        raise ValueError('This lane already has an owned running or queued continuation')
    existing = sorted((CAMPAIGN / 'physical-batches').glob(f'lane{args.lane}-batch*'),
                      key=lambda p: int(p.name.rsplit('batch', 1)[1]))
    for folder in existing:
        if (folder / 'failure.json').exists() or not (folder / 'result.json').exists():
            raise ValueError(f'Failed/unfinished batch requires explicit audit: {folder}')
        result = json.loads((folder / 'result.json').read_text())
        for source, expected in result['source_sha256'].items():
            assert digest(source) == expected, source
        assert result.get('reason') in ('ordinary-review-deadline', 'ordinary-batch-deadline', 'lane_complete')
    if existing and args.batch <= int(existing[-1].name.rsplit('batch', 1)[1]):
        raise ValueError('Never reuse an old batch output')
    if existing and json.loads((existing[-1] / 'result.json').read_text())['complete']:
        raise ValueError('Completed lane must not repeat')
    output = CAMPAIGN / f'physical-batches/lane{args.lane}-batch{args.batch}'
    assert not output.exists()
    name = f'human-fly-common-physical-lane{args.lane}-batch{args.batch}-20261106'
    watch = f'human-fly-common-physical-lane{args.lane}-batch{args.batch}-watch-20261106'
    receipt = ROOT / f'artifacts/runtime/{watch.removeprefix("human-fly-")}'
    receipt.mkdir(exist_ok=False)
    job = receipt / 'job.json'
    write(job, dict(lane=args.lane, output=str(output.relative_to(ROOT)),
                    shutdown_epoch=shutdown.timestamp(), launcher_sha256=digest(__file__)))
    console = ROOT / f'artifacts/runtime/{name.removeprefix("human-fly-")}-console.log'
    command = ['aira', 'confine', '--name', name, '--owner', 'human-fly', '--memory-reserve', '3G',
               '--memory-max', '3G', '--timeout', '1560s', '--', 'timeout', '--signal=TERM',
               '--kill-after=15s', '1530s', 'env', 'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=1',
               'CUDA_VISIBLE_DEVICES=', 'TMPDIR=/home/mark/tmp/human-fly/tmp', '.venv/bin/python',
               '-m', 'scripts.start_common_physical_lane', '--worker', str(job)]
    subprocess.run(['systemd-run', '--user', '--unit', name, '--service-type=exec',
        f'--property=RuntimeMaxSec={service_seconds}', '--property=TimeoutStopSec=20',
        '--property=StandardOutput=append:' + str(console), '--property=StandardError=inherit',
        '--working-directory=' + str(ROOT), *command], check=True)
    info = subprocess.check_output(['systemctl', '--user', 'show', name + '.service',
        '--property=MainPID,ActiveState,SubState,Result,RuntimeMaxUSec'], text=True)
    pid = int(next(row.split('=', 1)[1] for row in info.splitlines() if row.startswith('MainPID=')))
    ticks = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])
    assert name in Path(f'/proc/{pid}/cmdline').read_bytes().decode()
    message = receipt / 'message.txt'
    message.write_text(f'''Continue authorized Human Fly. Check actual Tallinn time, latest messages, pause/hold,
progress/next-review and BOTH owned AIRA scopes/queued. No duplicate jobs or agents;
predictor series STOPPED. This watches ONLY {name}. Existing immutable review
method: ops/common-physical-batching-20261106.md. Batch output {output.relative_to(ROOT)}.
Check result/failure, worker-result and systemd exit. Normal deadlines continue
the SAME lane with scripts.start_common_physical_lane --lane {args.lane} --batch <new>;
this attaches its existing generic watcher. Verify saved cases; never recollect
failed/incomplete shards or overlap another lane. All18 small-dose fits are done;
physical comparisons still required. Larger-dose and collection statuses may have
advanced: read latest progress, do not repeat completed preparation or training.
CPU3GiB,1440/1530/1560s, total service55min with45s admission margin. NoCUDA.
Preserve pins/finals. Night08:15 stop launches/08:25 jobs/08:30 report. Use AIRA,
task scratch, no priority stealing or unrelated jobs. Record measured results,
costs/artifacts/ownership and continue useful work. This alarm adds no permission.
''')
    manifest = receipt / 'manifest.json'
    write(manifest, dict(supervisor_pid=pid, start_ticks=ticks, scope=name,
        deadline=review_deadline.isoformat(), pause_sha256=digest(ROOT / 'ops/work-paused.md'),
        message_file=str(message.relative_to(ROOT)), message_sha256=digest(message),
        result_file=str((receipt / 'result.json').relative_to(ROOT))))
    dry = subprocess.check_output(['.venv/bin/python', '-m', 'scripts.job_review_alarm',
                                  '--manifest', str(manifest), '--dry-run'], cwd=ROOT, text=True)
    (receipt / 'host-dry-run.json').write_text(dry)
    assert json.loads(dry)['process_matches'] and json.loads(dry)['pause_matches']
    subprocess.run(['systemd-run', '--user', '--unit', watch, f'--property=RuntimeMaxSec={service_seconds - 60}',
        '--property=MemoryMax=256M', '--property=CPUQuota=10%', '--working-directory=' + str(ROOT),
        str(ROOT / '.venv/bin/python'), '-m', 'scripts.job_review_alarm', '--manifest', str(manifest)], check=True)
    (receipt / 'armed.txt').write_text(subprocess.check_output(['systemctl', '--user', 'show', watch + '.service',
        '--property=ActiveState,SubState,MainPID,RuntimeMaxUSec,MemoryMax,CPUQuotaPerSecUSec'], text=True))
    write(receipt / 'launch.json', dict(command=command, service=name, state=info, source_sha256=digest(__file__)))
    print(json.dumps(dict(scope=name, supervisor_pid=pid, start_ticks=ticks, receipt=str(receipt))), flush=True)


if __name__ == '__main__':
    main()
