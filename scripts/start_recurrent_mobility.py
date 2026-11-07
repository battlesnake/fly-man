"""Durable CPU-only task segment with real exit admission and generic watcher."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time

from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest
from human_fly.recurrent_mobility_run import ROOT, SETTINGS, admitted_seconds, declare, load_spec, previous_segment, service_bound
from human_fly.work_window import ZONE

PROJECT = Path(__file__).resolve().parents[1]


def paths(segment):
    name = f'human-fly-recurrent-mobility-segment{segment}-20261107'
    receipt = Path('artifacts/runtime') / f'recurrent-mobility-segment{segment}-20261107'
    return name, receipt


def verify(segment):
    spec_path = ROOT / 'spec.json'
    load_spec(spec_path)
    name, receipt = paths(segment)
    folder = ROOT / 'segments' / f'segment-{segment:04d}'
    info = subprocess.check_output(['systemctl', '--user', 'show', name + '.service',
        '-p', 'ActiveState', '-p', 'Result', '-p', 'ExecMainStatus'], text=True)
    status = dict(line.split('=', 1) for line in info.splitlines() if '=' in line)
    if status.get('ActiveState') != 'inactive' or status.get('Result') != 'success' or status.get('ExecMainStatus') != '0':
        raise ValueError(f'Service not normally finished: {status}')
    worker = json.loads((receipt / 'worker-result.json').read_text())
    scope = json.loads((receipt / 'scope.json').read_text())
    result = json.loads((folder / 'result.json').read_text())
    if not worker['work_ran'] or worker['returncode'] != 0:
        raise ValueError('No normal worker completion')
    if not scope['ran'] or scope['exit'] != 0 or scope['terminated_by'] != 'normal' or scope['name'] != name or scope['owner'] != 'human-fly':
        raise ValueError('No normal owned AIRA completion')
    if result['failed'] or result['status'] not in ('ordinary-deadline', 'complete') or (folder / 'failure.json').exists():
        raise ValueError('Failed or incomplete task worker')
    if result['spec_sha256'] != digest(spec_path): raise ValueError('Spec identity changed')
    n = result['learning_decisions']
    ppo = SETTINGS['ppo']
    per_rollout = ppo['epochs']*ppo['rollout']//ppo['window']
    if not 0 <= n <= SETTINGS['learning_decisions']:
        raise ValueError('Wrong fixed recurrent endpoint count')
    if result['rollouts']*ppo['rollout']+result['partial_rows'] != n:
        raise ValueError('Collection/optimization counts differ')
    if result['updates'] != result['rollouts']*per_rollout+result['update_cursor']:
        raise ValueError('Recurrent optimizer cursor differs')
    complete = n == SETTINGS['learning_decisions'] and result['partial_rows'] == 0
    if (result['status'] == 'complete') != complete:
        raise ValueError('Completion is not the fixed endpoint')
    for p, h in result['checkpoint_artifacts'].items():
        if digest(folder / p) != h: raise ValueError(f'Checkpoint artifact changed: {p}')
    record = dict(passed=True, result_sha256=digest(folder / 'result.json'),
                  scope_sha256=digest(receipt / 'scope.json'), worker_sha256=digest(receipt / 'worker-result.json'),
                  service=status, scope=scope, at=datetime.now(ZONE).isoformat())
    existing = folder / 'verified.json'
    if existing.exists():
        old = json.loads(existing.read_text())
        if not old['passed'] or old['result_sha256'] != record['result_sha256']:
            raise ValueError('Existing verification differs')
    else: write_json(existing, record)
    return result


def worker(job_path):
    job = json.loads(job_path.read_text())
    spec = load_spec(job['spec'])
    if digest(__file__) != job['launcher_sha256'] or digest(job['spec']) != job['spec_sha256']:
        raise ValueError('Launcher/spec changed during admission')
    output = job_path.parent / 'worker-result.json'
    try:
        service_bound(datetime.now(ZONE))
        seconds = admitted_seconds(job['shutdown_epoch'], time.time())
    except ValueError as exc:
        write_json(output, dict(work_ran=False, returncode=0, reason=str(exc)))
        return
    assert spec['mode'] == 'production'
    command = ['.venv/bin/python', '-m', 'scripts.train_recurrent_mobility', '--spec', job['spec'],
               '--segment', str(job['segment']), '--seconds', str(seconds)]
    done = subprocess.run(command, cwd=PROJECT, timeout=seconds + 50)
    write_json(output, dict(work_ran=True, returncode=done.returncode, learner_seconds=seconds,
                           finished_at=datetime.now(ZONE).isoformat()))
    raise SystemExit(done.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segment', type=int)
    parser.add_argument('--verify', type=int)
    parser.add_argument('--declare', action='store_true')
    parser.add_argument('--worker', type=Path)
    args = parser.parse_args()
    if args.worker: return worker(args.worker)
    if args.verify:
        print(json.dumps(verify(args.verify)), flush=True)
        return
    if args.segment is None or args.segment < 1: raise ValueError('Require new segment number')
    now = datetime.now(ZONE)
    shutdown = service_bound(now)
    inventory = json.loads(subprocess.check_output(['aira', 'confine', '--list', '--json']))['data']
    if 'queued' not in inventory and inventory['slice_reserve']['queued'] != 0:
        raise ValueError('Queued ownership unavailable')
    for section in ('scopes', 'queued'):
        if any(x.get('owner') == 'human-fly' and any(tag in x.get('name', '') for tag in ('mobility-segment', 'native-task-segment'))
               for x in inventory.get(section, [])):
            raise ValueError('An owned task segment is already running or queued')
    if args.declare:
        if args.segment != 1: raise ValueError('Declare only a fresh first segment')
        declare('production')
    spec_path = ROOT / 'spec.json'
    spec = load_spec(spec_path)
    if spec['mode'] != 'production': raise ValueError('Production launcher refuses engineering spec')
    if args.segment > 1: verify(args.segment - 1)
    previous_segment(spec_path, args.segment)
    name, receipt = paths(args.segment)
    receipt.mkdir(parents=True, exist_ok=False)
    job = receipt / 'job.json'
    write_json(job, dict(spec=str(spec_path), spec_sha256=digest(spec_path), segment=args.segment,
                        shutdown_epoch=shutdown, launcher_sha256=digest(__file__)))
    scratch = Path('/home/mark/tmp/human-fly/full-recurrent-mobility-20261107')
    scratch.mkdir(parents=True, exist_ok=True)
    console = PROJECT / receipt / 'console.log'
    command = ['aira', 'confine', '--name', name, '--owner', 'human-fly',
               '--memory-reserve', '8G', '--memory-max', '8G', '--timeout', '990s',
               '--summary-file', str(receipt / 'scope.json'), '--',
               'timeout', '--signal=TERM', '--kill-after=15s', '960s', 'env',
               'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
               f'TMPDIR={scratch}', '.venv/bin/python', '-m', 'scripts.start_recurrent_mobility', '--worker', str(job)]
    service_seconds = int(shutdown - now.timestamp())
    subprocess.run(['systemd-run', '--user', '--unit', name, '--service-type=exec',
        f'--property=RuntimeMaxSec={service_seconds}', '--property=TimeoutStopSec=15',
        '--property=StandardOutput=append:' + str(console), '--property=StandardError=inherit',
        '--working-directory=' + str(PROJECT), *command], check=True)
    info = subprocess.check_output(['systemctl', '--user', 'show', name + '.service',
        '-p', 'MainPID', '-p', 'ActiveState', '-p', 'SubState', '-p', 'Result'], text=True)
    pid = int(next(row.split('=', 1)[1] for row in info.splitlines() if row.startswith('MainPID=')))
    ticks = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])
    assert name in Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
    message = receipt / 'message.txt'
    message.write_text(f"""Continue authorized Human Fly FULL RECURRENT mobility work. Check actual Tallinn time, latest messages/pause-hold/progress/handoff and BOTH host AIRA scopes AND queue. No duplicates or agents. This watches ONLY {name}, supervisor{pid}/start{ticks}. Read ops/full-recurrent-mobility-20261107.md. The old shallow mobility campaign is SUPERSEDED after verified segment14; never launch its segment15. This is a separate fresh full138639-node/15091983-edge recurrent graph, persistent neural state, sequence PPO64-step credit/16-step burn-in. Fixed131072 transitions/512rollouts/8192optimizer windows, physical cap655360 including excluded fullfalls. Same velocity curriculum, no teacher/GPU/old weights. Check actual result/failure, worker-result, AIRA and normal service exit under{receipt}; run scripts.start_recurrent_mobility --verify {args.segment} only after exit. Only a verified ordinary deadline may continue SAME endpoint via --segment {args.segment+1}; restore partial rollout/update cursor, neural/native/program/optimizer/RNG exactly. Failed/signalled/missing results cannot resume, no automatic fresh retries/intermediate selection. All engineering reused by hash. At fixed endpoint qualify stateful600-case adapter before physical review; no skill/promotion from reward. Pins/finals/oldbaseline/closedcampaigns unchanged. CPU8GiB one thread,900/960/990seconds, service{datetime.fromtimestamp(shutdown, ZONE).isoformat()},45s admission margin. Explicit daytime CPU authorized; overnight stop launches08:15/jobs08:25/report08:30. No GPU path admitted. Generic watcher only, no priority changes/unrelated jobs. Record measured outcomes/costs/ownership and continue substantive work. Alarm adds no permission.\n""")
    manifest = receipt / 'manifest.json'
    write_json(manifest, dict(scope=name, supervisor_pid=pid, start_ticks=ticks,
        deadline=datetime.fromtimestamp(shutdown - 30, ZONE).isoformat(), pause_sha256=spec['pause_sha256'],
        message_file=str(message), message_sha256=digest(message), result_file=str(receipt / 'watch-result.json')))
    dry = json.loads(subprocess.check_output(['.venv/bin/python', '-m', 'scripts.job_review_alarm',
                                           '--manifest', str(manifest), '--dry-run'], text=True))
    assert dry['process_matches'] and dry['pause_matches'], dry
    watch = name + '-watch'
    subprocess.run(['systemd-run', '--user', '--unit', watch, f'--property=RuntimeMaxSec={service_seconds + 60}',
        '--property=MemoryMax=256M', '--property=CPUQuota=10%', '--working-directory=' + str(PROJECT),
        str(PROJECT / '.venv/bin/python'), '-m', 'scripts.job_review_alarm', '--manifest', str(manifest)], check=True)
    write_json(receipt / 'launch.json', dict(scope=name, supervisor_pid=pid, start_ticks=ticks,
               service=info, watcher=watch, dry_run=dry, command=command, spec_sha256=digest(spec_path)))
    print(json.dumps(dict(scope=name, supervisor_pid=pid, start_ticks=ticks, receipt=str(receipt))), flush=True)


if __name__ == '__main__': main()
