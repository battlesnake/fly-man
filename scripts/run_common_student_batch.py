"""Sequential scheduling of existing fixed endpoints inside one bounded scope."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

from human_fly.common_review_batch import digest

ROOT = Path('artifacts/repertoire/common-students-20261106')
CUDA_PYTHON = '/home/mark/tmp/human-fly/venv-cuda/bin/python'


def next_segment(root, run, spec_hash, target):
    folder = Path(root)/'runs'/run
    existing = []
    if folder.exists():
        for p in folder.iterdir():
            if p.is_dir() and (p.name == 'training' or p.name.startswith('training-resume-')):
                order = 0 if p.name == 'training' else int(p.name.rsplit('-', 1)[1])
                existing.append((order, p))
    existing.sort()
    if [i for i, _ in existing] != list(range(len(existing))):
        raise ValueError('Missing or unexpected training segment')
    previous, count = None, 0
    for _, path in existing:
        if (path/'failure.json').exists() or not (path/'result.json').exists():
            raise ValueError('Failed, interrupted or active segment cannot be automatically continued')
        result = json.loads((path/'result.json').read_text())
        if result['spec_sha256'] != spec_hash or result['run'] != run or result['target_updates'] != target:
            raise ValueError('Segment belongs to another fixed endpoint')
        if digest(path/'checkpoint.pt') != result['checkpoint_sha256']:
            raise ValueError('Changed checkpoint')
        if not count <= result['updates'] <= target:
            raise ValueError('Optimizer counters outside the fixed continuation')
        count = result['updates']
        if result['complete']:
            if count != target or path != existing[-1][1]:
                raise ValueError('Unexpected complete endpoint/extra segment')
            return dict(complete=True, training=str(path), updates=count)
        if result['reason'] != 'ordinary-deadline':
            raise ValueError('Only a normal bounded deadline may continue')
        previous = path/'checkpoint.pt'
    name = 'training' if not existing else f'training-resume-{len(existing)}'
    return dict(complete=False, output=str(folder/name), resume=str(previous) if previous else None, updates=count)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2)+'\n'); pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=1440.)
    args = parser.parse_args()
    if not 120 <= args.seconds <= 1440:
        raise ValueError('Bound batch with checkpoint margin')
    if os.environ.get('HUMAN_FLY_DEVICE') != 'cuda:0' or os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED') != '0':
        raise ValueError('Batch requires the qualified unpaced GPU supervisor')
    supervisor_deadline = float(os.environ['HUMAN_FLY_JOB_DEADLINE_EPOCH'])
    campaign = ROOT/'campaign.json'
    spec = json.loads(campaign.read_text()); spec_hash = digest(campaign)
    for path, expected in spec['source_sha256'].items(): assert digest(path) == expected, path
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(complete=False, campaign_sha256=spec_hash, segments=[], skipped_complete=[],
                  source_sha256={p: digest(p) for p in [__file__, 'human_fly/common_review_batch.py',
                      'ops/common-student-batching-20261106.md', 'tests/test_common_student_batch.py']})
    try:
        for run in spec['order']:
            for path, expected in spec['pause_marker_sha256'].items(): assert digest(path) == expected, 'Pause/hold changed'
            target = spec['runs'][run]['target_updates']
            selection = next_segment(ROOT, run, spec_hash, target)
            if selection['complete']:
                report['skipped_complete'].append(selection)
                continue
            local = datetime.now(ZoneInfo('Europe/Tallinn'))
            if not (local.hour == 0 and local.minute >= 30 or 1 <= local.hour < 8 or local.hour == 8 and local.minute < 15):
                report['reason'] = 'night_launch_window_ended'; break
            remaining = min(args.seconds - (time.monotonic()-started), supervisor_deadline-time.time()-30)
            if remaining < 120:
                report['reason'] = 'ordinary-batch-deadline'; break
            command = [CUDA_PYTHON, '-m', 'scripts.train_common_student', '--spec', str(campaign),
                       '--run', run, '--output', selection['output'], '--seconds', str(min(1440., remaining-60))]
            if selection['resume']: command += ['--resume', selection['resume']]
            launch = dict(run=run, selection=selection, command=command, started_local=local.isoformat())
            report['active'] = launch; write(args.output/'progress.json', report)
            with (args.output/(run+'.log')).open('x') as console:
                subprocess.run(command, check=True, timeout=remaining, stdout=console, stderr=subprocess.STDOUT)
            after = next_segment(ROOT, run, spec_hash, target)
            report['segments'].append(dict(**launch, result=after))
            report.pop('active')
            write(args.output/'progress.json', report)
            if not after['complete']:
                report['reason'] = 'ordinary-child-deadline'; break
        else:
            report['complete'] = True; report['reason'] = 'all_declared_endpoints_complete'
        report['elapsed_seconds'] = time.monotonic()-started
        write(args.output/'result.json', report)
    except BaseException as exc:
        report.update(error=repr(exc), elapsed_seconds=time.monotonic()-started)
        write(args.output/'failure.json', report)
        raise


if __name__ == '__main__': main()
