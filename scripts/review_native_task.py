"""Complete task endpoint only;700 declared cases, immutable resumable shards."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import time
from unittest.mock import patch
from contextlib import ExitStack

import torch

from human_fly.common_evaluation import CONDITIONS, clustered_summary
from human_fly.sequence_bank import write_json
from human_fly.task_evaluation import (QUAL, OLD_QUAL, ROOT, SOURCES, load_complete_actor,
    TaskReviewWorld, record_task_case, completed_task_case)
from human_fly.task_replay import digest
from human_fly.task_run import load_spec
from human_fly.work_window import ZONE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=600.)
    args = parser.parse_args()
    if not 120 <= args.seconds <= 1200: raise ValueError('Bound endpoint physical review')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise ValueError('CPU-only task review')
    qualification = json.loads((QUAL / 'report.json').read_text())
    verified = json.loads((QUAL / 'verified.json').read_text())
    assert qualification['passed'] and verified['passed'] and digest(QUAL / 'report.json') == verified['report_sha256']
    for p, h in qualification['source_sha256'].items(): assert digest(p) == h, p
    if digest(QUAL / 'cases.json') != qualification['cases_sha256']: raise ValueError('Case matrix changed')
    cases = json.loads((QUAL / 'cases.json').read_text())['cases']
    root = ROOT / 'development'
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'review.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / 'report.json').exists() or (root / 'failure.json').exists():
            raise ValueError('Completed or failed review cannot repeat automatically')
        torch.set_num_threads(1)
        actor, endpoint, spec = load_complete_actor(args.training)
        identity = dict(spec_sha256=digest(ROOT / 'spec.json'), training=str(args.training),
                        checkpoint_sha256=endpoint['checkpoint_artifacts']['learner.pt'],
                        cases_sha256=qualification['cases_sha256'], qualification_sha256=digest(QUAL / 'report.json'),
                        source_sha256={p: digest(p) for p in SOURCES})
        if (root / 'identity.json').exists():
            assert json.loads((root / 'identity.json').read_text()) == identity
        else:
            if any(p.name != 'review.lock' for p in root.iterdir()): raise ValueError('Unidentified review output')
            write_json(root / 'identity.json', identity)
        (root / 'segments').mkdir(exist_ok=True)
        rows, todo = [], []
        for case in cases:
            folder = root / 'cases' / case['id']
            if folder.exists(): rows.append(completed_task_case(folder, case, identity))
            else: todo.append(case)
        started = time.monotonic()
        world = None
        def interrupted(signum, frame): raise RuntimeError(f'Review signalled {signum}; preserve partial case')
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        try:
            old = json.loads((OLD_QUAL / 'report.json').read_text())
            for p, h in old['source_sha256'].items(): assert digest(p) == h, p
            for source in old['development_sources'].values(): assert digest(source['path']) == source['sha256']
            world = TaskReviewWorld()
            with ExitStack() as stack:
                stack.enter_context(patch.object(world.teacher, 'predict', side_effect=AssertionError('Teacher forbidden')))
                stack.enter_context(patch('human_fly.teacher_distillation.reference_fields', side_effect=AssertionError('Reference query forbidden')))
                for case in todo:
                    if time.monotonic() - started >= args.seconds - 90: break
                    load_spec(ROOT / 'spec.json')
                    folder = root / 'cases' / case['id']
                    row = record_task_case(world, actor, case, folder)
                    write_json(folder / 'identity.json', identity)
                    write_json(folder / 'receipt.json', dict(metrics_sha256=digest(folder / 'task-metrics.json')))
                    rows.append(row)
                    write_json(root / 'progress.json', dict(completed_cases=len(rows), target_cases=700, last_case=case['id']))
            summary = dict(complete=len(rows) == 700, completed_cases=len(rows), target_cases=700,
                           identity=identity, teacher_queries=world.teacher_calls, elapsed_seconds=time.monotonic() - started)
            if summary['complete']:
                summary['walk_conditions'] = {c: clustered_summary([r for r in rows if r['case']['task_group'] == 'walk' and r['case']['condition'] == c]) for c in CONDITIONS}
                summary['calm_commands'] = {g: clustered_summary([r for r in rows if r['case']['task_group'] == g and r['case']['condition'] == 'calm']) for g in ('walk', 'stop', 'slow')}
                summary['interpretation'] = 'Opened development evidence, ten source families; no automatic promotion or diversity-transfer claim.'
                write_json(root / 'report.json', summary)
            else: summary['reason'] = 'ordinary-deadline'
            stamp = datetime.now(ZONE).strftime('%Y%m%dT%H%M%S%f')
            write_json(root / 'segments' / (stamp + '.json'), summary)
            print(json.dumps(summary), flush=True)
        except BaseException as exc:
            write_json(root / 'failure.json', dict(error=repr(exc), completed_cases=len(rows), automatic_retry=False))
            raise
        finally:
            if world is not None: world.close()


if __name__ == '__main__': main()
