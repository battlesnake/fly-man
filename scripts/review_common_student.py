"""Run/resume one fixed 500-case native comparison; never choose an intermediate."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import signal
import time
import traceback
from zoneinfo import ZoneInfo

import torch

from human_fly.common_evaluation import VERSION, CONDITIONS, clustered_summary
from human_fly.common_native_review import load_actor, ReviewWorld, record_case
from human_fly.common_review_batch import digest, completed_endpoint, completed_case
from human_fly.sequence_bank import write_json

QUAL = Path('artifacts/verification/common-native-review-20261106')
CAMPAIGN = Path('artifacts/repertoire/common-students-20261106/campaign.json')
PREP = Path('artifacts/repertoire/common-students-20261106/prepared')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=600.)
    args = parser.parse_args()
    if not 0 < args.seconds <= 1500:
        raise ValueError('Bound physical review segments')
    spec, endpoint, checkpoint = completed_endpoint(args.training, CAMPAIGN)
    for path, expected in spec['source_sha256'].items():
        assert digest(path) == expected, path
    for path, expected in spec['pause_marker_sha256'].items():
        assert digest(path) == expected, 'Pause/hold changed since campaign declaration'
    qualification = json.loads((QUAL/'report.json').read_text())
    assert qualification['passed'] and qualification['endpoint_trials'] == 0
    for path, expected in qualification['source_sha256'].items():
        assert digest(path) == expected, path
    assert digest(QUAL/'cases.json') == qualification['cases_sha256']
    assert digest(PREP/'normalization.npz') == qualification['normalization_sha256']
    matrix = json.loads((QUAL/'cases.json').read_text())
    assert matrix['version'] == VERSION and matrix['horizon_seconds'] == 30.
    assert len(matrix['cases']) == 500
    identity = dict(checkpoint_sha256=endpoint['checkpoint_sha256'], campaign_sha256=digest(CAMPAIGN),
                    run=endpoint['run'], cases_sha256=qualification['cases_sha256'],
                    qualification_sha256=digest(QUAL/'report.json'),
                    runner_sha256=digest(__file__), batch_source_sha256=digest('human_fly/common_review_batch.py'))
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    if (root/'identity.json').exists():
        assert json.loads((root/'identity.json').read_text()) == identity
    else:
        if list(root.iterdir()):
            raise ValueError('Cannot adopt an unidentified review directory')
        write_json(root/'identity.json', identity)
    if (root/'failure.json').exists():
        raise ValueError('Preserve/audit the failed review before any continuation')
    if (root/'report.json').exists():
        raise ValueError('Completed review must not repeat')
    # Verify saved shards before loading a world. Never silently recollect a
    # partially written, interrupted, changed or otherwise unidentified trial.
    rows, todo = [], []
    for case in matrix['cases']:
        folder = root/'cases'/case['id']
        if folder.exists(): rows.append(completed_case(folder, case, identity))
        else: todo.append(case)
    start = time.monotonic()
    world = None
    def interrupted(signum, _):
        raise InterruptedError(f'Review signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        torch.set_num_threads(1)
        actor, saved = load_actor(checkpoint, PREP/'normalization.npz')
        assert saved['updates'] == endpoint['updates']
        assert saved['campaign_sha256'] == identity['campaign_sha256'] and saved['run'] == endpoint['run']
        world = ReviewWorld()
        for source in qualification['development_sources'].values():
            assert digest(source['path']) == source['sha256']
        for case in todo:
            # Complete an admitted physical case and its fall tail within the
            # outer margin; an ordinary deadline never labels a partial case.
            if time.monotonic()-start >= args.seconds-90:
                break
            for path, expected in spec['pause_marker_sha256'].items():
                assert digest(path) == expected, 'Pause/hold changed during physical review'
            folder = root/'cases'/case['id']
            result = record_case(world, actor, case, folder)
            write_json(folder/'identity.json', identity)
            rows.append(result)
            progress = dict(complete=False, run=endpoint['run'], completed_cases=len(rows),
                            target_cases=500, last_case=case['id'], elapsed_seconds=time.monotonic()-start)
            write_json(root/'progress.json', progress)
            print(json.dumps(progress), flush=True)
        summary = dict(complete=len(rows) == 500, run=endpoint['run'], completed_cases=len(rows),
                       target_cases=500, identity=identity, source_clusters=10,
                       elapsed_seconds=time.monotonic()-start, all_teacher_calls=sum(r['teacher_calls'] for r in rows))
        if summary['complete']:
            summary['conditions'] = {condition: clustered_summary([r for r in rows if r['case']['condition'] == condition])
                                     for condition in CONDITIONS}
            write_json(root/'report.json', summary)
        else:
            summary['reason'] = 'ordinary-deadline'
        stamp = datetime.now(ZoneInfo('Europe/Tallinn')).strftime('%Y%m%dT%H%M%S%f')
        write_json(root/'segments'/(stamp+'.json'), summary)
        print(json.dumps(summary), flush=True)
    except BaseException as exc:
        write_json(root/'failure.json', dict(error=repr(exc), traceback=traceback.format_exc(),
                   completed_cases=len(rows), elapsed_seconds=time.monotonic()-start))
        raise
    finally:
        if world is not None: world.close()


if __name__ == '__main__': main()
