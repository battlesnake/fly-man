"""Persistent four-process collection, resumable only between complete episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import time

from human_fly.sequence_bank import (VERSION, PILOT_EPISODES, MAX_EPISODES, STRATA,
    HORIZON, FALL_TAIL, TARGET_ROWS, digest, write_json, worker_initialize, collect_episode)

ROOT = Path('artifacts/teaching/common-sequences-20261106')
SOURCES = ('human_fly/sequence_bank.py', __file__, 'human_fly/teacher_distillation.py',
           'human_fly/free_mocap.py', 'human_fly/free_teacher.py',
           'scripts/audit_sequence_bank.py', 'tests/test_sequence_bank.py',
           'configs/fullbody-muscle-groups.json', 'ops/common-sequence-bank-20261106.md')


def verified_episodes(root):
    records = {}
    for folder in sorted((root/'episodes').glob('*')):
        if not folder.is_dir():
            continue
        if (folder/'failure.json').exists() or not (folder/'metrics.json').exists():
            raise ValueError(f'Unfinished/failed episode requires explicit audit: {folder}')
        row = json.loads((folder/'metrics.json').read_text())
        if not row['completed'] or digest(folder/'sequence.npz') != row['sequence_sha256']:
            raise ValueError(f'Incomplete or changed sequence: {folder}')
        records[row['episode']] = row
    return records


def summarize(records, maximum):
    rows = list(records.values())
    strata = {name: dict(episodes=sum(r['spec']['stratum']==name for r in rows),
                        admitted_episodes=sum(r['spec']['stratum']==name and r['admitted'] for r in rows),
                        admitted_rows=sum(r['admitted_rows'] for r in rows if r['spec']['stratum']==name))
              for name in STRATA}
    return dict(completed_episodes=len(rows), declared_episodes=maximum,
                complete=len(rows)==maximum, strata=strata,
                admitted_rows=sum(r['admitted_rows'] for r in rows),
                physical_decisions=sum(r['decisions'] for r in rows),
                numerical_invalids=sum(r['invalid'] is not None for r in rows),
                teacher_chart_errors=sum(r['teacher_chart_error'] is not None for r in rows),
                actor_updates=0, actor_calls=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--phase', choices=('pilot', 'collect'), default='pilot')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--seconds', type=float, default=840.)
    args=parser.parse_args()
    if not 30 <= args.seconds <= 1500:
        raise ValueError('Collection segment must be bounded between 30 and 1500 seconds')
    manifest=dict(version=VERSION, source_sha256={str(p):digest(p) for p in SOURCES},
        pilot_episodes=PILOT_EPISODES, maximum_episodes=MAX_EPISODES, horizon_decisions=HORIZON,
        fall_tail_decisions=FALL_TAIL, target_admitted_rows=TARGET_ROWS,
        teacher_case_source='training archives 10–39; excludes opened actor development 40–49',
        inputs='2289 raw current physical fields + 15 skill/velocity/rate commands; no phase/clock/reference',
        actions='138 exact muscle groups expanded to 700, teacher and executed stored separately',
        fit_mask='all rows only for whole admitted five-second episodes; no tail/failed labels',
        scope='Initial teacher-state coverage, not DAgger learner-state aggregation or learned recovery.')
    path=args.root/'manifest.json'
    if args.resume:
        if json.loads(path.read_text()) != manifest:
            raise ValueError('Changed campaign/source; do not resume')
    else:
        args.root.mkdir(parents=True, exist_ok=False)
        write_json(path, manifest)
    if args.phase == 'collect':
        pilot=json.loads((args.root/'pilot.json').read_text())
        audit_path=args.root/'pilot-data-audit.json'
        if (not pilot.get('collection_admitted') or not audit_path.exists()
                or digest(audit_path)!=pilot['saved_data_audit_sha256']):
            raise ValueError('Pilot competence and data qualification required')
    maximum=PILOT_EPISODES if args.phase=='pilot' else MAX_EPISODES
    records=verified_episodes(args.root)
    if (args.root/'failure.json').exists() or any(row['invalid'] is not None for row in records.values()):
        raise ValueError('Failed/numerically invalid collection requires explicit review, not automatic resume')
    todo=[episode for episode in range(maximum) if episode not in records]
    context=mp.get_context('spawn')
    stop=context.Event()
    began=time.monotonic()
    status=summarize(records,maximum)
    try:
        with ProcessPoolExecutor(max_workers=4, mp_context=context, initializer=worker_initialize,
                                 initargs=(str(args.root),began+args.seconds,stop)) as pool:
            # Pending futures carry IDs only; large arrays are streamed by workers.
            futures={pool.submit(collect_episode, episode):episode for episode in todo}
            for future in as_completed(futures):
                result=future.result()
                if not result.get('skipped_at_deadline'):
                    records[result['episode']]=result
                    status=summarize(records,maximum)
                    status['elapsed_seconds']=time.monotonic()-began
                    write_json(args.root/'progress.json',status)
                    if len(records)%16==0:print(json.dumps(status),flush=True)
    except BaseException as error:
        stop.set()
        write_json(args.root/'failure.json',dict(error=repr(error),status=status))
        raise
    status=summarize(records,maximum)
    status.update(elapsed_seconds=time.monotonic()-began, version=VERSION,
                  manifest_sha256=digest(path), phase=args.phase)
    if args.phase=='pilot':
        status['physical_competence_pass'] = bool(status['complete'] and status['numerical_invalids']==0
            and status['teacher_chart_errors']==0
            and all(s['admitted_episodes']>=24 for s in status['strata'].values()))
        # A separate saved-data integrity check must also pass before expansion.
        status['collection_admitted']=False
    write_json(args.root/(args.phase+'.json'),status)
    print(json.dumps(status),flush=True)


if __name__=='__main__':
    main()
