"""Stream a nested, balanced teacher-data dose into read-only training arrays."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from human_fly.sequence_bank import STRATA, HORIZON, digest, write_json

BANK=Path('artifacts/teaching/common-sequences-20261106')
PREP=Path('artifacts/repertoire/common-students-20261106/prepared')
ROOT=Path('artifacts/repertoire/common-students-20261106/data')


def stream_digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows',type=int,choices=(16000,160000,1600000),required=True)
    args=parser.parse_args();started=time.monotonic()
    per_stratum=args.rows//(len(STRATA)*HORIZON)
    pilot=json.loads((BANK/'pilot.json').read_text());assert pilot['collection_admitted']
    assert digest(BANK/'pilot-data-audit.json')==pilot['saved_data_audit_sha256']
    manifest=json.loads((BANK/'manifest.json').read_text())
    for p,h in manifest['source_sha256'].items():assert digest(p)==h,p
    # Stop at the first unfinished ID: a slower active worker cannot change the
    # eventual earliest-admitted ordering after this data dose has been sealed.
    selected={name:[] for name in STRATA};episode=0
    while not all(len(rows)==per_stratum for rows in selected.values()):
        folder=BANK/'episodes'/f'{episode:05d}';path=folder/'metrics.json'
        if not path.exists() or (folder/'failure.json').exists():
            raise ValueError(f'Data dose not yet available at contiguous episode {episode}')
        row=json.loads(path.read_text());assert row['completed'] and row['episode']==episode
        if row['invalid'] is not None or row['teacher_chart_error'] is not None:
            raise ValueError('Collection failure requires review before packing')
        if row['admitted'] and len(selected[row['spec']['stratum']])<per_stratum:
            selected[row['spec']['stratum']].append(row)
        episode+=1
    selected=sorted([r for rows in selected.values() for r in rows],key=lambda r:r['episode'])
    output=ROOT/f'rows-{args.rows}';output.mkdir(parents=True,exist_ok=False)
    report=dict(completed=False,rows=args.rows,episodes=len(selected),per_stratum=per_stratum,
                new_physical_decisions=0,optimizer_updates=0,source_episodes=[])
    try:
        x=np.lib.format.open_memmap(output/'raw_x.npy',mode='w+',dtype=np.float32,shape=(args.rows,2304))
        y=np.lib.format.open_memmap(output/'teacher_group.npy',mode='w+',dtype=np.float32,shape=(args.rows,138))
        offset=0
        for row in selected:
            path=BANK/'episodes'/f"{row['episode']:05d}"/'sequence.npz'
            assert digest(path)==row['sequence_sha256']
            with np.load(path) as data:
                assert data['fit_mask'].shape==(HORIZON,) and data['fit_mask'].all()
                raw,target=data['raw_x'],data['teacher_group']
                assert raw.shape==(HORIZON,2304) and target.shape==(HORIZON,138)
                assert np.isfinite(raw).all() and np.isfinite(target).all() and np.abs(target).max()<=1
                assert np.array_equal(data['teacher_group'],data['executed_group'])
                x[offset:offset+HORIZON]=raw;y[offset:offset+HORIZON]=target
                assert np.array_equal(x[offset:offset+HORIZON],raw)
                assert np.array_equal(y[offset:offset+HORIZON],target)
            report['source_episodes'].append(dict(episode=row['episode'],stratum=row['spec']['stratum'],
                path=str(path),sha256=row['sequence_sha256'],offset=offset,rows=HORIZON))
            offset+=HORIZON
        assert offset==args.rows
        x.flush();y.flush();del x,y
        for name in ('raw_x.npy','teacher_group.npy'):
            with (output/name).open('rb') as stream:os.fsync(stream.fileno())
        report.update(completed=True,files={name:stream_digest(output/name) for name in ('raw_x.npy','teacher_group.npy')},
            normalization_sha256=digest(PREP/'normalization.npz'),bank_manifest_sha256=digest(BANK/'manifest.json'),
            selection='First admitted episodes per stratum in contiguous completion prefix; nested prospective doses',
            scope='Expert-state sequences only; no student-state DAgger or independent validation.')
    except BaseException as error:
        report['error']=repr(error);raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started;write_json(output/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='source_episodes'}),flush=True)


if __name__=='__main__':main()
