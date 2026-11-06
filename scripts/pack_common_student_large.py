"""Pack the declared 1.6M dose after explicit chart-failure exclusion audits.

The original smaller-dose packer and all learner sources stay sealed. This
changes failure handling and bounded file I/O only, never admitted labels.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from human_fly.common_data_packing import (
    audited_exclusions, digest, select_episodes, write_numpy_header, write_verified_block,
)

BANK = Path('artifacts/teaching/common-sequences-20261106')
ROOT = Path('artifacts/repertoire/common-students-20261106')


def flush_and_release(stream):
    stream.flush()
    os.fsync(stream.fileno())
    if hasattr(os, 'posix_fadvise'):
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exclusion-audit', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    started = time.monotonic()
    manifest = json.loads((BANK / 'manifest.json').read_text())
    for path, expected in manifest['source_sha256'].items():
        if digest(path) != expected:
            raise ValueError(f'Changed collection source: {path}')
    pilot = json.loads((BANK / 'pilot.json').read_text())
    assert pilot['collection_admitted']
    assert digest(BANK / 'pilot-data-audit.json') == pilot['saved_data_audit_sha256']
    assert not (BANK / 'failure.json').exists()
    approved = audited_exclusions(BANK, args.exclusion_audit)
    selected, excluded, prefix = select_episodes(BANK, 1_600_000, approved)
    # Verify nested membership against both immutable smaller packs before I/O.
    for dose in (16000, 160000):
        old = json.loads((ROOT / f'data/rows-{dose}/report.json').read_text())
        nested, _, _ = select_episodes(BANK, dose, approved)
        assert [r['episode'] for r in nested] == [r['episode'] for r in old['source_episodes']]
        assert {r['episode'] for r in nested} <= {r['episode'] for r in selected}
        assert all(r['sequence_sha256'] == s['sha256'] for r, s in zip(nested, old['source_episodes']))
    output = ROOT / 'data/rows-1600000'
    output.mkdir(exist_ok=False)
    report = dict(completed=False, rows=1_600_000, episodes=len(selected), per_stratum=1600,
                  new_physical_decisions=0, optimizer_updates=0, source_episodes=[],
                  excluded_chart_failures=excluded, contiguous_prefix=prefix,
                  source_sha256={p: digest(p) for p in (__file__, 'human_fly/common_data_packing.py')})
    try:
        with (output / 'raw_x.npy').open('xb+') as x, (output / 'teacher_group.npy').open('xb+') as y:
            for stream, width in ((x, 2304), (y, 138)):
                write_numpy_header(stream, (1_600_000, width))
            offset = 0
            for index, row in enumerate(selected):
                path = BANK / 'episodes' / f"{row['episode']:05d}" / 'sequence.npz'
                assert digest(path) == row['sequence_sha256']
                with np.load(path) as data:
                    assert data['fit_mask'].shape == (250,) and data['fit_mask'].all()
                    raw, target = data['raw_x'], data['teacher_group']
                    assert raw.shape == (250, 2304) and target.shape == (250, 138)
                    assert raw.dtype == target.dtype == np.dtype('<f4')
                    assert np.isfinite(raw).all() and np.isfinite(target).all() and np.abs(target).max() <= 1
                    assert np.array_equal(target, data['executed_group'])
                    for stream, value in ((x, raw), (y, target)):
                        write_verified_block(stream, value)
                report['source_episodes'].append(dict(episode=row['episode'], stratum=row['spec']['stratum'],
                    path=str(path), sha256=row['sequence_sha256'], offset=offset, rows=250))
                offset += 250
                if (index + 1) % 64 == 0:
                    flush_and_release(x); flush_and_release(y)
            assert offset == 1_600_000
            flush_and_release(x); flush_and_release(y)
        for name, width in (('raw_x.npy', 2304), ('teacher_group.npy', 138)):
            check = np.load(output / name, mmap_mode='r')
            assert check.shape == (1_600_000, width) and check.dtype == np.float32
            del check
        report.update(completed=True, files={p: digest(output / p) for p in ('raw_x.npy', 'teacher_group.npy')},
                      normalization_sha256=digest(ROOT / 'prepared/normalization.npz'),
                      bank_manifest_sha256=digest(BANK / 'manifest.json'),
                      selection='First admitted episodes per stratum in contiguous completion prefix; nested prospective doses',
                      scope='Expert-state sequences only; no student-state DAgger or independent validation.')
    except BaseException as error:
        report['error'] = repr(error)
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'source_episodes'}), flush=True)


if __name__ == '__main__':
    main()
