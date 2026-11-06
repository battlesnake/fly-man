"""Bounded saved engineering rows only; no simulation, model or optimizer import."""
import json
import os
from pathlib import Path
import time
import unittest

import numpy as np

from human_fly.task_replay import BYTES_PER_ROW, TaskReplay, digest

ROOT = Path('artifacts/verification/task-host-replay-20261107')
RECORDER = Path('artifacts/verification/native-task-recorder-20261107')
SOURCES = ('human_fly/task_replay.py', 'scripts/qualify_task_replay.py',
           'tests/test_task_replay.py', 'ops/task-host-replay-20261107.md')


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def compare(left, right):
    assert left.total == right.total and left.size == right.size
    for name in left.arrays:
        np.testing.assert_array_equal(left.arrays[name], right.arrays[name])


def main():
    started = time.monotonic()
    ROOT.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, physical_decisions=0, model_inferences=0, optimizer_updates=0,
                  source_sha256={p: digest(p) for p in SOURCES}, engineering_only=True)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        suite = unittest.defaultTestLoader.discover('tests', pattern='test_task_replay.py')
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        report['tests'] = result.testsRun
        assert result.wasSuccessful(), 'New host replay tests failed'
        prior = json.loads((RECORDER / 'report.json').read_text())
        verified = json.loads((RECORDER / 'verified.json').read_text())
        assert prior['passed'] and verified['passed']
        assert digest(RECORDER / 'report.json') == verified['report_sha256']
        report['input_sha256'] = {str(RECORDER / 'report.json'): digest(RECORDER / 'report.json')}
        rows = []
        for episode, folder in enumerate(('case-26-271', 'case-27-283', 'physical-terminal')):
            path = RECORDER / folder / 'transitions.npz'
            assert digest(path) == prior['artifacts_sha256'][f'{folder}/transitions.npz']
            report['input_sha256'][str(path)] = digest(path)
            with np.load(path, allow_pickle=False) as a:
                rows.extend((episode, {k: a[k][i].copy() for k in (
                    'tick', 'observation', 'next_observation', 'sampled_group', 'executed_group',
                    'reward', 'terminated', 'truncated', 'bootstrap')}) for i in range(len(a['reward'])))
        assert len(rows) == 52
        live = TaskReplay(40, max_bytes=40 * BYTES_PER_ROW, seed=71107041)
        for episode, row in rows[:30]: live.append(row, episode_id=episode)
        prefix = ROOT / 'engineering-replay'
        sha = live.save(prefix)
        restored = TaskReplay.restore(prefix, max_bytes=live.nbytes, expected_metadata_sha256=sha)
        compare(live, restored)
        for _ in range(8):
            left, right = live.sample(16), restored.sample(16)
            for name in left: np.testing.assert_array_equal(left[name], right[name])
        for episode, row in rows[30:]:
            live.append(row, episode_id=episode)
            restored.append(row, episode_id=episode)
        compare(live, restored)
        left, right = live.sample(16), restored.sample(16)
        for name in left: np.testing.assert_array_equal(left[name], right[name])
        report.update(passed=True, rows=52, capacity=40, overwritten_rows=12,
                      stored_rows=live.size, array_bytes=live.nbytes, bytes_per_row=BYTES_PER_ROW,
                      exact_restoration=True, matched_sample_batches=9, appended_after_restore=22,
                      expected_50000_row_array_bytes=50000 * BYTES_PER_ROW,
                      snapshot_metadata_sha256=sha, snapshot_array_bytes=prefix.with_suffix('.npz').stat().st_size,
                      terminal_rows=int(live.arrays['terminated'].sum()),
                      truncation_rows=int(live.arrays['truncated'].sum()),
                      limitations=['Engineering rows excluded from production.',
                                   'Small ring tests do not measure full-capacity process memory.',
                                   'Run status/deadline admission is separate from numerical restore.'])
        for p, h in report['source_sha256'].items(): assert digest(p) == h, p
    except BaseException as exc:
        report['error'] = repr(exc)
        write(ROOT / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        write(ROOT / 'report.json', report)
        print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
