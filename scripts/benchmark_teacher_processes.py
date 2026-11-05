"""Measure independent native teacher processes against the saved serial fixture."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import resource
import time

import numpy as np
import torch

from human_fly.teacher_distillation import TeacherWorld
from scripts.benchmark_parallel_teacher import CASES, collect_partition

ROOT = Path('artifacts/verification/parallel-teacher-process-20261106')
BASELINE = Path('artifacts/verification/parallel-teacher-pool-20261106')
_WORLD = None
_START = None


def initialize(ready, start):
    global _WORLD, _START
    torch.set_num_threads(1)
    began = time.perf_counter()
    _WORLD = TeacherWorld()
    _START = start
    ready.put(dict(setup_seconds=time.perf_counter()-began,
                   peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def partition(cases):
    try:
        if not _START.wait(100):
            raise TimeoutError('Collection start barrier timed out')
        began = time.perf_counter()
        rows = collect_partition(_WORLD, cases)
        return rows, dict(elapsed_seconds=time.perf_counter()-began,
                         peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    finally:
        _WORLD.close()


def main():
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True, exist_ok=False)
    baseline_report = json.loads((BASELINE/'report.json').read_text())
    assert baseline_report['completed'] and baseline_report['matched_exact']
    for name, expected in baseline_report['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
    report = dict(completed=False, backend='spawn-process', workers=4,
                  new_physical_decisions=0, optimizer_updates=0,
                  baseline_report_sha256=hashlib.sha256((BASELINE/'report.json').read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'declaration.json').write_text(json.dumps(report, indent=2)+'\n')
    context = mp.get_context('spawn')
    ready, start = context.Queue(), context.Event()
    began = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=4, mp_context=context,
                                 initializer=initialize, initargs=(ready, start)) as pool:
            futures = [pool.submit(partition, CASES[i::4]) for i in range(4)]
            try:
                setup = [ready.get(timeout=90) for _ in range(4)]
                report.update(worker_setup=setup, setup_seconds=time.perf_counter()-began)
                (ROOT/'initialization.json').write_text(json.dumps(report, indent=2)+'\n')
                collect_started = time.perf_counter()
            finally:
                start.set()
            outputs = [future.result(timeout=120) for future in futures]
            elapsed = time.perf_counter()-collect_started
        rows = [row for batch, _ in outputs for row in batch]
        rows.sort(key=lambda row: row[0]['seed'])
        arrays = {f'{i}-{key}': value for i, (_, values) in enumerate(rows) for key, value in values.items()}
        np.savez_compressed(ROOT/'workers-4.npz', **arrays)
        report.update(cases=[metrics for metrics, _ in rows],
                      worker_collection=[timing for _, timing in outputs],
                      elapsed_seconds=elapsed,
                      new_physical_decisions=sum(metrics['decisions'] for metrics, _ in rows))
        report['decisions_per_second'] = report['new_physical_decisions']/elapsed
        assert report['new_physical_decisions'] <= 800
        assert not any(metrics['error'] for metrics, _ in rows)
        with np.load(BASELINE/'workers-1.npz') as original:
            assert set(original.files) == set(arrays)
            for key in original.files:
                np.testing.assert_array_equal(arrays[key], original[key], err_msg=key)
        report.update(completed=True, matched_exact=True)
    except BaseException as error:
        report['error'] = repr(error)
        (ROOT/'failure.json').write_text(json.dumps(report, indent=2)+'\n')
        raise
    finally:
        ready.close()
        (ROOT/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
