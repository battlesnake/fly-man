"""Seal future endpoint cases and test adapter routing, no native or learned inference."""
import json
import os
import time
import unittest

import torch

from human_fly.sequence_bank import write_json
from human_fly.task_evaluation import QUAL, SOURCES, case_matrix
from human_fly.task_replay import digest


def main():
    started = time.monotonic()
    QUAL.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, physical_decisions=0, learned_model_inferences=0, optimizer_updates=0,
                  source_sha256={p: digest(p) for p in SOURCES})
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        torch.set_num_threads(1)
        suite = unittest.defaultTestLoader.discover('tests', pattern='test_task_evaluation.py')
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        report['tests'] = result.testsRun
        assert result.wasSuccessful(), 'Endpoint adapter tests failed'
        matrix = case_matrix()
        write_json(QUAL / 'cases.json', matrix)
        report.update(passed=True, cases=700, cases_sha256=digest(QUAL / 'cases.json'),
                      original_cases_sha256=matrix['original_cases_sha256'],
                      native_recorder_reused_unchanged=True, production_endpoint_inference=False,
                      interpretation='Routing/unit checks only. All endpoint physics remains pending until fixed run completes.')
    except BaseException as exc:
        report['error'] = repr(exc)
        write_json(QUAL / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        write_json(QUAL / 'report.json', report)
        print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
