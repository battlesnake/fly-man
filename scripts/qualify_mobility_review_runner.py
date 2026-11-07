"""Saved-data and synthetic runner/reporting checks; no endpoint physics."""
import json
import os
import time
import unittest

import torch

from human_fly.mobility_evaluation import PLAN
from human_fly.mobility_review_reporting import mechanics_diagnostics
from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest
from scripts.review_mobility import QUAL, NATIVE, SOURCES, checked_qualification
import numpy as np


def main():
    started=time.monotonic();QUAL.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,physical_decisions=0,inferences=0,optimizer_updates=0,
                source_sha256={p:digest(p) for p in SOURCES},production_review_admitted=False)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';torch.set_num_threads(1)
        native=checked_qualification(NATIVE);checked_qualification(PLAN)
        assert native['native_adapter_qualified']
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover('tests',pattern='test_mobility_review_reporting.py'))
        report['tests']=result.testsRun;assert result.wasSuccessful()
        saved=json.loads((NATIVE/'recorded/mobility-metrics.json').read_text())
        for p,h in saved['files'].items():assert digest(NATIVE/'recorded'/p)==h,p
        with np.load(NATIVE/'recorded/traces.npz',allow_pickle=False) as traces:
            diagnostics=mechanics_diagnostics(traces,saved['outcome']['time'])
        write_json(QUAL/'saved-engineering-diagnostics.json',diagnostics)
        for p,h in report['source_sha256'].items():assert digest(p)==h,p
        report.update(passed=True,cases_sha256=native['cases_sha256'],native_report_sha256=digest(NATIVE/'report.json'),
            diagnostics_sha256=digest(QUAL/'saved-engineering-diagnostics.json'),
            interpretation='Runner helper/reporting tests and saved engineering trace diagnostics only. Native cases not repeated. Viewer readiness remains required before production review.')
    except BaseException as exc:
        report['error']=repr(exc);write_json(QUAL/'failure.json',dict(error=repr(exc),automatic_retry=False));raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started;write_json(QUAL/'report.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
