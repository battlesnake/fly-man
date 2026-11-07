"""CPU interface checks only; no model loading, native integration or optimization."""
import json
import os
from pathlib import Path
import time
import unittest

import torch

from human_fly.mobility_evaluation import PLAN, QUAL, SOURCES, load_complete_actor
from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest


def main():
    started=time.monotonic();QUAL.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,physical_decisions=0,learned_model_inferences=0,optimizer_updates=0,
                native_dynamic_adapter_qualified=False,source_sha256={p:digest(p) for p in SOURCES})
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
        torch.set_num_threads(1)
        plan=json.loads((PLAN/'report.json').read_text());verified=json.loads((PLAN/'verified.json').read_text())
        assert plan['passed'] and verified['passed'] and digest(PLAN/'report.json')==verified['report_sha256']
        assert digest(PLAN/'cases.json')==plan['cases_sha256']
        for p,h in plan['source_sha256'].items():assert digest(p)==h,p
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover('tests',pattern='test_mobility_evaluation.py'))
        report['tests']=result.testsRun;assert result.wasSuccessful()
        # Guard rejection happens before torch.load or actor construction.
        incomplete=Path('artifacts/repertoire/mobility-20261107/segments/segment-0003')
        try:load_complete_actor(incomplete)
        except ValueError as exc:
            assert str(exc)=='Require the verified complete131072-row mobility endpoint',repr(exc)
            report['actual_incomplete_endpoint_refused']=True
        else:raise AssertionError('Actual partial endpoint was admitted')
        for p,h in report['source_sha256'].items():assert digest(p)==h,p
        report.update(passed=True,cases_sha256=plan['cases_sha256'],plan_report_sha256=digest(PLAN/'report.json'),
            interpretation='Interface/mocked integration checks only; native dynamic-command parity and full review runner remain pending.')
    except BaseException as exc:
        report['error']=repr(exc);write_json(QUAL/'failure.json',dict(error=repr(exc),automatic_retry=False));raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started;write_json(QUAL/'report.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
