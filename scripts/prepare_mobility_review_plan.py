"""Seal prospective mobility cases without loading a model or simulator."""
import hashlib
import json
import os
from pathlib import Path
import time
import unittest

from human_fly.mobility_review_plan import case_matrix

ROOT=Path('artifacts/verification/mobility-review-plan-20261107')
ORIGINAL=Path('artifacts/verification/common-native-review-20261106')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    started=time.monotonic();ROOT.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,physical_decisions=0,inferences=0,updates=0,
        source_sha256={p:sha(p) for p in ('human_fly/mobility_review_plan.py',
            'human_fly/mobility_curriculum.py','human_fly/mobility_metrics.py',
            'scripts/prepare_mobility_review_plan.py','tests/test_mobility_review_plan.py',
            'ops/mobility-review-plan-20261107.md')})
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
        suite=unittest.defaultTestLoader.discover('tests',pattern='test_mobility_review_plan.py')
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        report['tests']=result.testsRun;assert result.wasSuccessful()
        original=json.loads((ORIGINAL/'report.json').read_text())
        assert original['passed'] and sha(ORIGINAL/'cases.json')==original['cases_sha256']
        metrics_root=Path('artifacts/verification/mobility-metrics-20261107')
        metrics=json.loads((metrics_root/'report.json').read_text());assert metrics['passed'] and metrics['tests']==5
        for p,h in metrics['source_sha256'].items():assert sha(p)==h,p
        output=case_matrix(json.loads((ORIGINAL/'cases.json').read_text()))
        output['original_cases_sha256']=original['cases_sha256']
        write(ROOT/'cases.json',output)
        for p,h in report['source_sha256'].items():assert sha(p)==h,p
        report.update(passed=True,cases=600,source_families=10,cases_sha256=sha(ROOT/'cases.json'),
            reused_metrics_report_sha256=sha(metrics_root/'report.json'),
            original_cases_sha256=original['cases_sha256'],gates=output['gates'],
            native_adapter_qualified=False,
            interpretation='Prospective case/metric plan only; no endpoint evaluation or physical skill result.')
    except BaseException as exc:
        report['error']=repr(exc);write(ROOT/'failure.json',dict(error=repr(exc),automatic_retry=False));raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started
        write(ROOT/'report.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
