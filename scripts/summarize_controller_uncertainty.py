"""Describe existing physical trials without rerunning or changing their gates."""
import hashlib
import json
from pathlib import Path

from human_fly.evaluation_statistics import wilson, survival_curve

ROOT = Path('artifacts/review/design-reset-20261106')
SOURCES = ('student-coverage-fit-20261105', 'free-balance-fit-20261105')


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    result = dict(scope='Opened development evidence only; historical admission unchanged.', models={},
                  new_physical_decisions=0, optimizer_updates=0)
    for source in SOURCES:
        path = Path('artifacts/repertoire')/source/'development/report.json'
        report = json.loads(path.read_text()); assert report['completed']
        groups = {}
        for condition in sorted({r['condition'] for r in report['trials']}):
            trials = [r for r in report['trials'] if r['condition'] == condition]
            assert all(r['invalid'] is None for r in trials), 'Invalid episodes need competing-event treatment'
            horizon = 30. if condition == 'endurance' else 6.
            observations = []
            for trial in trials:
                failure = trial['first_failure_time']
                event = failure is not None and failure <= horizon
                assert trial['recorded_seconds'] >= horizon-1e-6 or event
                observations.append((min(float(failure), horizon) if event else horizon, event))
            passed = sum(r['passed'] for r in trials)
            groups[condition] = dict(trials=len(trials), task_passes=passed, task_wilson95=wilson(passed,len(trials)),
                physical_survival=survival_curve(observations,horizon), forward_progress_m=[r['forward_progress_m'] for r in trials],
                seeds=[r['seed'] for r in trials])
        result['models'][source] = dict(historical_admitted=report['admission_passed'], conditions=groups,
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (ROOT/'controller-statistics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__ == '__main__':main()
