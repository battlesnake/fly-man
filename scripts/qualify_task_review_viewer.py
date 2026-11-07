"""New display checks using one saved engineering fall; no native/model execution."""
import copy
import json
import os
from pathlib import Path
import subprocess
import time
import unittest

from human_fly.common_evaluation import clustered_summary
from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest
from scripts.build_native_task_review import QUAL, SOURCES, STRATA, task_clip, render_page, figures


def main():
    QUAL.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(passed=False, new_physical_decisions=0, actor_inferences=0, optimizer_updates=0,
                  source_sha256={p: digest(p) for p in SOURCES})
    try:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise ValueError('Software-only qualification')
        suite = unittest.defaultTestLoader.discover('tests', pattern='test_task_review_viewer.py')
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        report['python_tests'] = result.testsRun
        if not result.wasSuccessful(): raise AssertionError('Task viewer checks failed')
        subprocess.run(['node', '--test', 'web/viewer/task-commands.test.mjs'], check=True, timeout=30)
        report['javascript_tests'] = 3
        source = Path('artifacts/verification/common-native-review-20261106')
        prior = json.loads((source / 'report.json').read_text())
        receipt = json.loads((source / 'pipeline-complete.json').read_text())
        if not prior['passed'] or digest(source / 'report.json') != receipt['report_sha256']:
            raise ValueError('Saved engineering source not qualified')
        base = prior['engineering_fall']
        for name, sha in base['files'].items():
            if digest(source / 'fall' / name) != sha: raise ValueError('Engineering trace changed')
        output = QUAL / 'viewer'; output.mkdir()
        fixture = QUAL / 'fixture'; clips = []
        for group, speed in (('stop', 0.), ('slow', .5), ('walk', 1.)):
            row = copy.deepcopy(base); cid = group + '-engineering-fall'
            row['case'].update(id=cid, task_group=group, task_velocity=[speed, 0.])
            folder = fixture / 'cases' / cid; folder.mkdir(parents=True)
            os.link(source / 'fall' / 'traces.npz', folder / 'traces.npz')
            write_json(folder / 'task-metrics.json', dict(display_fixture=True,
                counterfactual_command_overlay=True, original_metrics=str(source / 'fall' / 'metrics.json')))
            clip = task_clip(dict(folder=fixture, by_id={cid: row}), cid, output)
            clip['controlLabel'] = f'ENGINEERING DISPLAY FIXTURE: saved fall with {speed}m/s overlay; this command was not executed.'
            clips.append(clip)
        # Synthetic statistics only exercise chart rendering. They are explicitly watermarked.
        synthetic = []
        for i in range(100):
            row = copy.deepcopy(base)
            row['case'].update(id=str(i), source_seed=40+i//10)
            synthetic.append(row)
        summary = clustered_summary(synthetic)
        figures({key: summary for key in STRATA}, output, engineering=True)
        render_page(output, clips, title='Engineering display fixture · no new trials',
                    explanation='The same archived engineering fall is shown with three counterfactual command overlays. These commands were not executed. Synthetic plot counts only check rendering. No task endpoint or recovery result exists here.')
        write_json(output / 'build.json', dict(engineering=True, clips=3, new_physical_decisions=0,
            source_traces_sha256=digest(source / 'fall' / 'traces.npz'), counterfactual_display_only=True))
        report['fixture_source_sha256'] = {str(source / 'report.json'): digest(source / 'report.json'),
            str(source / 'fall' / 'traces.npz'): digest(source / 'fall' / 'traces.npz')}
        env = dict(os.environ, HUMAN_FLY_BROWSER_HTTP='1', HUMAN_FLY_BROWSER_TRACE='1',
                   HUMAN_FLY_CDP_TIMEOUT_MS='60000', HUMAN_FLY_SWIFTSHADER_MODE='swiftshader-webgl')
        subprocess.run(['node', 'scripts/check_mocap_preview.mjs', str(output), '3', 'physical', '0,1,2', 'both'],
                       env=env, check=True, timeout=210)
        browser = json.loads((output / 'browser-check.json').read_text())
        ending = json.loads((output / 'browser-end-check.json').read_text())
        if not browser['passed'] or not ending['passed'] or len(browser['commandChecks']) != 6:
            raise ValueError('Actual ordinary/final command displays not verified')
        for p, sha in report['source_sha256'].items():
            if digest(p) != sha: raise ValueError(f'Source changed while qualifying: {p}')
        report.update(passed=True, actual_renderer=browser['rendererInfo'], command_checks=browser['commandChecks'],
                      visual_inspection_pending=True, production_endpoint_reviewed=False)
    except BaseException as exc:
        report['error'] = repr(exc)
        write_json(QUAL / 'failure.json', dict(error=repr(exc), automatic_retry=False))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        write_json(QUAL / 'report.json', report)
        print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
