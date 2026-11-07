"""One receipt-bound browser completion of an unchanged saved mobility gallery."""
import json
import os
from pathlib import Path
import subprocess
import time

from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest

ROOT=Path('artifacts/verification/mobility-review-viewer-20261107')
SOURCES=('scripts/finish_mobility_viewer.py','ops/mobility-viewer-startup-repair-20261107.md')


def main():
    if (ROOT/'report.json').exists() or (ROOT/'failure.json').exists() or (ROOT/'browser-attempt-started.json').exists():
        raise ValueError('One declared browser completion only; preserve existing attempt')
    started=time.monotonic();receipt=json.loads((ROOT/'recovery-receipt.json').read_text())
    archive=Path(receipt['preserved_root']);original=json.loads((archive/'report.json').read_text())
    report=dict(passed=False,physical_decisions=0,inferences=0,optimizer_updates=0,
        source_sha256=dict(original['source_sha256'],**{p:digest(p) for p in SOURCES}),
        recovery_receipt_sha256=digest(ROOT/'recovery-receipt.json'),original_failed_report_sha256=digest(archive/'report.json'),
        original_failed_scope=receipt['scope'],production_endpoint_reviewed=False,
        reused_python_tests=3,reused_javascript_tests=3,new_unit_tests=0,new_builds=0)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
        assert not original['passed'] and original['python_tests']==3 and original['javascript_tests']==3
        for p,h in receipt['original_file_sha256'].items():assert digest(archive/p)==h,p
        for p,h in report['source_sha256'].items():assert digest(p)==h,p
        output=ROOT/'viewer'
        for name in ['commands.png','viewer.js','index.html','build.json']:
            assert digest(output/name)==receipt['original_file_sha256']['viewer/'+name],name
        inputs=json.loads((output/'build.json').read_text())['source_artifacts']
        for p,h in inputs.items():assert digest(p)==h,p
        write_json(ROOT/'browser-attempt-started.json',dict(recovery_receipt_sha256=report['recovery_receipt_sha256'],pid=os.getpid(),automatic_retry=False))
        env=dict(os.environ,HUMAN_FLY_BROWSER_HTTP='1',HUMAN_FLY_BROWSER_TRACE='1',HUMAN_FLY_CDP_TIMEOUT_MS='60000',HUMAN_FLY_SWIFTSHADER_MODE='swiftshader-webgl')
        subprocess.run(['node','scripts/check_mobility_preview.mjs',str(output),'3','physical','0,1,2','both'],env=env,check=True,timeout=240)
        browser=json.loads((output/'browser-check.json').read_text());end=json.loads((output/'browser-end-check.json').read_text())
        assert browser['passed'] and end['passed'] and len(browser['commandChecks'])==9
        assert 'SwiftShader' in browser['rendererInfo']
        for p,h in {**report['source_sha256'],**inputs}.items():assert digest(p)==h,p
        for p,h in receipt['original_file_sha256'].items():assert digest(archive/p)==h,p
        report.update(passed=True,input_artifacts=inputs,renderer=browser['rendererInfo'],command_checks=browser['commandChecks'],
            browser_sha256=digest(output/'browser-check.json'),browser_end_sha256=digest(output/'browser-end-check.json'),
            visual_inspection_pending=True,interpretation='Composite display qualification: six unchanged unit checks and build reused from preserved failed attempt; only unfinished browser checks executed here. Original process exit1 remains failed.')
    except BaseException as exc:
        report['error']=repr(exc);write_json(ROOT/'failure.json',dict(error=repr(exc),automatic_retry=False));raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started;write_json(ROOT/'report.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
