"""Saved dynamic command/fall display qualification; zero native or actor work."""
import copy
import json
import os
from pathlib import Path
import subprocess
import time
import unittest

import numpy as np
import torch

from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest
from scripts.build_common_student_review import clip_for
from scripts.build_mobility_review import QUAL, SOURCES, NATIVE, RUNNER, checked_qualification, enrich_clip, figures, render_page


def main():
    started=time.monotonic();QUAL.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,physical_decisions=0,inferences=0,optimizer_updates=0,
        source_sha256={p:digest(p) for p in SOURCES},production_endpoint_reviewed=False)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';torch.set_num_threads(1)
        checked_qualification(NATIVE);checked_qualification(RUNNER)
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover('tests',pattern='test_mobility_review_viewer.py'))
        report['python_tests']=result.testsRun;assert result.wasSuccessful()
        subprocess.run(['node','--test','web/viewer/mobility-commands.test.mjs'],check=True,timeout=30)
        report['javascript_tests']=3
        output=QUAL/'viewer';output.mkdir();fixture=QUAL/'fixture';clips=[];inputs={}
        old=Path('artifacts/verification/common-native-review-20261106')
        original=json.loads((old/'report.json').read_text());receipt=json.loads((old/'pipeline-complete.json').read_text())
        assert original['passed'] and digest(old/'report.json')==receipt['report_sha256']
        for kind,folder,row in [('dynamic',NATIVE/'recorded',json.loads((NATIVE/'recorded/mobility-metrics.json').read_text())),
                                ('full-fall',old/'fall',original['engineering_fall'])]:
            for f,h in row['files'].items():assert digest(folder/f)==h,f
            for f in ['traces.npz','metrics.json']+(['commands.npz'] if kind=='dynamic' else []):inputs[str(folder/f)]=digest(folder/f)
            row=copy.deepcopy(row);row['case']['id']=kind
            dest=fixture/'cases'/kind;dest.mkdir(parents=True)
            os.link(folder/'traces.npz',dest/'traces.npz')
            write_json(dest/'metrics.json',dict(display_fixture=True,source=str(folder/'metrics.json'),counterfactual_overlay=kind!='dynamic'))
            clip=clip_for('graph',dict(folder=fixture,by_id={kind:row}),kind,output)
            if kind=='dynamic':
                with np.load(folder/'commands.npz',allow_pickle=False) as c:
                    enrich_clip(clip,c['executed_velocity'],c['post_step_time'],evidence='ENGINEERING: actual recorded executed commands')
                clip['controlLabel']='Discarded engineering routing fixture, only0.32s; no acquired movement.'
            else:
                enrich_clip(clip,np.zeros((len(clip['time'])-1,2)),clip['time'][1:],evidence='COUNTERFACTUAL ZERO COMMAND: not executed')
                clip['controlLabel']='Archived full engineering fall with a synthetic zero-command overlay. This command was NOT executed.'
            clip.update(passed=False,successLabel='Engineering fixture',failureLabel='Display fixture, not an acquisition trial')
            clips.append(clip)
        zero=copy.deepcopy(clips[0]);zero.update(caseId='initial-only-invalid',source_name='Synthetic initial-only invalid display',fallTime=None,
            controlLabel='SYNTHETIC initial-only invalid: no executed steps. This was not a new native trial.')
        for k in ['time','model','target','heading','executedCommands']:zero[k]=zero[k][:1]
        zero['mechanics']={k:v[:1] for k,v in zero['mechanics'].items()}
        zero['mechanics']['force']=[[0.,0.,0.]];zero['commandEvidence']='SYNTHETIC INITIAL-ONLY INVALID: no commands executed'
        clips.append(zero)
        figures(clips,output)
        render_page(output,clips,title='Engineering movement display · saved traces only',
            explanation='One saved0.32s dynamic-command routing trace, one archived full fall with counterfactual zero commands, and one synthetic initial-only invalid. No new physics, learning or skill evaluation.')
        write_json(output/'build.json',dict(completed=True,engineering=True,clips=len(clips),physical_decisions=0,inferences=0,optimizer_updates=0,source_artifacts=inputs))
        env=dict(os.environ,HUMAN_FLY_BROWSER_HTTP='1',HUMAN_FLY_BROWSER_TRACE='1',HUMAN_FLY_CDP_TIMEOUT_MS='60000',HUMAN_FLY_SWIFTSHADER_MODE='swiftshader-webgl')
        subprocess.run(['node','scripts/check_mobility_preview.mjs',str(output),'3','physical','0,1,2','both'],env=env,check=True,timeout=240)
        browser=json.loads((output/'browser-check.json').read_text());end=json.loads((output/'browser-end-check.json').read_text())
        assert browser['passed'] and end['passed'] and len(browser['commandChecks'])==9
        for p,h in {**report['source_sha256'],**inputs}.items():assert digest(p)==h,p
        report.update(passed=True,native_report_sha256=digest(NATIVE/'report.json'),runner_report_sha256=digest(RUNNER/'report.json'),
            input_artifacts=inputs,renderer=browser['rendererInfo'],command_checks=browser['commandChecks'],
            browser_sha256=digest(output/'browser-check.json'),browser_end_sha256=digest(output/'browser-end-check.json'),visual_inspection_pending=True)
    except BaseException as exc:
        report['error']=repr(exc);write_json(QUAL/'failure.json',dict(error=repr(exc),automatic_retry=False));raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started;write_json(QUAL/'report.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
