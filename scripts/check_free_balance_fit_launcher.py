"""Actual zero-update CPU launch/resume and incomplete-review refusal checks."""
import json
import os
from pathlib import Path
import subprocess
import time

import torch

from human_fly.free_balance_fit import ROOT,QUAL
from human_fly.feedback_fit import INITIAL
from human_fly.stage0 import sha256
from scripts.qualify_feedback_fit import equal
from scripts.train_free_balance_fit import qualification,verify_runtime_result

CPU='.venv/bin/python'


def main():
    torch.set_num_threads(1);qualified=qualification();started=time.monotonic()
    assert not (ROOT/'training').exists(),'Run before production only'
    before=ROOT/'training-launch-check';after=ROOT/'training-resume-check'
    assert not before.exists() and not after.exists()
    env={**os.environ,'CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    reports=[]
    for output,prior in ((before,None),(after,before)):
        command=['.venv/bin/python','-m','human_fly.runtime','--seconds','90','--',CPU,
                 '-m','scripts.train_free_balance_fit','--output',str(output),'--seconds','0']
        if prior:
            previous=json.loads((prior/'result.json').read_text());command.extend(['--resume',previous['checkpoint']])
        run=subprocess.run(command,env=env,capture_output=True,text=True,timeout=105)
        (QUAL/(output.name+'-console.txt')).write_text(run.stdout+'\n'+run.stderr)
        assert run.returncode==0,run.stderr
        result=json.loads((output/'result.json').read_text());verify_runtime_result(result,output)
        assert not result['completed_endpoint'] and result['stop_reason']=='deadline' and result['supervised_updates']==0
        assert result['qualification_sha256']==qualified and not (output/'failure.json').exists()
        assert sha256(Path(result['checkpoint']))==result['checkpoint_sha256'];reports.append(result)
    a,b=[torch.load(r['checkpoint'],map_location='cpu',weights_only=True) for r in reports]
    equal(a,b);assert not a['optimizer']['state']
    initial=torch.load(INITIAL,map_location='cpu',weights_only=True)
    for key,value in initial['state_dict'].items():
        if key=='encoder.weight':
            equal(a['state_dict'][key][:,:2304],value)
            assert not a['state_dict'][key][:,2304:].count_nonzero()
        else:equal(a['state_dict'][key],value)
    review=subprocess.run(['.venv/bin/python','-m','scripts.review_free_balance_fit','--training',str(after)],
                          capture_output=True,text=True,timeout=45,env={**env,'CUDA_VISIBLE_DEVICES':''})
    (QUAL/'incomplete-review-refusal.txt').write_text(review.stdout+'\n'+review.stderr)
    assert review.returncode!=0 and 'AssertionError' in review.stderr and not (ROOT/'development').exists()
    report=dict(passed=True,qualification_sha256=qualified,actual_updates=0,physical_decisions=0,
                optimizer_rng_resume_exact=True,fresh_state_dict_exact=True,incomplete_review_refused=True,
                engineering_checkpoints=[r['checkpoint'] for r in reports],checkpoints_excluded_from_production=True,
                source_sha256=sha256(Path(__file__)),elapsed_seconds=time.monotonic()-started)
    (QUAL/'launcher-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
