"""Actual zero-update CPU launch/resume and incomplete-review refusal checks."""
import json
import os
from pathlib import Path
import subprocess
import time

import torch

from human_fly.intrinsic_graph_fit import ROOT,QUAL
from human_fly.feedback_fit import INITIAL
from human_fly.stage0 import sha256
from scripts.qualify_feedback_fit import equal
from scripts.train_intrinsic_graph_fit import qualification
from scripts.intrinsic_interruption_support import AUDIT,audit_receipt,verify_runtime_result

CPU='.venv/bin/python'


def main():
    torch.set_num_threads(1);qualified=qualification();audit_sha=audit_receipt();started=time.monotonic();admitted=json.loads((AUDIT/"report.json").read_text())
    assert not (ROOT/'training-recovered-1').exists(),'Run before continuation only'
    before=ROOT/'training-recovered-launch-check';after=ROOT/'training-recovered-resume-check'
    assert not before.exists() and not after.exists()
    env={**os.environ,'CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    reports=[]
    for output,prior in ((before,None),(after,before)):
        command=['.venv/bin/python','-m','human_fly.runtime','--seconds','90','--',CPU,
                 '-m','scripts.continue_intrinsic_fit','--output',str(output),'--seconds','0']
        command.extend(['--resume',json.loads((prior/'result.json').read_text())['checkpoint'] if prior else admitted['checkpoint']])
        run=subprocess.run(command,env=env,capture_output=True,text=True,timeout=105)
        (AUDIT/(output.name+'-console.txt')).write_text(run.stdout+'\n'+run.stderr)
        assert run.returncode==0,run.stderr
        result=json.loads((output/'result.json').read_text());verify_runtime_result(result,output)
        assert not result['completed_endpoint'] and result['stop_reason']=='deadline' and result['supervised_updates']==admitted['supervised_updates']
        assert result['qualification_sha256']==qualified and not (output/'failure.json').exists()
        assert sha256(Path(result['checkpoint']))==result['checkpoint_sha256'];reports.append(result)
    a,b=[torch.load(r['checkpoint'],map_location='cpu',weights_only=True) for r in reports]
    equal(a,b);assert a['optimizer']['state']
    initial=torch.load(admitted['checkpoint'],map_location='cpu',weights_only=True)
    equal({k:a[k] for k in initial},initial)
    review=subprocess.run(['.venv/bin/python','-m','scripts.review_intrinsic_continuation','--training',str(after)],
                          capture_output=True,text=True,timeout=45,env={**env,'CUDA_VISIBLE_DEVICES':''})
    (AUDIT/'incomplete-review-refusal.txt').write_text(review.stdout+'\n'+review.stderr)
    assert review.returncode!=0 and 'AssertionError' in review.stderr and not (ROOT/'development').exists()
    report=dict(passed=True,qualification_sha256=qualified,audit_sha256=audit_sha,actual_updates=0,physical_decisions=0,
                optimizer_rng_resume_exact=True,interrupted_state_optimizer_rng_exact=True,incomplete_review_refused=True,
                engineering_checkpoints=[r['checkpoint'] for r in reports],checkpoints_excluded_from_production=True,
                source_sha256=sha256(Path(__file__)),elapsed_seconds=time.monotonic()-started)
    (AUDIT/'launcher-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
