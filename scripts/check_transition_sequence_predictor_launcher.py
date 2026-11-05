"""Actual zero-update launch, resume and incomplete-review refusal."""
import json
import os
import subprocess
import time

import torch

from human_fly.transition_sequence_predictor import ROOT,QUAL
from human_fly.short_predictor import digest
from scripts.qualify_short_predictor import equal
from scripts.train_transition_sequence_predictor import qualification,verify_runtime


def main():
    torch.set_num_threads(1);qualified=qualification();started=time.monotonic();assert not (ROOT/'training').exists()
    before=ROOT/'training-launch-check';after=ROOT/'training-resume-check';assert not before.exists() and not after.exists()
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''};reports=[]
    for output,prior in ((before,None),(after,before)):
        command=['.venv/bin/python','-m','human_fly.runtime','--seconds','90','--','.venv/bin/python','-m','scripts.train_transition_sequence_predictor','--output',str(output),'--seconds','0']
        if prior:command.extend(['--resume',reports[-1]['checkpoint']])
        run=subprocess.run(command,env=env,capture_output=True,text=True,timeout=105)
        (QUAL/(output.name+'-console.txt')).write_text(run.stdout+'\n'+run.stderr);assert run.returncode==0,run.stderr
        result=json.loads((output/'result.json').read_text());verify_runtime(result,output)
        assert not result['completed_endpoint'] and result['stop_reason']=='deadline' and result['iterations']==0
        assert result['qualification_sha256']==qualified and not (output/'failure.json').exists()
        assert digest(result['checkpoint'])==result['checkpoint_sha256'];reports.append(result)
    a,b=[torch.load(r['checkpoint'],map_location='cpu',weights_only=True) for r in reports]
    equal(a,b);assert all(not o['state'] for o in a['optimizers'])
    review=subprocess.run(['.venv/bin/python','-m','scripts.review_transition_sequence_predictor','--training',str(after)],capture_output=True,text=True,timeout=45,env=env)
    (QUAL/'incomplete-review-refusal.txt').write_text(review.stdout+'\n'+review.stderr)
    assert review.returncode!=0 and 'AssertionError' in review.stderr and not (ROOT/'review').exists()
    result=dict(passed=True,qualification_sha256=qualified,actual_iterations=0,physical_decisions=0,optimizer_rng_resume_exact=True,
        incomplete_review_refused=True,engineering_checkpoints=[r['checkpoint'] for r in reports],checkpoints_excluded_from_production=True,elapsed_seconds=time.monotonic()-started)
    (QUAL/'launcher-report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
