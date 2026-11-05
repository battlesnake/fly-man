"""Actual deterministic GPU optimizer/resume checks; all weights are engineering."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch

from human_fly.coverage_fit import CoverageFit,QUAL,DATA,data
from human_fly.stage0 import sha256
from scripts.qualify_feedback_fit import equal
from scripts.train_feedback_fit import verify_qualification as verify_base


def main():
    torch.set_num_threads(1);base=verify_base();bank,coverage,digest,_=data()
    QUAL.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,production_weights=False,physical_decisions=0,actual_updates=0)
    def phase(value):
        report['phase']=value
        (QUAL/'progress.json').write_text(json.dumps(report,indent=2)+'\n')
    def interrupted(signum,_):raise InterruptedError(f'Engineering check interrupted by signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    def update(learner):
        result=learner.update();report['actual_updates']+=1;phase('optimizer-update');return result
    try:
        phase('constructing-cuda-learner')
        learner=CoverageFit(bank,coverage,digest);fresh=learner.checkpoint()
        def parity(saved,label):
            phase(label+'-cpu-parity')
            path=QUAL/(label+'-engineering.pt');inputs=QUAL/'parity-inputs.pt';output=QUAL/(label+'-cpu-actions.pt')
            torch.save(saved,path);torch.save(bank[0][:16].clone(),inputs)
            subprocess.run(['.venv/bin/python','-m','scripts.coverage_cpu_parity',
                            '--checkpoint',str(path),'--inputs',str(inputs),'--output',str(output)],
                           env={**os.environ,'CUDA_VISIBLE_DEVICES':'','HUMAN_FLY_DEVICE':'cpu'},check=True,timeout=45)
            phase(label+'-cuda-parity')
            with torch.inference_mode():
                expected=torch.load(output,weights_only=True);actual=learner.actor(bank[0][:16].cuda()).cpu()
            error=float((expected-actual).abs().max());assert error<=1e-4,error
            return error
        initial_error=parity(fresh,'fresh')
        for _ in range(8):update(learner)
        split=learner.checkpoint();torch.save(split,QUAL/'engineering-8.pt')
        for _ in range(8):update(learner)
        expected=learner.checkpoint();restored=CoverageFit(bank,coverage,digest)
        restored.restore(torch.load(QUAL/'engineering-8.pt',weights_only=True));equal(split,restored.checkpoint())
        for _ in range(8):update(restored)
        equal(expected,restored.checkpoint())
        boundary=learner.checkpoint();boundary['supervised_updates']=2048;learner.restore(boundary)
        for _ in range(8):row=update(learner);assert row['coverage_rows']==64
        mixed=learner.checkpoint();torch.save(mixed,QUAL/'engineering-2056.pt')
        for _ in range(8):update(learner)
        expected=learner.checkpoint();restored.restore(torch.load(QUAL/'engineering-2056.pt',weights_only=True))
        equal(mixed,restored.checkpoint())
        for _ in range(8):update(restored)
        equal(expected,restored.checkpoint())
        for k,v in expected['state_dict'].items():
            if not k.startswith(('encoder.','decoder.')):assert torch.equal(v,fresh['state_dict'][k])
        final_error=parity(expected,'trained')
        sources=['human_fly/coverage_fit.py','scripts/train_coverage_fit.py','scripts/review_coverage_fit.py',__file__,'scripts/coverage_cpu_parity.py',
                 'human_fly/cuda.py','human_fly/pacing.py','human_fly/runtime.py','requirements-cuda.lock']
        assert report['actual_updates']==48
        report.update(passed=True,phase='complete',actual_updates=48,original_resume_exact=True,mixed_resume_exact=True,
                      python=sys.executable,torch_version=torch.__version__,cuda_version=torch.version.cuda,
                      cpu_parity_interpreter='.venv/bin/python',cpu_parity_torch_version='2.10.0+cpu',
                      original_cpu_cuda_max_error=initial_error,trained_cpu_cuda_max_error=final_error,
                      synthetic_counter_scope='Mixed counter placement at2048 after16 actual updates; no trained production prefix.',
                      cuda_allocator=learner.cuda_budget,torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                      torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(0),pacing=learner.pacer.report(),
                      base_qualification_sha256=base,data_report_sha256=digest,data_sha256=sha256(DATA/'admitted.npz'),
                      source_sha256={p:sha256(Path(p)) for p in sources},elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:report['error']=repr(exc);raise
    finally:(QUAL/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
