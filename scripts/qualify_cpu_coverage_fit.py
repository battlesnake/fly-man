"""Actual CPU original/mixed optimizer continuation; all weights discarded."""
import json
from pathlib import Path
import time

import torch

from human_fly.coverage_cpu_fit import CoverageCPUFit,QUAL,DATA,data
from human_fly.imitation import checkpoint_policy
from human_fly.stage0 import sha256
from scripts.qualify_feedback_fit import equal
from scripts.train_feedback_fit import verify_qualification as verify_base


def main():
    torch.set_num_threads(1);base=verify_base();bank,coverage,digest,_=data()
    QUAL.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,production_weights=False,physical_decisions=0,actual_updates=0)
    def update(learner):
        row=learner.update();report['actual_updates']+=1;return row
    try:
        learner=CoverageCPUFit(bank,coverage,digest);fresh=learner.checkpoint()
        for _ in range(8):update(learner)
        split=learner.checkpoint();torch.save(split,QUAL/'engineering-8.pt')
        for _ in range(8):update(learner)
        expected=learner.checkpoint();restored=CoverageCPUFit(bank,coverage,digest)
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
        wrong=dict(mixed,fit_device='cuda:0')
        try:restored.restore(wrong)
        except ValueError:pass
        else:raise AssertionError('Changed fit device accepted')
        actor=checkpoint_policy(expected,backend='compiled').eval()
        with torch.inference_mode():equal(actor(bank[0][:16]),learner.actor(bank[0][:16]))
        assert report['actual_updates']==48
        sources=['human_fly/coverage_cpu_fit.py','human_fly/coverage_fit.py','scripts/train_cpu_coverage_fit.py',
                 'scripts/review_cpu_coverage_fit.py','scripts/check_cpu_coverage_launcher.py',__file__]
        report.update(passed=True,original_resume_exact=True,mixed_resume_exact=True,native_actor_parity_exact=True,
                      synthetic_counter_scope='Mixed counter at2048 after16 actual updates; engineering only.',
                      torch_version=torch.__version__,base_qualification_sha256=base,
                      data_report_sha256=digest,data_sha256=sha256(DATA/'admitted.npz'),
                      source_sha256={p:sha256(Path(p)) for p in sources},elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:report['error']=repr(exc);raise
    finally:(QUAL/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
