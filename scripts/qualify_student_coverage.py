"""Changed-sampler qualification only; all actual engineering updates discarded."""
import json
from pathlib import Path
import time

import torch

from human_fly.intrinsic_graph_fit import IntrinsicGraphFit
from human_fly.student_coverage_fit import StudentCoverageFit,QUAL,DATA,data
from human_fly.imitation import checkpoint_policy
from human_fly.stage0 import sha256
from scripts.qualify_feedback_fit import equal
from scripts.qualify_intrinsic_graph_fit import buffer_digests
from scripts.train_intrinsic_graph_fit import qualification as verify_base


def main():
    torch.set_num_threads(1);base=verify_base();bank,noise,noise_sha,student,digest,_=data()
    QUAL.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,production_weights=False,physical_decisions=0,actual_updates=0)
    def update(learner):
        row=learner.update();report['actual_updates']+=1;return row
    try:
        old=IntrinsicGraphFit(bank,noise,noise_sha)
        learner=StudentCoverageFit(bank,noise,noise_sha,student,digest)
        buffers=buffer_digests(learner.actor)
        update(old);row=update(learner);assert row['mixture_counts']==[128,0,0]
        for key in ('state_dict','optimizer','generator','torch_rng'):equal(old.checkpoint()[key],learner.checkpoint()[key])
        boundary=learner.checkpoint();boundary['supervised_updates']=2048;learner.restore(boundary)
        rng=learner.generator.get_state().clone();x,y,counts,indices=learner.sample()
        assert counts==(64,32,32)
        offset=0
        for source,count,index in zip((bank,noise,student),counts,indices):
            equal(x[offset:offset+count],source[0][index]);equal(y[offset:offset+count],source[1][index]);offset+=count
        learner.generator.set_state(rng)
        for _ in range(8):row=update(learner);assert row['mixture_counts']==[64,32,32]
        split=learner.checkpoint();torch.save(split,QUAL/'engineering-2056.pt')
        for _ in range(8):update(learner)
        expected=learner.checkpoint()
        restored=StudentCoverageFit(bank,noise,noise_sha,student,digest)
        restored.restore(torch.load(QUAL/'engineering-2056.pt',map_location='cpu',weights_only=True))
        equal(split,restored.checkpoint())
        for _ in range(8):update(restored)
        equal(expected,restored.checkpoint())
        assert buffer_digests(learner.actor)==buffers and buffer_digests(restored.actor)==buffers
        for patch in (dict(mixture_rule='changed'),dict(student_report_sha256='changed'),dict(fit_device='cuda:0')):
            try:restored.restore({**split,**patch})
            except ValueError:pass
            else:raise AssertionError('Changed method/data/device accepted')
        actor=checkpoint_policy(expected,backend='compiled').eval()
        with torch.inference_mode():equal(actor(x[:16]),learner.actor(x[:16]))
        assert report['actual_updates']==26
        sources=['human_fly/student_coverage_fit.py','scripts/train_student_coverage.py',
                 'scripts/review_student_coverage.py','scripts/check_student_coverage_launcher.py',__file__]
        report.update(passed=True,base_qualification_sha256=base,first_phase_update_exact=True,
                      mixed_optimizer_rng_resume_exact=True,sampled_labels_and_counts_exact=True,
                      fixed_buffers_unchanged=True,compiled_reload_exact=True,changed_method_refused=True,
                      boundary_scope='Synthetic counter at2048 after one actual update; then8+8 updates and8-update replay. Engineering only.',
                      student_data_report_sha256=digest,data_sha256=sha256(DATA/'admitted.npz'),
                      source_sha256={p:sha256(Path(p)) for p in sources},elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:report['error']=repr(exc);raise
    finally:(QUAL/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
