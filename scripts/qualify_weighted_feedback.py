"""Reuse base qualifications; qualify the changed sampler and actual resume."""
import copy
import json
from pathlib import Path
import time

import torch

from human_fly.feedback_fit import FeedbackFit
from human_fly.weighted_feedback import WeightedFeedbackFit,QUAL,DATA_ROOT,data
from human_fly.stage0 import sha256
from scripts.qualify_feedback_fit import equal
from scripts.train_feedback_fit import verify_qualification as verify_base


def main():
    torch.set_num_threads(1);parent=verify_base();QUAL.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,physical_decisions=0,production_weights=False)
    try:
        bank,corrections,digest,_=data();old=FeedbackFit(bank);new=WeightedFeedbackFit(bank,corrections,digest)
        old.update();new.update()
        for key in ('state_dict','optimizer','generator','torch_rng'):equal(old.checkpoint()[key],new.checkpoint()[key])
        boundary=new.checkpoint();boundary['supervised_updates']=2048
        new.restore(boundary)
        initial=copy.deepcopy(new.actor.state_dict())
        for _ in range(8):row=new.update();assert row['mixture_counts']==[64,32,32]
        split=new.checkpoint();torch.save(split,QUAL/'engineering-2056.pt')
        for _ in range(8):new.update()
        expected=new.checkpoint()
        restored=WeightedFeedbackFit(bank,corrections,digest);restored.restore(torch.load(QUAL/'engineering-2056.pt',weights_only=True))
        for _ in range(8):restored.update()
        equal(expected,restored.checkpoint())
        bad=copy.deepcopy(split);bad['mixture_counts']=[64,0,64]
        try:restored.restore(bad)
        except ValueError:pass
        else:raise AssertionError('Different sampler accepted')
        for name,value in new.actor.state_dict().items():
            if not name.startswith(('encoder.','decoder.')):assert torch.equal(value,initial[name])
        sources=['human_fly/weighted_feedback.py','scripts/train_weighted_feedback.py','scripts/review_weighted_feedback.py',__file__]
        report.update(passed=True,actual_updates=26,base_qualification_sha256=parent,
                      first_phase_update_exact=True,mixed_resume_exact=True,
                      boundary_scope='Synthetic counter placement at2048 after one actual update, then8+8 updates plus8-update exact replay; not a trained production prefix.',
                      source_sha256={p:sha256(Path(p)) for p in sources},baseline_sha256=sha256(DATA_ROOT/'initial-review/report.json'),
                      correction_report_sha256=digest,elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:report['error']=repr(exc);raise
    finally:(QUAL/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
