"""Actual supervised optimizer/RNG qualification; engineering actors are discarded."""
import copy
import json
from pathlib import Path
import time

import torch

from human_fly.feedback_fit import FeedbackFit,QUAL,ROOT,INITIAL,load_teacher_bank
from human_fly.stage0 import sha256


def equal(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b


def main():
    torch.set_num_threads(1);QUAL.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report={'passed':False,'actual_updates':0,'physical_decisions':0}
    try:
        bank,provenance=load_teacher_bank();learner=FeedbackFit(bank)
        fresh=copy.deepcopy(learner.actor.state_dict())
        with torch.no_grad():
            x=bank[0][:8];normal=learner.actor(x);silent=learner.actor(x,silence_readout=True)
        assert float((normal-silent).abs().max())>1e-4
        for _ in range(16):learner.update()
        saved=learner.checkpoint();torch.save(saved,QUAL/'engineering-16.pt')
        for _ in range(16):learner.update()
        expected=learner.checkpoint()
        resumed=FeedbackFit(bank);resumed.restore(torch.load(QUAL/'engineering-16.pt',weights_only=True))
        for _ in range(16):resumed.update()
        equal(expected,resumed.checkpoint())
        changed=[]
        for name,value in learner.actor.state_dict().items():
            if not torch.equal(value,fresh[name]):changed.append(name)
            if not name.startswith(('encoder.','decoder.')):assert torch.equal(value,fresh[name])
        assert 'encoder.weight' in changed and 'decoder.weight' in changed
        # Synthetic counter placement exercises the stage boundary only; it is
        # explicitly NOT 2048 actual updates or a qualified production actor.
        boundary=copy.deepcopy(expected);boundary['supervised_updates']=2048
        learner=FeedbackFit(bank);learner.restore(boundary)
        try:learner.update()
        except ValueError:pass
        else:raise AssertionError('Missing correction data accepted')
        correction=tuple(t[::2].clone() for t in bank)
        learner=FeedbackFit(bank,correction,corrections_sha256='engineering-only')
        learner.restore(boundary)
        for _ in range(8):learner.update()
        split=learner.checkpoint()
        for _ in range(8):learner.update()
        expected=learner.checkpoint()
        resumed=FeedbackFit(bank,correction,corrections_sha256='engineering-only');resumed.restore(split)
        for _ in range(8):resumed.update()
        equal(expected,resumed.checkpoint())
        bad=copy.deepcopy(split);bad['corrections_sha256']='wrong'
        try:resumed.restore(bad)
        except ValueError:pass
        else:raise AssertionError('Changed correction bank accepted')
        sources=['human_fly/feedback_fit.py','scripts/train_feedback_fit.py',__file__,
                 'human_fly/graph_policy.py','human_fly/imitation.py','human_fly/teacher_distillation.py',
                 'human_fly/free_mocap.py','human_fly/free_teacher.py','scripts/qualify_free_teacher.py',
                 'human_fly/feedback_rollout.py','scripts/collect_feedback_corrections.py','scripts/review_feedback_student.py']
        data={p['path']:p['sha256'] for p in provenance}
        for p in (INITIAL,ROOT/'teacher-bank.json'):data[str(p)]=sha256(p)
        report.update(passed=True,actual_updates=72,first_stage_resume='16 actual updates to 32, exact optimizer/RNG/counter',
                      second_stage_resume='Synthetic placement at 2048; 8+8 actual mixed updates, exact 8-update replay',
                      source_sha256={p:sha256(Path(p)) for p in sources},data_sha256=data,
                      graph_silence_max_action_change=float((normal-silent).abs().max()),
                      changed_parameters=changed,graph_parameters_frozen=True,production_weights=False,
                      elapsed_seconds=time.monotonic()-start)
    except BaseException as exc:
        report['error']=repr(exc);raise
    finally:(QUAL/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
