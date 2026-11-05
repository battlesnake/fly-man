"""Frozen endpoint fitting check; reuse the original audit without new physics."""
import json
from pathlib import Path
import time

import torch

from human_fly.feedback_fit import ROOT as DATA_ROOT,load_teacher_bank,load_corrections
from human_fly.imitation import checkpoint_policy
from human_fly.stage0 import sha256
from human_fly.weighted_feedback import ROOT
from scripts.audit_feedback_fit import metrics
from scripts.train_weighted_feedback import qualification

OUTPUT=Path('artifacts/verification/weighted-feedback-fit-error-20261105')


def main():
    torch.set_num_threads(1);qualified=qualification();started=time.monotonic()
    result=json.loads((ROOT/'training/result.json').read_text())
    review=json.loads((ROOT/'development/report.json').read_text())
    assert result['completed_endpoint'] and result['supervised_updates']==4096 and review['completed']
    assert not (ROOT/'training/failure.json').exists() and not (ROOT/'development/failure.json').exists()
    endpoint=Path(result['checkpoint']);assert sha256(endpoint)==result['checkpoint_sha256']==review['checkpoint_sha256']
    oldpath=Path('artifacts/verification/feedback-fit-error-20261105/report.json')
    old=json.loads(oldpath.read_text());assert old['completed']
    OUTPUT.mkdir(parents=True,exist_ok=False)
    report=dict(completed=False,physical_decisions=0,optimizer_updates=0,
                scope='Frozen training-label errors of the complete weighted endpoint; not model selection or evidence of physical control.')
    paths=[endpoint,oldpath,DATA_ROOT/'teacher-bank.json',DATA_ROOT/'corrections/report.json',DATA_ROOT/'corrections/admitted.npz']
    before={str(p):sha256(p) for p in paths}
    try:
        bank,_=load_teacher_bank();correction,_=load_corrections()
        first=tuple(x[::75] for x in correction)
        later=tuple(x.reshape(-1,75,x.shape[1])[:,1:].reshape(-1,x.shape[1]) for x in correction)
        assert len(first[0])==51 and len(later[0])==3774
        saved=torch.load(endpoint,map_location='cpu',weights_only=True)
        assert saved['qualification_sha256']==qualified
        actor=checkpoint_policy(saved,backend='compiled');actor.eval()
        weights={k:v.clone() for k,v in actor.state_dict().items()}
        datasets=[('teacher',bank),('all_corrections',correction),('first_takeover',first),('later_teacher_steps',later)]
        measured={name:metrics(actor,*data) for name,data in datasets}
        for k,v in actor.state_dict().items():assert torch.equal(v,weights[k])
        for p,h in before.items():assert sha256(Path(p))==h
        report.update(completed=True,input_sha256=before,qualification_sha256=qualified,
                      metrics=measured,previous_endpoint_metrics=old['models']['rejected_endpoint'],
                      source_sha256={p:sha256(Path(p)) for p in (__file__,'scripts/audit_feedback_fit.py')},
                      elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:report['error']=repr(exc);raise
    finally:(OUTPUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
