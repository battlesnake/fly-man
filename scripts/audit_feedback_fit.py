"""Frozen data-fitting diagnostic only; no native steps, optimizer or selection."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from human_fly.feedback_fit import INITIAL,ROOT,load_teacher_bank,load_corrections
from human_fly.imitation import checkpoint_policy
from human_fly.stage0 import sha256

OUTPUT=Path('artifacts/verification/feedback-fit-error-20261105')


def metrics(actor,x,y):
    weights=torch.full((700,),700/(2*600));weights[:100]=700/(2*100)
    sums=dict(action=0.,excitation=0.,leg_action=0.,upper_action=0.,saturated=0.,slope=0.,clipped=0.)
    count=0
    with torch.inference_mode():
        for begin in range(0,len(x),64):
            xx=x[begin:begin+64];yy=y[begin:begin+64];pred=actor(xx);n=len(xx)
            squared=(pred-yy).square();exc=(torch.sigmoid(5*(pred-.5))-torch.sigmoid(5*(yy-.5))).square()
            z=actor.encoder(xx);slope=1-torch.tanh(z).square()
            rows=dict(action=(squared*weights).mean(),excitation=(exc*weights).mean(),leg_action=squared[:,:100].mean(),
                      upper_action=squared[:,100:].mean(),saturated=(z.abs()>3).float().mean(),slope=slope.mean(),
                      clipped=(xx[:,:2289].abs()>=10).float().mean())
            for k,v in rows.items():sums[k]+=n*float(v)
            count+=n
    return dict(rows=count,**{k:v/count for k,v in sums.items()})


def main():
    torch.set_num_threads(1);OUTPUT.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(completed=False,physical_decisions=0,optimizer_updates=0,
                scope='Read-only audit of a completed rejected endpoint on its existing training labels. Not selection or physical authority.')
    try:
        teacher,_=load_teacher_bank();correction,correction_sha=load_corrections()
        c=json.loads((ROOT/'corrections/report.json').read_text())
        assert len(correction[0])==75*c['admitted_branches']
        first=tuple(a[::75] for a in correction)
        rest=tuple(a.reshape(-1,75,a.shape[1])[:,1:].reshape(-1,a.shape[1]) for a in correction)
        final=json.loads((ROOT/'training-stage2/result.json').read_text());assert final['completed_endpoint']
        physical=json.loads((ROOT/'final-review/report.json').read_text());assert physical['completed'] and not physical['admission_passed']
        endpoint=Path(final['checkpoint']);assert sha256(endpoint)==final['checkpoint_sha256']
        before={str(p):sha256(p) for p in (INITIAL,endpoint,ROOT/'teacher-bank.json',ROOT/'corrections/report.json')}
        report['input_sha256']=before;report['models']={}
        for name,path in [('fresh',INITIAL),('rejected_endpoint',endpoint)]:
            saved=torch.load(path,map_location='cpu',weights_only=True);actor=checkpoint_policy(saved,backend='compiled');actor.eval()
            old={k:v.clone() for k,v in actor.state_dict().items()}
            result={label:metrics(actor,*data) for label,data in [('teacher',teacher),('all_corrections',correction),('first_takeover',first),('later_teacher_steps',rest)]}
            for k,v in actor.state_dict().items():assert torch.equal(v,old[k])
            report['models'][name]=result
            if name=='fresh':
                groups=actor.config['muscle_groups'];assert len(groups)==138
                group_error=0.
                for _,y in (teacher,correction):
                    for g in groups:group_error=max(group_error,float((y[:,g]-y[:,g[0]:g[0]+1]).abs().max()))
                report['maximum_teacher_within_group_action_difference']=group_error
            del actor,old,saved
        for p,h in before.items():assert sha256(Path(p))==h
        report.update(completed=True,source_sha256=sha256(Path(__file__)),
                      admitted_first_takeover_rows=len(first[0]),all_correction_rows=len(correction[0]),
                      expected_first_takeover_fraction_in_stage2=.5*len(first[0])/len(correction[0]),
                      elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:report['error']=repr(exc);raise
    finally:(OUTPUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
