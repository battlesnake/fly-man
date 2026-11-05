"""Frozen fixed-endpoint coverage audit; no physics, optimizer or selection."""
import argparse
import json
from pathlib import Path
import time

import torch

from human_fly.coverage_cpu_fit import ROOT,TARGET,DATA,data
from human_fly.feedback_fit import INITIAL,load_corrections,ROOT as ORIGINAL
from human_fly.imitation import checkpoint_policy
from human_fly.stage0 import sha256
from scripts.audit_feedback_fit import metrics
from scripts.train_cpu_coverage_fit import qualification,verify_runtime_result

OUTPUT=Path('artifacts/verification/coverage-fit-error-20261105')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--training',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(1);qualified=qualification();started=time.monotonic()
    result=json.loads((args.training/'result.json').read_text())
    review=json.loads((ROOT/'development/report.json').read_text())
    assert result['completed_endpoint'] and result['supervised_updates']==TARGET and review['completed']
    assert not (args.training/'failure.json').exists() and not (ROOT/'development/failure.json').exists()
    verify_runtime_result(result,args.training)
    endpoint=Path(result['checkpoint']);assert sha256(endpoint)==result['checkpoint_sha256']==review['checkpoint_sha256']
    baseline_path=Path('artifacts/verification/feedback-fit-error-20261105/report.json')
    baseline=json.loads(baseline_path.read_text());assert baseline['completed']
    OUTPUT.mkdir(parents=True,exist_ok=False)
    report=dict(completed=False,physical_decisions=0,teacher_calls=0,optimizer_updates=0,
                scope='Frozen complete-data label and representation measurements; not physical recovery or model selection.')
    paths=[endpoint,INITIAL,baseline_path,DATA/'report.json',DATA/'admitted.npz',ORIGINAL/'teacher-bank.json',
           ORIGINAL/'corrections/report.json',ORIGINAL/'corrections/admitted.npz']
    before={str(p):sha256(p) for p in paths}
    try:
        bank,coverage,_,_=data();correction,_=load_corrections()
        first=tuple(x[::75] for x in coverage)
        later=tuple(x.reshape(-1,75,x.shape[1])[:,1:].reshape(-1,x.shape[1]) for x in coverage)
        assert len(first[0])==64 and len(later[0])==4736
        saved=torch.load(endpoint,map_location='cpu',weights_only=True);assert saved['qualification_sha256']==qualified
        actor=checkpoint_policy(saved,backend='compiled').eval();weights={k:v.clone() for k,v in actor.state_dict().items()}
        datasets=[('teacher',bank),('noisy_continuations',coverage),('first_noisy_correction',first),
                  ('later_noisy_steps',later),('excluded_old_takeovers',correction)]
        measured={name:metrics(actor,*values) for name,values in datasets}
        for k,v in actor.state_dict().items():assert torch.equal(v,weights[k])
        del actor,weights,saved
        fresh=checkpoint_policy(torch.load(INITIAL,map_location='cpu',weights_only=True),backend='compiled').eval()
        weights={k:v.clone() for k,v in fresh.state_dict().items()}
        fresh_noise=metrics(fresh,*coverage)
        for k,v in fresh.state_dict().items():assert torch.equal(v,weights[k])
        for p,h in before.items():assert sha256(Path(p))==h,p
        report.update(completed=True,qualification_sha256=qualified,input_sha256=before,metrics=measured,
                      fresh_noisy_baseline=fresh_noise,reused_original_baselines=baseline['models'],
                      physical_review_sha256=sha256(ROOT/'development/report.json'),
                      source_sha256={p:sha256(Path(p)) for p in (__file__,'scripts/audit_feedback_fit.py')},
                      elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:report['error']=repr(exc);raise
    finally:(OUTPUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
