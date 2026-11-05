"""Bounded fresh CPU intervention predictor; no deployed policy or physics."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import time

import torch

from human_fly.transition_sequence_predictor import ROOT,QUAL,DATA,TransitionSequencePredictor,dataset
from human_fly.short_predictor import TARGET,digest
from human_fly.runtime import ZONE


def qualification():
    p=QUAL/'report.json';r=json.loads(p.read_text());assert r['passed'] and not (QUAL/'failure.json').exists()
    for path,h in r['source_sha256'].items():assert digest(path)==h,path
    assert digest(DATA/'report.json')==r['state_report_sha256']
    assert digest('artifacts/verification/transition-load-20261105/report.json')==r['transition_audit_sha256']
    return digest(p)


def verify_runtime(result,segment):
    p=Path(result['runtime_record']);assert p.parent==Path('artifacts/runtime')
    lines=[json.loads(s) for s in p.read_text().splitlines()];c=lines[0]['command']
    assert c[c.index('-m')+1]=='scripts.train_transition_sequence_predictor' and Path(c[c.index('--output')+1])==segment
    assert lines[-1]['event']=='finish' and lines[-1]['reason']=='completed' and lines[-1]['returncode']==0


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path);p.add_argument('--seconds',type=float,default=900);a=p.parse_args()
    torch.set_num_threads(1);qualified=qualification()
    assert a.output.parent==ROOT and a.output.name.startswith('training')
    if a.seconds>0:
        assert '-check' not in a.output.name
        launch=json.loads((QUAL/'launcher-report.json').read_text());assert launch['passed'] and launch['qualification_sha256']==qualified
    rows,norms,meta=dataset();learner=TransitionSequencePredictor(rows,norms,meta)
    if a.resume:
        prior=json.loads((a.resume.parent/'result.json').read_text())
        assert not prior['completed_endpoint'] and prior['stop_reason']=='deadline' and not (a.resume.parent/'failure.json').exists()
        if a.seconds>0:assert '-check' not in a.resume.parent.name
        verify_runtime(prior,a.resume.parent);assert digest(a.resume)==prior['checkpoint_sha256']
        saved=torch.load(a.resume,map_location='cpu',weights_only=True)
        assert saved['production'] and saved['qualification_sha256']==qualified;learner.restore(saved)
    a.output.mkdir(parents=True,exist_ok=False)
    runtime=list(Path('artifacts/runtime').glob(f'*-{os.getppid()}.jsonl'));assert len(runtime)==1
    started=time.monotonic();deadline=min(time.time()+a.seconds,float(os.environ.get('HUMAN_FLY_JOB_DEADLINE_EPOCH','inf'))-20);stop=False;history=[]
    def halt(*_):
        nonlocal stop
        stop=True
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,halt)
    def save():
        target=a.output/f'checkpoint-{learner.updates:06}.pt';temp=a.output/'writing.pt'
        torch.save({**learner.checkpoint(),'production':True,'qualification_sha256':qualified},temp);temp.replace(target);return target
    try:
        while learner.updates<TARGET and time.time()<deadline and not stop:
            row=learner.update()
            if learner.updates%256==0:
                row['elapsed_seconds']=time.monotonic()-started;history.append(row);print(json.dumps(row),flush=True)
            if learner.updates%1024==0:save()
        path=save();result=dict(completed_endpoint=learner.updates==TARGET,iterations=learner.updates,member_updates=3*learner.updates,
            target=TARGET,checkpoint=str(path),checkpoint_sha256=digest(path),qualification_sha256=qualified,metadata=meta,history=history,
            elapsed_seconds=time.monotonic()-started,created_at=datetime.now(ZONE).isoformat(),runtime_record=str(runtime[0]),
            stop_reason='complete' if learner.updates==TARGET else 'signal' if stop else 'deadline',physical_decisions=0,actor_updates=0,fit_device='cpu')
        (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    except BaseException as exc:
        path=save();(a.output/'failure.json').write_text(json.dumps(dict(error=repr(exc),unselectable_checkpoint=str(path)))+'\n');raise


if __name__=='__main__':main()
