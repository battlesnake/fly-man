"""Fixed supervised endpoint in bounded resumable CPU segments."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import time

import torch

from human_fly.feedback_fit import FeedbackFit,QUAL,ROOT,load_teacher_bank,load_corrections
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256


def verify_qualification():
    report=json.loads((QUAL/'report.json').read_text());assert report['passed']
    for p,h in report['source_sha256'].items():assert sha256(Path(p))==h,p
    for p,h in report['data_sha256'].items():assert sha256(Path(p))==h,p
    return sha256(QUAL/'report.json')


def validate_resume(path,target,qualification):
    result=json.loads((path.parent/'result.json').read_text())
    assert not (path.parent/'failure.json').exists() and not result['completed_endpoint']
    assert sha256(path)==result['checkpoint_sha256'] and result['target'] in (target,2048)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    assert saved.get('production') is True and saved['qualification_sha256']==qualification
    assert 0<=saved['supervised_updates']<target
    if target==4096:assert saved['supervised_updates']>=2048
    return saved


def run(output,target,seconds,resume=None):
    torch.set_num_threads(1);qualification=verify_qualification()
    baseline=json.loads((ROOT/'initial-review/report.json').read_text());assert baseline['completed']
    bank,provenance=load_teacher_bank()
    corrections,correction_sha=load_corrections() if target==4096 else (None,None)
    learner=FeedbackFit(bank,corrections,corrections_sha256=correction_sha)
    if resume:learner.restore(validate_resume(resume,target,qualification))
    elif target!=2048:raise ValueError('Second phase must continue the declared data-collection actor')
    if target==4096:
        report=json.loads((ROOT/'corrections/report.json').read_text())
        if learner.updates==2048:assert report['checkpoint_sha256']==sha256(resume)
    output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();deadline=min(time.time()+seconds,float(os.getenv('HUMAN_FLY_JOB_DEADLINE_EPOCH','inf'))-20)
    stop=False
    def halt(*_):
        nonlocal stop
        stop=True
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,halt)
    history=[]
    def save():
        path=output/f'checkpoint-{learner.updates:06}.pt';temporary=output/'checkpoint-writing.pt'
        torch.save({**learner.checkpoint(),'production':True,'qualification_sha256':qualification},temporary)
        temporary.replace(path);return path
    try:
        while learner.updates<target and time.time()<deadline and not stop:
            row=learner.update()
            if learner.updates%128==0:
                row['elapsed_seconds']=time.monotonic()-started;history.append(row);print(json.dumps(row),flush=True)
            if learner.updates%512==0:save()
        path=save()
        result=dict(completed_endpoint=learner.updates==4096,completed_stage=learner.updates==target,
                    target=target,supervised_updates=learner.updates,checkpoint=str(path),checkpoint_sha256=sha256(path),
                    qualification_sha256=qualification,history=history,teacher_provenance=provenance,
                    corrections_sha256=correction_sha,elapsed_seconds=time.monotonic()-started,
                    created_at=datetime.now(ZONE).isoformat(),physical_decisions=0)
        (output/'result.json').write_text(json.dumps(result,indent=2)+'\n');return result
    except BaseException as exc:
        path=save();(output/'failure.json').write_text(json.dumps(dict(error=repr(exc),unselectable_checkpoint=str(path)))+'\n');raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--target',type=int,choices=(2048,4096),required=True)
    p.add_argument('--seconds',type=float,default=1500);p.add_argument('--resume',type=Path)
    a=p.parse_args();run(a.output,a.target,a.seconds,a.resume)


if __name__=='__main__':main()
