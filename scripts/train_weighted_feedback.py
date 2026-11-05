"""One fresh 4096-update correction-weighted fit; no failed-actor continuation."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import time

import torch

from human_fly.weighted_feedback import WeightedFeedbackFit,ROOT,QUAL,DATA_ROOT,data
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256
from scripts.train_feedback_fit import verify_qualification as verify_base


def qualification():
    parent=verify_base();report=json.loads((QUAL/'report.json').read_text());assert report['passed']
    assert report['base_qualification_sha256']==parent
    for p,h in report['source_sha256'].items():assert sha256(Path(p))==h,p
    assert sha256(DATA_ROOT/'initial-review/report.json')==report['baseline_sha256']
    assert sha256(DATA_ROOT/'corrections/report.json')==report['correction_report_sha256']
    return sha256(QUAL/'report.json')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path);p.add_argument('--seconds',type=float,default=1500.)
    args=p.parse_args();torch.set_num_threads(1);qualified=qualification()
    assert args.output.parent==ROOT and args.output.name.startswith('training')
    bank,corrections,digest,provenance=data();learner=WeightedFeedbackFit(bank,corrections,digest)
    if args.resume:
        result=json.loads((args.resume.parent/'result.json').read_text())
        assert not (args.resume.parent/'failure.json').exists() and not result['completed_endpoint']
        assert sha256(args.resume)==result['checkpoint_sha256']
        saved=torch.load(args.resume,map_location='cpu',weights_only=True)
        assert saved.get('production') is True and saved['qualification_sha256']==qualified
        learner.restore(saved)
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();deadline=min(time.time()+args.seconds,float(os.getenv('HUMAN_FLY_JOB_DEADLINE_EPOCH','inf'))-20)
    stop=False
    def halt(*_):
        nonlocal stop
        stop=True
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,halt)
    history=[]
    def save():
        path=args.output/f'checkpoint-{learner.updates:06}.pt';temp=args.output/'checkpoint-writing.pt'
        torch.save({**learner.checkpoint(),'production':True,'qualification_sha256':qualified},temp)
        temp.replace(path);return path
    try:
        while learner.updates<4096 and time.time()<deadline and not stop:
            row=learner.update()
            if learner.updates%128==0:
                row['elapsed_seconds']=time.monotonic()-started;history.append(row);print(json.dumps(row),flush=True)
            if learner.updates%512==0:save()
        path=save()
        result=dict(completed_endpoint=learner.updates==4096,supervised_updates=learner.updates,
                    checkpoint=str(path),checkpoint_sha256=sha256(path),qualification_sha256=qualified,
                    correction_report_sha256=digest,teacher_provenance=provenance,history=history,
                    elapsed_seconds=time.monotonic()-started,created_at=datetime.now(ZONE).isoformat(),physical_decisions=0)
        (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    except BaseException as exc:
        path=save();(args.output/'failure.json').write_text(json.dumps(dict(error=repr(exc),unselectable_checkpoint=str(path)))+'\n');raise


if __name__=='__main__':main()
