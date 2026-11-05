"""Fresh explicit-balance input endpoint with bounded CPU continuation."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import time

import torch

from human_fly.free_balance_fit import FreeBalanceFit,ROOT,QUAL,ARCHIVE,ARCHIVE_SHA,TARGET,data
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256
from scripts.train_student_coverage import qualification as verify_base


def qualification():
    base=verify_base();path=QUAL/'report.json';r=json.loads(path.read_text())
    assert r['passed'] and r['base_qualification_sha256']==base
    for p,h in r['source_sha256'].items():assert sha256(Path(p))==h,p
    assert sha256(ARCHIVE/'report.json')==r['archive_report_sha256']
    assert sha256(ARCHIVE/'features.npz')==ARCHIVE_SHA
    return sha256(path)


def verify_runtime_result(result,segment):
    path=Path(result['runtime_record'])
    assert path.parent==Path('artifacts/runtime')
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    command=rows[0]['command'];assert rows[0]['event']=='start'
    assert command[command.index('-m')+1]=='scripts.train_free_balance_fit'
    assert Path(command[command.index('--output')+1])==segment
    assert rows[-1]['event']=='finish' and rows[-1]['reason']=='completed' and rows[-1]['returncode']==0


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path);p.add_argument('--seconds',type=float,default=1500.)
    a=p.parse_args();torch.set_num_threads(1);qualified=qualification()
    assert a.output.parent==ROOT and a.output.name.startswith('training')
    if a.seconds>0:
        assert '-check' not in a.output.name
        launch=json.loads((QUAL/'launcher-report.json').read_text())
        assert launch['passed'] and launch['qualification_sha256']==qualified
    bank,noise,noise_sha,student,digest,provenance=data();learner=FreeBalanceFit(bank,noise,noise_sha,student,digest)
    if a.resume:
        r=json.loads((a.resume.parent/'result.json').read_text())
        assert not r['completed_endpoint'] and not (a.resume.parent/'failure.json').exists()
        if a.seconds>0:assert '-check' not in a.resume.parent.name,'Engineering checkpoint excluded'
        assert r['stop_reason']=='deadline';verify_runtime_result(r,a.resume.parent)
        assert sha256(a.resume)==r['checkpoint_sha256']
        saved=torch.load(a.resume,map_location='cpu',weights_only=True)
        assert saved['production'] and saved['qualification_sha256']==qualified;learner.restore(saved)
    a.output.mkdir(parents=True,exist_ok=False)
    records=list(Path('artifacts/runtime').glob(f'*-{os.getppid()}.jsonl'))
    assert len(records)==1,'Must be launched directly by the runtime supervisor'
    started=time.monotonic();deadline=min(time.time()+a.seconds,float(os.getenv('HUMAN_FLY_JOB_DEADLINE_EPOCH','inf'))-20)
    stop=False;history=[]
    def halt(*_):
        nonlocal stop
        stop=True
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,halt)
    def save():
        path=a.output/f'checkpoint-{learner.updates:06}.pt';tmp=a.output/'checkpoint-writing.pt'
        torch.save({**learner.checkpoint(),'production':True,'qualification_sha256':qualified},tmp);tmp.replace(path);return path
    try:
        while learner.updates<TARGET and time.time()<deadline and not stop:
            row=learner.update()
            if learner.updates%256==0:
                row['elapsed_seconds']=time.monotonic()-started;history.append(row);print(json.dumps(row),flush=True)
            if learner.updates%1024==0:save()
        path=save();result=dict(completed_endpoint=learner.updates==TARGET,supervised_updates=learner.updates,
                              target_updates=TARGET,checkpoint=str(path),checkpoint_sha256=sha256(path),
                              qualification_sha256=qualified,data_report_sha256=digest,teacher_provenance=provenance,
                              fit_device='cpu',history=history,
                              elapsed_seconds=time.monotonic()-started,created_at=datetime.now(ZONE).isoformat(),physical_decisions=0,
                              runtime_record=str(records[0]),stop_reason='complete' if learner.updates==TARGET else 'signal' if stop else 'deadline')
        (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    except BaseException as exc:
        path=save();(a.output/'failure.json').write_text(json.dumps(dict(error=repr(exc),unselectable_checkpoint=str(path)))+'\n');raise


if __name__=='__main__':main()
