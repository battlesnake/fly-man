"""Audit the latest interrupted checkpoint; six engineering updates only."""
from datetime import datetime
import json
from pathlib import Path
import time

import torch

from human_fly.intrinsic_graph_fit import ROOT, IntrinsicGraphFit, TARGET, data
from human_fly.stage0 import sha256
from human_fly.runtime import ZONE
from scripts.qualify_feedback_fit import equal
from scripts.train_intrinsic_graph_fit import qualification
from scripts.intrinsic_interruption_support import AUDIT


def finite(value):
    if isinstance(value,torch.Tensor):assert torch.isfinite(value).all()
    elif isinstance(value,dict):
        for v in value.values():finite(v)
    elif isinstance(value,(tuple,list)):
        for v in value:finite(v)


def main():
    torch.set_num_threads(1);qualified=qualification();started=time.monotonic()
    AUDIT.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,physical_decisions=0,actual_engineering_updates=0,production_weights=False)
    try:
        segment=ROOT/'training';assert not (segment/'result.json').exists() and not (segment/'failure.json').exists()
        assert not (ROOT/'development').exists(),'No intermediate physical evaluation allowed'
        runtime=Path('artifacts/runtime/20261105T035827-934600.jsonl')
        console=Path('artifacts/runtime/intrinsic-training-20261105-console.log')
        events=[json.loads(line) for line in runtime.read_text().splitlines()]
        assert events[0]['event']=='start' and not any(r['event']=='finish' for r in events)
        assert 'terminated-by=supervisor-signal:SIGTERM' in console.read_text()
        checkpoints=sorted(segment.glob('checkpoint-[0-9]*.pt'))
        path=checkpoints[-1]
        saved=torch.load(path,map_location='cpu',weights_only=True);finite(saved)
        assert saved['production'] and saved['qualification_sha256']==qualified
        count=saved['supervised_updates'];assert path.name==f'checkpoint-{count:06}.pt' and 0<count<TARGET
        logs=[json.loads(line) for line in console.read_text().splitlines() if line.startswith('{"update":')]
        assert max(row['update'] for row in logs)==count
        steps=[float(v['step']) for v in saved['optimizer']['state'].values()]
        assert steps and all(v==count for v in steps)
        bank,coverage,digest,_=data();learner=IntrinsicGraphFit(bank,coverage,digest);learner.restore(saved)
        restored=learner.checkpoint();equal({k:saved[k] for k in restored},restored)
        for _ in range(2):learner.update();report['actual_engineering_updates']+=1
        split=learner.checkpoint()
        for _ in range(2):learner.update();report['actual_engineering_updates']+=1
        expected=learner.checkpoint()
        replay=IntrinsicGraphFit(bank,coverage,digest);replay.restore(split)
        for _ in range(2):replay.update();report['actual_engineering_updates']+=1
        equal(expected,replay.checkpoint());finite(expected)
        # Engineering endpoints stay explicitly excluded from production.
        torch.save(expected,AUDIT/'engineering-discarded.pt')
        sources=[__file__,'scripts/intrinsic_interruption_support.py','scripts/continue_intrinsic_fit.py',
                 'scripts/review_intrinsic_continuation.py','scripts/check_intrinsic_continuation_launcher.py']
        report.update(passed=True,created_at=datetime.now(ZONE).isoformat(),checkpoint=str(path),
                      checkpoint_sha256=sha256(path),supervised_updates=count,target_updates=TARGET,
                      qualification_sha256=qualified,optimizer_steps=steps,restore_exact=True,replay_exact=True,
                      interrupted_artifact_sha256={str(p):sha256(p) for p in (path,runtime,console)},
                      source_sha256={p:sha256(Path(p)) for p in sources},
                      boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                      lost_uncheckpointed_updates='Unknown; none appear in the last logged counter. No completion inferred.',
                      scope='Externally signalled incomplete fit, not a normal deadline or physical failure.',
                      elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:report['error']=repr(exc);raise
    finally:(AUDIT/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
