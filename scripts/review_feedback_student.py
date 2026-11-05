"""Predeclared initial/final physical review; never evaluate the 2048 collection actor."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import torch

from human_fly.feedback_fit import INITIAL,INITIAL_SHA,VERSION,load_teacher_bank
from human_fly.feedback_rollout import rollout
from human_fly.imitation import checkpoint_policy
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256
from human_fly.teacher_distillation import ROOT,TeacherWorld,pulse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path)
    args=parser.parse_args();torch.set_num_threads(1)
    bank=json.loads((ROOT/'teacher-bank.json').read_text());assert bank['completed'] and bank['admission_passed']
    initial=args.checkpoint is None
    path=INITIAL if initial else args.checkpoint
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if initial:assert sha256(path)==INITIAL_SHA
    else:
        assert saved['algorithm']==VERSION and saved['supervised_updates']==4096
        assert not (path.parent/'failure.json').exists()
        assert saved['bank_report_sha256']==sha256(ROOT/'teacher-bank.json')
    output=ROOT/('initial-review' if initial else 'final-review');output.mkdir(exist_ok=False)
    report=dict(completed=False,admission_passed=False,created_at=datetime.now(ZONE).isoformat(),trials=[],
                checkpoint=str(path),checkpoint_sha256=sha256(path),physical_decisions=0,teacher_calls=0,
                source_sha256={p:sha256(Path(p)) for p in (__file__,'human_fly/feedback_rollout.py','human_fly/teacher_distillation.py')})
    world=None
    try:
        actor=checkpoint_policy(saved,backend='compiled');actor.eval();world=TeacherWorld()
        def policy(x):
            with torch.inference_mode():return actor(torch.from_numpy(x)[None])[0].numpy()
        for seed in range(40,48):
            world.reset(seed)
            item,_=rollout(world,policy,6.,output/f'calm-seed-{seed}')
            item['condition']='calm';report['trials'].append(item)
            print(json.dumps(item),flush=True)
        count=sum(x['passed'] for x in report['trials'])
        baseline=count if initial else json.loads((ROOT/'initial-review/report.json').read_text())['calm_passes']
        admitted=not initial and count>=6 and count>=baseline and not any(x['invalid'] for x in report['trials'])
        if admitted:
            for seed in range(40,48):
                world.reset(seed,disturbance=pulse(seed if seed%2 else seed+101))
                item,_=rollout(world,policy,6.,output/f'pulse-seed-{seed}')
                item['condition']='mild_pulse';report['trials'].append(item);print(json.dumps(item),flush=True)
        assert world.teacher_calls==0
        report.update(completed=True,calm_passes=count,admission_passed=admitted,
                      mild_pulse_passes=sum(x['passed'] for x in report['trials'] if x['condition']=='mild_pulse') if admitted else None,
                      physical_decisions=world.decisions,scope='Excluded-training physical walking screen, not final tests or strong recovery.')
    except BaseException as exc:
        report['error']=repr(exc);(output/'failure.json').write_text(json.dumps({'error':repr(exc)})+'\n');raise
    finally:
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if world is not None:world.close()


if __name__=='__main__':main()
