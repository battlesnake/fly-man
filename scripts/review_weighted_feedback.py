"""Unchanged physical gates for the separately declared correction-weighted fit."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import torch

from human_fly.feedback_rollout import rollout
from human_fly.imitation import checkpoint_policy
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256
from human_fly.teacher_distillation import TeacherWorld,pulse
from human_fly.weighted_feedback import ROOT,DATA_ROOT,VERSION,MIXTURE
from scripts.train_weighted_feedback import qualification


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training',type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(1);qualified=qualification()
    result=json.loads((args.training/'result.json').read_text())
    assert result['completed_endpoint'] and result['supervised_updates']==4096 and not (args.training/'failure.json').exists()
    path=Path(result['checkpoint']);assert sha256(path)==result['checkpoint_sha256']
    saved=torch.load(path,map_location='cpu',weights_only=True)
    assert saved['algorithm']==VERSION and saved['mixture_counts']==MIXTURE and saved['supervised_updates']==4096
    assert saved['production'] and saved['qualification_sha256']==qualified
    output=ROOT/'development';output.mkdir(exist_ok=False)
    report=dict(completed=False,admission_passed=False,created_at=datetime.now(ZONE).isoformat(),trials=[],
                checkpoint=str(path),checkpoint_sha256=sha256(path),physical_decisions=0,teacher_calls=0,
                baseline_report=str(DATA_ROOT/'initial-review/report.json'),baseline_sha256=sha256(DATA_ROOT/'initial-review/report.json'),
                source_sha256=sha256(Path(__file__)))
    world=None
    try:
        actor=checkpoint_policy(saved,backend='compiled');actor.eval();world=TeacherWorld()
        def policy(x):
            with torch.inference_mode():return actor(torch.from_numpy(x)[None])[0].numpy()
        for seed in range(40,48):
            world.reset(seed);item,_=rollout(world,policy,6.,output/f'calm-seed-{seed}')
            item['condition']='calm';report['trials'].append(item);print(json.dumps(item),flush=True)
        count=sum(x['passed'] for x in report['trials'])
        baseline=json.loads((DATA_ROOT/'initial-review/report.json').read_text())['calm_passes']
        admitted=count>=6 and count>=baseline and not any(x['invalid'] for x in report['trials'])
        if admitted:
            for seed in range(40,48):
                world.reset(seed,disturbance=pulse(seed if seed%2 else seed+101))
                item,_=rollout(world,policy,6.,output/f'pulse-seed-{seed}')
                item['condition']='mild_pulse';report['trials'].append(item);print(json.dumps(item),flush=True)
        assert world.teacher_calls==0
        report.update(completed=True,calm_passes=count,admission_passed=admitted,
                      mild_pulse_passes=sum(x['passed'] for x in report['trials'] if x['condition']=='mild_pulse') if admitted else None,
                      physical_decisions=world.decisions,scope='Excluded-training six-second physical gate; no promotion or strong recovery claim.')
    except BaseException as exc:
        report['error']=repr(exc);(output/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if world is not None:world.close()


if __name__=='__main__':main()
