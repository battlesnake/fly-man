"""Native physical gates for the complete coverage-fit endpoint only."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import torch

from human_fly.free_balance_fit import ROOT,VERSION,TARGET
from human_fly.feedback_rollout import rollout
from human_fly.free_balance_fit import load_actor as checkpoint_policy, BalanceWorld as TeacherWorld
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256
from human_fly.teacher_distillation import pulse
from scripts.train_free_balance_fit import qualification,verify_runtime_result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);qualified=qualification()
    result=json.loads((a.training/'result.json').read_text())
    assert result['completed_endpoint'] and result['supervised_updates']==TARGET and not (a.training/'failure.json').exists()
    assert result['stop_reason']=='complete';verify_runtime_result(result,a.training)
    path=Path(result['checkpoint']);assert sha256(path)==result['checkpoint_sha256']
    saved=torch.load(path,map_location='cpu',weights_only=True)
    assert saved['algorithm']==VERSION and saved['supervised_updates']==TARGET and saved['target_updates']==TARGET
    assert saved['production'] and saved['qualification_sha256']==qualified
    output=ROOT/'development';output.mkdir(exist_ok=False)
    report=dict(completed=False,admission_passed=False,created_at=datetime.now(ZONE).isoformat(),
                checkpoint=str(path),checkpoint_sha256=sha256(path),trials=[],physical_decisions=0,teacher_calls=0,
                source_sha256=sha256(Path(__file__)))
    world=None
    try:
        actor=checkpoint_policy(saved,backend='compiled');actor.eval();world=TeacherWorld()
        def policy(x):
            with torch.inference_mode():return actor(torch.from_numpy(x)[None])[0].numpy()
        def stage(label,horizon,pushed=False):
            cases=[]
            for seed in range(40,48):
                disturbance=pulse(seed if seed%2 else seed+101) if pushed else None
                world.reset(seed,disturbance=disturbance)
                item,_=rollout(world,policy,horizon,output/f'{label}-seed-{seed}')
                item['condition']=label;cases.append(item);report['trials'].append(item);print(json.dumps(item),flush=True)
            count=sum(x['passed'] for x in cases)
            return count,count>=6 and not any(x['invalid'] for x in cases)
        calm,short=stage('calm',6.)
        mild=endurance=None;passed=False
        if short:
            mild,pushed=stage('mild_pulse',6.,True)
            if pushed:endurance,passed=stage('calm_30s',30.)
        assert world.teacher_calls==0
        report.update(completed=True,admission_passed=passed,short_screen_passed=short,
                      calm_passes=calm,mild_pulse_passes=mild,endurance_passes=endurance,
                      physical_decisions=world.decisions,
                      scope='Development gates only; no retained-pin promotion, strong-push or repertoire claim.')
    except BaseException as exc:
        report['error']=repr(exc);(output/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if world is not None:world.close()


if __name__=='__main__':main()
