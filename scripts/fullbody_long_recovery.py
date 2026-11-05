"""Longer teacher/fly diagnostics, upper-feedback intervention and 100k physical RL."""
import os
import subprocess
import sys
from datetime import datetime
from human_fly.runtime import ZONE, seconds_available


def run(module,*args,cpu=False):
    # Recheck for each child experiment, including within a long admitted batch.
    seconds_available(datetime.now(ZONE),1.)
    env=dict(os.environ)
    python=sys.executable
    if cpu:
        env.update(HUMAN_FLY_DEVICE='cpu',CUDA_VISIBLE_DEVICES='')
        python='.venv/bin/python'
    subprocess.run([python,'-u','-B','-m',module,*args],check=True,env=env)


parent='artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt'
run('scripts.check_fullbody_continuation',
    '--short','artifacts/fullbody/grouped-ppo-50k-gentle-dev',
    '--long','artifacts/fullbody/grouped-ppo-50k-endurance-dev',cpu=True)
run('scripts.validate_balance','artifacts/fullbody/grouped-round2-250k-dev',cpu=True)
run('scripts.ablate_upper_feedback','--checkpoint',parent,
    '--baseline','artifacts/fullbody/grouped-round2-250k-dev',
    '--output','artifacts/fullbody/grouped-250k-upper-replay',
    '--seeds','100','102','103','--only','calm','back-shove',cpu=True)
run('scripts.ablate_upper_feedback','--checkpoint',parent,
    '--baseline','artifacts/fullbody/grouped-round2-250k-dev',
    '--output','artifacts/fullbody/grouped-250k-arms-replay','--region','arms',
    '--seeds','100','102','103','--only','calm','back-shove',cpu=True)
run('scripts.ablate_upper_feedback',
    '--output','artifacts/fullbody/teacher-arms-replay','--region','arms',
    '--seeds','100','102','103','--only','calm','back-shove',cpu=True)
run('scripts.fullbody_baselines','--output','artifacts/fullbody/teacher-endurance-20261030',
    '--cycles','30','--max-steps','1800','--seeds','100','102','103',
    '--only','calm','back-shove',cpu=True)
run('scripts.evaluate_fullbody','--checkpoint',parent,
    '--output','artifacts/fullbody/grouped-round2-250k-endurance-dev',
    '--cycles','30','--max-steps','1800','--only','calm','back-shove',cpu=True)
run('scripts.analyze_fullbody','artifacts/fullbody/grouped-round2-250k-endurance-dev',cpu=True)
run('scripts.check_fullbody_continuation',
    '--short','artifacts/fullbody/grouped-round2-250k-dev',
    '--long','artifacts/fullbody/grouped-round2-250k-endurance-dev',cpu=True)
run('scripts.evaluate_fullbody','--checkpoint',parent,
    '--output','artifacts/fullbody/grouped-round2-250k-extra-dev',
    '--seeds',*map(str,range(104,110)),
    '--only','calm','wind','shoulder-right-jab','back-shove',cpu=True)
run('scripts.evaluate_fullbody','--checkpoint',parent,
    '--output','artifacts/fullbody/grouped-round2-250k-gentle-dev',
    '--scenarios','configs/fullbody-gentle-diagnostics.json',cpu=True)
run('human_fly.ppo','--checkpoint',parent,
    '--output','artifacts/recovery/fullbody-round2-ppo-100k',
    '--device','cuda:0','--steps','100000','--rollout','512','--batch','32',
    '--learning-rate','.000001','--horizon','15','--std','.02','--seconds','1500',
    '--save-every','10','--seed','33')
checkpoint='artifacts/recovery/fullbody-round2-ppo-100k/checkpoint-0100000.pt'
run('scripts.evaluate_fullbody','--checkpoint',checkpoint,
    '--output','artifacts/fullbody/round2-ppo-100k-dev',
    '--seeds',*map(str,range(100,110)),
    '--only','calm','wind','shoulder-right-jab','back-shove',cpu=True)
run('scripts.evaluate_fullbody','--checkpoint',checkpoint,
    '--output','artifacts/fullbody/round2-ppo-100k-gentle-dev',
    '--scenarios','configs/fullbody-gentle-diagnostics.json',cpu=True)
run('scripts.analyze_fullbody','artifacts/fullbody/round2-ppo-100k-dev',cpu=True)
run('scripts.analyze_fullbody','artifacts/fullbody/round2-ppo-100k-gentle-dev',cpu=True)
