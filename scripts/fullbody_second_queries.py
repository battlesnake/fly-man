"""Second bounded teacher-query round with less intervention, then physical checks."""
import os
import subprocess
import sys


def run(module,*args,cpu=False):
    env=dict(os.environ)
    python=sys.executable
    if cpu:
        env.update(HUMAN_FLY_DEVICE='cpu',CUDA_VISIBLE_DEVICES='')
        python='.venv/bin/python'
    subprocess.run([python,'-u','-B','-m',module,*args],check=True,env=env)


run('unittest','discover','-s','tests','-v',cpu=True)
run('scripts.plot_fullbody_progress',cpu=True)
run('scripts.evaluate_fullbody',
    '--checkpoint','artifacts/recovery/fullbody-grouped-ppo-50k/checkpoint-0050000.pt',
    '--output','artifacts/fullbody/grouped-ppo-50k-endurance-dev',
    '--scenarios','configs/fullbody-gentle-diagnostics.json',
    '--only','calm','gentle-left-jab','gentle-left-long-shove','gentle-back-long-shove',
    '--seeds','100','102','103','--cycles','30','--max-steps','1800',cpu=True)
run('scripts.analyze_fullbody','artifacts/fullbody/grouped-ppo-50k-endurance-dev',cpu=True)
parent='artifacts/imitation/fullbody-grouped-150k/checkpoint-150000.pt'
queries='artifacts/imitation/fullbody-queries-round2'
run('human_fly.dagger','--checkpoint',parent,'--body','full',
    '--seeds',*map(str,range(300,332)), '--expert-probability','.5',
    '--max-steps','400','--cycles','10','--cycle-frame','1',
    '--disturbances','configs/fullbody-training.json','--output',queries,cpu=True)
output='artifacts/imitation/fullbody-grouped-round2-250k'
run('human_fly.imitation','--kind','graph','--graph-backend','compiled','--device','cuda:0',
    '--train-data','artifacts/imitation/fullbody-teacher-train',
    'artifacts/imitation/fullbody-queries-round1',queries,
    '--validation-data','artifacts/imitation/fullbody-teacher-validation',
    '--resume',parent,'--output',output,'--steps','250000','--batch','32',
    '--report-every','25000','--learning-rate','.0001','--seed','30')
for step in (200000,250000):
    checkpoint=output+f'/checkpoint-{step:06}.pt'
    destination=f'artifacts/fullbody/grouped-round2-{step//1000}k-dev'
    run('scripts.evaluate_fullbody','--checkpoint',checkpoint,'--output',destination,
        '--only','calm','wind','shoulder-right-jab','back-shove',cpu=True)
    run('scripts.analyze_fullbody',destination,cpu=True)
