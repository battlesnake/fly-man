"""Bounded canonical CPU comparisons, GPU PPO smoke, and new teacher queries."""
import os
import subprocess
import sys


def run(module,*args,cpu=False):
    env = dict(os.environ)
    python = sys.executable
    if cpu:
        env.update(HUMAN_FLY_DEVICE='cpu',CUDA_VISIBLE_DEVICES='')
        python = '.venv/bin/python'
    subprocess.run([python,'-u','-B','-m',module,*args],check=True,env=env)


parent = 'artifacts/imitation/fullbody-graph-100k/checkpoint-100000.pt'
run('unittest','discover','-s','tests','-p','test_recovery.py','-v',cpu=True)
run('scripts.evaluate_fullbody','--checkpoint',parent,'--output','artifacts/fullbody/graph-100k-dev',
    '--only','calm','wind','shoulder-right-jab','back-shove',cpu=True)
run('human_fly.ppo','--checkpoint',parent,'--output','artifacts/recovery/fullbody-ppo-smoke-v2',
    '--device','cuda:0','--steps','2048','--rollout','512','--batch','32','--epochs','3',
    '--learning-rate','0.000001','--save-every','1','--seconds','120','--seed','30')
run('scripts.evaluate_fullbody','--checkpoint','artifacts/recovery/fullbody-ppo-smoke-v2/checkpoint-0002048.pt',
    '--output','artifacts/fullbody/ppo-smoke-v2-dev',
    '--only','calm','wind','shoulder-right-jab','back-shove',cpu=True)
run('scripts.fullbody_action_errors','--checkpoint',parent,
    '--output','artifacts/imitation/fullbody-graph-100k/region-errors.json',cpu=True)
run('scripts.analyze_fullbody','artifacts/fullbody/graph-100k-dev',cpu=True)
run('scripts.analyze_fullbody','artifacts/fullbody/ppo-smoke-v2-dev',cpu=True)
run('scripts.ablate_upper_feedback','--output','artifacts/fullbody/teacher-upper-replay',cpu=True)
run('human_fly.dagger','--checkpoint',parent,'--body','full','--seeds',*map(str,range(200,232)),
    '--expert-probability','.8','--max-steps','400','--cycles','10','--cycle-frame','1',
    '--disturbances','configs/fullbody-training.json',
    '--output','artifacts/imitation/fullbody-queries-round1',cpu=True)
