"""Compare three full-body initializations on the same new teacher-query data."""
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


run('unittest','discover','-s','tests','-v',cpu=True)
parent = 'artifacts/imitation/fullbody-graph-100k/checkpoint-100000.pt'
run('scripts.group_fullbody_policy','--checkpoint',parent,
    '--output','artifacts/imitation/fullbody-grouped-initialization',cpu=True)
for name,checkpoint,extra in (
    ('fullbody-dagger-150k',parent,[]),
    ('fullbody-balanced-150k',parent,['--leg-loss-share','.5']),
    ('fullbody-grouped-150k','artifacts/imitation/fullbody-grouped-initialization/checkpoint-100000.pt',[]),
):
    output = 'artifacts/imitation/'+name
    run('human_fly.imitation','--kind','graph','--graph-backend','compiled','--device','cuda:0',
        '--train-data','artifacts/imitation/fullbody-teacher-train','artifacts/imitation/fullbody-queries-round1',
        '--validation-data','artifacts/imitation/fullbody-teacher-validation',
        '--resume',checkpoint,'--output',output,'--steps','150000','--batch','32',
        '--report-every','10000','--learning-rate','.0001','--seed','30',*extra)
    run('scripts.evaluate_fullbody','--checkpoint',output+'/checkpoint-150000.pt',
        '--output','artifacts/fullbody/'+name+'-dev',
        '--only','calm','wind','shoulder-right-jab','back-shove',cpu=True)
