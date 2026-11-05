"""One bounded full-body initialization refinement and a small actual PPO smoke run."""
import subprocess
import sys


def run(module,*args):
    subprocess.run([sys.executable,'-u','-B','-m',module,*args],check=True)


run('unittest','discover','-s','tests','-v')
run('scripts.validate_balance','artifacts/fullbody/teacher-diagnostics-20261030')
run('scripts.analyze_fullbody','artifacts/fullbody/teacher-diagnostics-20261030')
run('scripts.analyze_fullbody','artifacts/fullbody/graph-10k-dev')
run('scripts.fullbody_action_errors','--checkpoint','artifacts/imitation/fullbody-graph-10k/checkpoint-010000.pt',
    '--output','artifacts/imitation/fullbody-graph-10k/region-errors.json')
run('human_fly.imitation','--kind','graph','--graph-backend','compiled','--device','cuda:0',
    '--train-data','artifacts/imitation/fullbody-teacher-train',
    '--validation-data','artifacts/imitation/fullbody-teacher-validation',
    '--resume','artifacts/imitation/fullbody-graph-10k/checkpoint-010000.pt',
    '--output','artifacts/imitation/fullbody-graph-100k',
    '--steps','100000','--batch','32','--report-every','10000','--learning-rate','0.0001','--seed','30')
run('human_fly.ppo','--checkpoint','artifacts/imitation/fullbody-graph-100k/checkpoint-100000.pt',
    '--output','artifacts/recovery/fullbody-ppo-smoke','--device','cuda:0',
    '--steps','2048','--rollout','512','--batch','32','--epochs','3',
    '--learning-rate','0.000001','--save-every','1','--seconds','120','--seed','30')
