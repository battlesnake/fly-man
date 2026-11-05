"""Bounded 50k-step recovery pilot and matched physical development checks."""
import os
import subprocess
import sys


def run(module, *args, cpu=False):
    env = dict(os.environ)
    python = sys.executable
    if cpu:
        env.update(HUMAN_FLY_DEVICE='cpu', CUDA_VISIBLE_DEVICES='')
        python = '.venv/bin/python'
    subprocess.run([python, '-u', '-B', '-m', module, *args], check=True, env=env)


run('unittest', 'discover', '-s', 'tests', '-v', cpu=True)
run('human_fly.ppo',
    '--checkpoint', 'artifacts/imitation/fullbody-grouped-150k/checkpoint-150000.pt',
    '--output', 'artifacts/recovery/fullbody-grouped-ppo-50k',
    '--device', 'cuda:0', '--steps', '50000', '--rollout', '512', '--batch', '32',
    '--learning-rate', '.000001', '--horizon', '10', '--seconds', '900',
    '--save-every', '10', '--seed', '31')
run('scripts.evaluate_fullbody',
    '--checkpoint', 'artifacts/recovery/fullbody-grouped-ppo-50k/checkpoint-0050000.pt',
    '--output', 'artifacts/fullbody/grouped-ppo-50k-dev',
    '--only', 'calm', 'wind', 'shoulder-right-jab', 'back-shove', cpu=True)
for checkpoint, name in (
    ('artifacts/imitation/fullbody-grouped-150k/checkpoint-150000.pt', 'grouped-initial'),
    ('artifacts/recovery/fullbody-grouped-ppo-50k/checkpoint-0050000.pt', 'grouped-ppo-50k'),
):
    output = 'artifacts/fullbody/' + name + '-gentle-dev'
    run('scripts.evaluate_fullbody', '--checkpoint', checkpoint, '--output', output,
        '--scenarios', 'configs/fullbody-gentle-diagnostics.json', cpu=True)
    run('scripts.analyze_fullbody', output, cpu=True)
