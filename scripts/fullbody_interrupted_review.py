"""Verify numerical-failure handling and evaluate the interrupted RL candidate."""
import subprocess
import sys


def run(module,*args):
    subprocess.run([sys.executable,'-u','-B','-m',module,*args],check=True)


run('unittest','discover','-s','tests','-v')
run('scripts.diagnose_fullbody_instability')
checkpoint='artifacts/recovery/fullbody-round2-ppo-100k/checkpoint-0040960.pt'
run('scripts.evaluate_fullbody','--checkpoint',checkpoint,
    '--output','artifacts/fullbody/round2-ppo-40960-dev',
    '--seeds',*map(str,range(100,110)),
    '--only','calm','wind','shoulder-right-jab','back-shove')
run('scripts.evaluate_fullbody','--checkpoint',checkpoint,
    '--output','artifacts/fullbody/round2-ppo-40960-gentle-dev',
    '--scenarios','configs/fullbody-gentle-diagnostics.json')
run('scripts.analyze_fullbody','artifacts/fullbody/round2-ppo-40960-dev')
run('scripts.analyze_fullbody','artifacts/fullbody/round2-ppo-40960-gentle-dev')
