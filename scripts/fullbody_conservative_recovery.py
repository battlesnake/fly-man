"""Small actor updates and a stronger calm command anchor, with explicit failures."""
from datetime import datetime
import os
import subprocess
import sys
from human_fly.runtime import ZONE,seconds_available


def run(module,*args,cpu=False):
    seconds_available(datetime.now(ZONE),1.)
    env=dict(os.environ); python=sys.executable
    if cpu:
        env.update(HUMAN_FLY_DEVICE='cpu',CUDA_VISIBLE_DEVICES='')
        python='.venv/bin/python'
    subprocess.run([python,'-u','-B','-m',module,*args],check=True,env=env)


run('unittest','discover','-s','tests','-p','test_recovery.py','-v',cpu=True)
run('scripts.check_numerical_envelope',cpu=True)
run('human_fly.ppo',
    '--checkpoint','artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt',
    '--output','artifacts/recovery/fullbody-conservative-50k',
    '--device','cuda:0','--steps','50000','--rollout','512','--batch','32',
    '--learning-rate','.0000002','--anchor-weight','5','--anchor-space','commands',
    '--horizon','15','--std','.02','--seconds','900','--save-every','10','--seed','330',
    '--invalid-dynamics','terminal','--max-invalid-episodes','3','--max-generalized-speed','1000')
checkpoint='artifacts/recovery/fullbody-conservative-50k/checkpoint-0050000.pt'
run('scripts.evaluate_fullbody','--checkpoint',checkpoint,
    '--output','artifacts/fullbody/conservative-50k-dev',
    '--seeds',*map(str,range(100,110)),
    '--only','calm','wind','shoulder-right-jab','back-shove',cpu=True)
run('scripts.evaluate_fullbody','--checkpoint',checkpoint,
    '--output','artifacts/fullbody/conservative-50k-gentle-dev',
    '--scenarios','configs/fullbody-gentle-diagnostics.json',cpu=True)
run('scripts.analyze_fullbody','artifacts/fullbody/conservative-50k-dev',cpu=True)
run('scripts.analyze_fullbody','artifacts/fullbody/conservative-50k-gentle-dev',cpu=True)
