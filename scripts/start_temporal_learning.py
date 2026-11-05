"""Qualify conditional PPO, then start its single declared native endpoint."""
import json
from pathlib import Path
import subprocess
import sys
from human_fly.stage0 import sha256


def main():
    probe=Path('artifacts/verification/temporal-exploration-20261103')
    assert json.loads((probe/'review-complete.json').read_text())['completed']
    evidence=json.loads((probe/'report.json').read_text())
    assert evidence['frozen_weights_exact'] and len(evidence['rows'])==24
    assert all(row['invalid'] is None and row['commands_reproduced_exactly'] for row in evidence['rows'])
    for branch in ('deterministic','independent','temporal'):
        validation=json.loads((probe/branch/'validation.json').read_text())
        assert validation['episodes']==8 and all(row['verified'] for row in validation['checks'])
    qualification=Path('artifacts/verification/temporal-ppo-20261103/report.json')
    if not qualification.exists():
        print('conditional-PPO-qualification',flush=True)
        subprocess.run([sys.executable,'-u','-B','-m','scripts.qualify_temporal_ppo'],check=True)
    assert json.loads(qualification.read_text())['passed']
    root=Path('artifacts/recovery/temporal-stability-20261103');root.mkdir(parents=True,exist_ok=False)
    paths=[qualification,probe/'report.json',probe/'review-complete.json',
        Path('artifacts/verification/stability-actor-20261103/report.json'),
        Path('artifacts/verification/command-exploration-20261102/report.json'),
        Path('ops/temporal-stability-learning-20261103.md'),Path('ops/temporal-ppo-design-20261103.md'),
        Path('human_fly/vector_ppo.py'),Path('human_fly/temporal_context.py'),Path('human_fly/autoregressive_exploration.py')]
    (root/'prerequisites.json').write_text(json.dumps({'passed':True,'checks':{str(p):sha256(p) for p in paths},
        'scope':'Conditional collection, optimizer and physical exploration evidence precede this fixed endpoint.'},indent=2)+'\n')
    command=[sys.executable,'-u','-B','-m','human_fly.vector_ppo',
        '--native-physics','--stability-readout','--readout-warmstart','--early-collapse','--invalid-dynamics','terminal',
        '--exploration-covariance','artifacts/verification/command-exploration-20261102/covariance.pt',
        '--temporal-rho','.9','--worlds','4','--rollout','1024','--batch','128','--epochs','3','--warmup','2',
        '--horizon','16','--seed','2711','--seconds','3000','--steps','262144','--output',str(root/'training')]
    print(json.dumps({'stage':'declared-temporal-learning','command':command}),flush=True)
    with (root/'training.log').open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    print((root/'training/result.json').read_text(),flush=True)


if __name__=='__main__':main()
