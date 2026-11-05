"""Serial physical gates, selected mechanics and inspectable review artifacts."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from human_fly.runtime import ZONE


root=Path('artifacts/verification/night-review-20261102')
root.mkdir(parents=True,exist_ok=False)


def run(name,command):
    print(json.dumps({'stage':name,'time':datetime.now(ZONE).isoformat()}),flush=True)
    with (root/f'{name}.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)


run('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'])
run('physical-pilot',[sys.executable,'-u','-B','-m','scripts.finish_correction_pilot'])
pilot=Path('artifacts/recovery/early-correction-imitation-20261102')
review=pilot/'review.json'
qualified=review.exists() and json.loads(review.read_text())['development_candidate_qualified']
if qualified:
    run('candidate-probes',[sys.executable,'-u','-B','-m','scripts.probe_screened_candidate',
        '--pilot',str(pilot),'--output',str(pilot/'diagnostics')])
run('correction-mechanics',[sys.executable,'-u','-B','-m','scripts.probe_correction_mechanics'])
run('viewer',[sys.executable,'-u','-B','-m','scripts.build_recovery_review',
    '--pilots','artifacts/recovery/balance-actor-ppo-20261102',str(pilot),
    '--labels','Balance-input PPO','Correction-window 308k',
    '--corrections','artifacts/fullbody/early-correction-20261102',
    '--mechanics','artifacts/biomechanics/correction-mechanics-20261102',
    '--output','artifacts/three-viewer-recovery-20261102',
    '--review','artifacts/recovery-review-20261102/index.html'])
print(json.dumps({'finished':datetime.now(ZONE).isoformat(),'candidate_development_qualified':qualified,
    'scope':'Verified physical development and teacher diagnostics; retained manifest unchanged; no final-test exposure.'}),flush=True)
