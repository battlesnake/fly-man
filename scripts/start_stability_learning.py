"""Qualify the new branch, then start its declared bounded native endpoint."""
import json
from pathlib import Path
import subprocess
import sys
from human_fly.stage0 import sha256


def main():
    for module in ('scripts.prepare_stability_actor','scripts.qualify_stability_ppo'):
        print(json.dumps({'stage':module}),flush=True)
        extra=['--resume'] if module=='scripts.prepare_stability_actor' and Path('artifacts/verification/stability-actor-20261103/fixture-failure.json').exists() else []
        subprocess.run([sys.executable,'-u','-B','-m',module,*extra],check=True)
    checks={}
    for name in ('native-collector','native-ppo','stability-actor','stability-ppo'):
        path=Path(f'artifacts/verification/{name}-20261103/report.json')
        assert json.loads(path.read_text())['passed']
        checks[str(path)]=sha256(path)
    root=Path('artifacts/recovery/native-stability-20261103');root.mkdir(parents=True,exist_ok=False)
    (root/'prerequisites.json').write_text(json.dumps({'passed':True,'checks':checks,
        'spec_sha256':sha256(Path('ops/native-stability-learning-20261103.md')),
        'scope':'All actor/collector/optimizer checks passed before the fixed learning endpoint.'},indent=2)+'\n')
    command=[sys.executable,'-u','-B','-m','human_fly.vector_ppo',
        '--native-physics','--stability-readout','--readout-warmstart','--early-collapse','--invalid-dynamics','terminal',
        '--exploration-covariance','artifacts/verification/command-exploration-20261102/covariance.pt',
        '--worlds','4','--rollout','1024','--batch','128','--epochs','3','--warmup','2',
        '--horizon','16','--seed','2711','--seconds','2100','--steps','262144','--output',str(root/'training')]
    print(json.dumps({'stage':'declared-native-learning','command':command}),flush=True)
    with (root/'training.log').open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    print((root/'training/result.json').read_text(),flush=True)


if __name__=='__main__':main()
