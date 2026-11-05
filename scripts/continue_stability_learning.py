"""Resume a normally bounded segment at the same declared native endpoint."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from human_fly.stage0 import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=1800.);args=p.parse_args()
    root=args.training.parent
    assert root==args.output.parent and root in (Path('artifacts/recovery/native-stability-20261103'),Path('artifacts/recovery/temporal-stability-20261103'))
    retained=json.loads(Path('configs/retained-controller.json').read_text())
    if str(root) in retained['rejected_branches']:raise ValueError('Refuse continuation of a rejected experiment')
    if (args.training/'failure.json').exists():raise ValueError('Refuse a failed/incomplete candidate; only normal time-bounded segments resume')
    result=json.loads((args.training/'result.json').read_text())
    assert not result['completed_endpoint'] and 0<result['steps']<262144
    assert result['frozen_parameters_exact'] and result['checkpoint_reload_actions_exact']
    assert result['resume_optimizer_and_rng_exact'] in (None,True)
    checkpoint=Path(result['checkpoint']);assert sha256(checkpoint)==result['checkpoint_sha256']
    config=json.loads((args.training/'manifest.json').read_text())['configuration']
    assert config['actor_balance_version']=='graph-stability-readout-v1'
    assert config['physics_backend']=='native-float64-cpu-v1' and config['action_prior']=='soft-per-command-v1'
    temporal=root.name=='temporal-stability-20261103'
    assert config.get('temporal_rho')==(.9 if temporal else None)
    command=[sys.executable,'-u','-B','-m','human_fly.vector_ppo',
        '--native-physics','--stability-readout','--readout-warmstart','--early-collapse','--invalid-dynamics','terminal',
        '--exploration-covariance','artifacts/verification/command-exploration-20261102/covariance.pt',
        '--worlds','4','--rollout','1024','--batch','128','--epochs','3','--warmup','2',
        '--horizon','16','--seed','2711','--seconds',str(args.seconds),'--steps','262144',
        '--resume',str(checkpoint),'--output',str(args.output)]
    if temporal:command+=['--temporal-rho','.9']
    print(json.dumps({'stage':'same-endpoint-native-resume','from_steps':result['steps'],'command':command}),flush=True)
    with args.output.with_suffix('.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    print((args.output/'result.json').read_text(),flush=True)


if __name__=='__main__':main()
