"""Resume only a normal deadline in a declared prefix experiment, at its fixed endpoint."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from human_fly.stage0 import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=5100.);a=p.parse_args()
    assert 120<=a.seconds<=5100
    root=a.training.parent;assert root==a.output.parent
    assert root.parent==Path('artifacts/recovery') and root.name in ('prefix-coordinate-20261104','prefix-wide-batch-20261104','prefix-coordinate-temporal-20261104')
    retained=json.loads(Path('configs/retained-controller.json').read_text())
    assert str(root) not in retained['rejected_branches']
    assert not (root/'pipeline-complete.json').exists() and not (a.training/'failure.json').exists()
    result=json.loads((a.training/'result.json').read_text())
    assert not result['completed_endpoint'] and 0<result['steps']<262144
    assert result['frozen_parameters_exact'] and result['checkpoint_reload_actions_exact']
    checkpoint=Path(result['checkpoint']);assert sha256(checkpoint)==result['checkpoint_sha256']
    for source in (a.training/'source').glob('*.py'):
        current=Path('human_fly')/source.name
        if current.exists():assert sha256(source)==sha256(current),source.name
    c=json.loads((a.training/'manifest.json').read_text())['configuration']
    temporal=root.name=='prefix-coordinate-temporal-20261104'
    coordinate=temporal or root.name=='prefix-coordinate-20261104'
    if temporal:assert c['temporal_rho']==.9 and c['critic_dim']==3647 and c['raw_action_dim']==8
    assert c['actor_balance_version']==('graph-coordinate-readout-v1' if coordinate else 'graph-stability-readout-v1')
    assert c['actor_batch']==512 and c['batch']==128 and c['lambda']==1.
    assert c['physics_backend']=='native-float64-cpu-v1' and c['action_prior']=='soft-per-command-v1'
    command=[sys.executable,'-u','-B','-m','human_fly.vector_ppo','--native-physics',
        '--coordinate-readout' if coordinate else '--stability-readout','--readout-warmstart',
        '--recovery-prefix-bank','artifacts/verification/recovery-prefixes-20261103','--long-credit','--wide-actor-batch',
        '--early-collapse','--invalid-dynamics','terminal','--max-invalid-episodes','3',
        '--coordination-basis' if coordinate else '--exploration-covariance',
        'artifacts/verification/command-exploration-20261102/covariance.pt',
        '--worlds','4','--native-workers','2','--rollout','1024','--batch','128','--epochs','3','--warmup','2',
        '--horizon','16','--seed','2711','--steps','262144','--seconds',str(a.seconds),
        '--resume',str(checkpoint),'--output',str(a.output)]
    if temporal:command+=['--temporal-rho','.9']
    with a.output.with_suffix('.log').open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    print((a.output/'result.json').read_text(),flush=True)


if __name__=='__main__':main()
