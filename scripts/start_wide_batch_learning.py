"""Start the fresh, qualified larger-actor-batch endpoint; never a rejected actor."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds',type=float,default=5100.)
    args=p.parse_args()
    assert 120<=args.seconds<=5100
    prior=Path('artifacts/recovery/prefix-long-credit-20261103')
    assert json.loads((prior/'pipeline-complete.json').read_text())['completed']
    assert not json.loads((prior/'stability-admission.json').read_text())['admitted']
    qualification=json.loads(Path('artifacts/verification/prefix-wide-batch-ppo-20261104/report.json').read_text())
    assert qualification['passed'] and qualification['gae_lambda']==1.
    assert qualification['actor_batch']==512 and qualification['critic_batch']==128
    assert qualification['actual_batch_accounting_verified']
    assert sum(r['decisions'] for r in qualification['actual_discounted_target_checks'])==4096
    root=Path('artifacts/recovery/prefix-wide-batch-20261104')
    root.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,'-u','-B','-m','human_fly.vector_ppo','--native-physics','--stability-readout','--readout-warmstart',
        '--recovery-prefix-bank','artifacts/verification/recovery-prefixes-20261103','--long-credit','--wide-actor-batch','--early-collapse',
        '--invalid-dynamics','terminal','--max-invalid-episodes','3',
        '--exploration-covariance','artifacts/verification/command-exploration-20261102/covariance.pt',
        '--worlds','4','--native-workers','2','--rollout','1024','--batch','128','--epochs','3','--warmup','2',
        '--horizon','16','--seed','2711','--seconds',str(args.seconds),'--steps','262144','--output',str(root/'training')]
    with (root/'training-console.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    result=json.loads((root/'training/result.json').read_text());print(json.dumps(result),flush=True)
    if result['completed_endpoint']:
        (root/'ready-for-review.json').write_text(json.dumps({'ready':True,'checkpoint_sha256':result['checkpoint_sha256'],
            'scope':'Training endpoint only. Shared native and conditional endurance gates still required.'},indent=2)+'\n')


if __name__=='__main__':main()
