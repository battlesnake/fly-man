"""Start only the independently qualified, prospectively declared lambda=1 run."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    qualification=json.loads(Path('artifacts/verification/prefix-long-credit-ppo-20261103/report.json').read_text())
    assert qualification['passed'] and qualification['gae_lambda']==1.
    assert sum(r['decisions'] for r in qualification['actual_discounted_target_checks'])==768
    assert json.loads(Path('artifacts/verification/recovery-credit-20261103/review-complete.json').read_text())['completed']
    root=Path('artifacts/recovery/prefix-long-credit-20261103')
    root.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,'-u','-B','-m','human_fly.vector_ppo','--native-physics','--stability-readout','--readout-warmstart',
        '--recovery-prefix-bank','artifacts/verification/recovery-prefixes-20261103','--long-credit','--early-collapse',
        '--invalid-dynamics','terminal','--max-invalid-episodes','3',
        '--exploration-covariance','artifacts/verification/command-exploration-20261102/covariance.pt',
        '--worlds','4','--native-workers','2','--rollout','1024','--batch','128','--epochs','3','--warmup','2',
        '--horizon','16','--seed','2711','--seconds','5100','--steps','262144','--output',str(root/'training')]
    with (root/'training-console.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    result=json.loads((root/'training/result.json').read_text());print(json.dumps(result),flush=True)
    if result['completed_endpoint']:
        (root/'ready-for-review.json').write_text(json.dumps({'ready':True,'checkpoint_sha256':result['checkpoint_sha256'],
            'scope':'Training endpoint only. Shared native and conditional endurance gates still required.'},indent=2)+'\n')


if __name__=='__main__':main()
