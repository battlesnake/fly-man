"""Start the fresh qualified eight-coordinate endpoint, never a rejected actor."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from human_fly.stage0 import sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=5100.)
    parser.add_argument('--fresh-restart-after-supervision',action='store_true')
    args=parser.parse_args();assert 120<=args.seconds<=5100
    prior=Path('artifacts/recovery/prefix-wide-batch-20261104')
    assert json.loads((prior/'pipeline-complete.json').read_text())['completed']
    assert not json.loads((prior/'stability-admission.json').read_text())['admitted']
    qualification=json.loads(Path('artifacts/verification/prefix-coordinate-ppo-20261104/report.json').read_text())
    assert qualification['passed'] and qualification['native_only'] and qualification['raw_likelihood_and_transform_verified']
    assert qualification['actual_optimized_decisions']==4096 and qualification['raw_action_dim']==8
    assert qualification['actor_batch']==512 and qualification['critic_batch']==128 and qualification['gae_lambda']==1.
    actor=json.loads(Path('artifacts/verification/coordinate-actor-20261104/report.json').read_text())
    assert actor['passed'] and sha256(Path(actor['initializer']))==actor['initializer_sha256']
    root=Path('artifacts/recovery/prefix-coordinate-20261104')
    if args.fresh_restart_after_supervision:
        audit=json.loads((root/'interruption-review.json').read_text())
        assert audit['restart_from_initializer_only'] and audit['partial_actor_unselectable'] and audit['relocation_hashes_exact']
        assert json.loads(Path('artifacts/verification/selective-runtime-20261104/report.json').read_text())['passed']
        assert json.loads(Path('artifacts/verification/selective-cuda-20261104/report.json').read_text())['passed']
        assert audit['fresh_initializer_sha256']==actor['initializer_sha256']
        training=root/'training-restart-1';console=root/'training-restart-1-console.log'
        assert not training.exists()
    else:
        root.mkdir(parents=True,exist_ok=False);training=root/'training';console=root/'training-console.log'
    command=[sys.executable,'-u','-B','-m','human_fly.vector_ppo','--native-physics','--coordinate-readout','--readout-warmstart',
        '--recovery-prefix-bank','artifacts/verification/recovery-prefixes-20261103','--long-credit','--wide-actor-batch',
        '--early-collapse','--invalid-dynamics','terminal','--max-invalid-episodes','3',
        '--coordination-basis','artifacts/verification/command-exploration-20261102/covariance.pt',
        '--worlds','4','--native-workers','2','--rollout','1024','--batch','128','--epochs','3','--warmup','2',
        '--horizon','16','--seed','2711','--steps','262144','--seconds',str(args.seconds),'--output',str(training)]
    with console.open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    result=json.loads((training/'result.json').read_text());print(json.dumps(result),flush=True)
    if result['completed_endpoint']:
        (root/'ready-for-review.json').write_text(json.dumps({'ready':True,'checkpoint_sha256':result['checkpoint_sha256'],
            'scope':'Training endpoint only; shared physical and conditional endurance gates still required.'},indent=2)+'\n')


if __name__=='__main__':main()
