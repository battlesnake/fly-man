"""Start only the fixed, newly qualified conditional coordinate endpoint."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from human_fly.stage0 import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds',type=float,default=5100.)
    a=p.parse_args();assert 120<=a.seconds<=5100
    prior=Path('artifacts/recovery/prefix-coordinate-20261104')
    assert json.loads((prior/'pipeline-complete.json').read_text())['completed']
    assert not json.loads((prior/'stability-admission.json').read_text())['admitted']
    retained=json.loads(Path('configs/retained-controller.json').read_text())
    assert str(prior) in retained['rejected_branches']
    assert sha256(Path(retained['checkpoint']))==retained['checkpoint_sha256']
    readout=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    assert sha256(Path(readout['checkpoint']))==readout['checkpoint_sha256']
    probe=json.loads(Path('artifacts/verification/coordinate-temporal-exploration-20261104/report.json').read_text())
    assert probe['engineering_passed'] and probe['frozen_weights_exact']
    qualified=Path('artifacts/verification/prefix-coordinate-temporal-ppo-20261104')
    report=json.loads((qualified/'report.json').read_text())
    for key in ('passed','native_only','raw_likelihood_and_transform_verified',
                'history_and_bootstrap_inputs_verified','shuffled_current_and_previous_means_verified'):
        assert report[key],key
    assert report['actual_optimized_decisions']==4096 and report['raw_action_dim']==8
    assert report['actor_batch']==512 and report['critic_batch']==128 and report['gae_lambda']==1.
    assert report['temporal_rho']==.9 and report['critic_dim']==3647
    for source in (qualified/'resumed/source').glob('*.py'):
        current=Path('human_fly')/source.name
        assert current.is_file() and sha256(current)==sha256(source),source.name
    actor=json.loads(Path('artifacts/verification/coordinate-actor-20261104/report.json').read_text())
    assert actor['passed'] and sha256(Path(actor['initializer']))==actor['initializer_sha256']
    assert actor['initializer_sha256']=='c8c81fc25867a315d82fef21901643d1932c782ecf78c3663301208acf96afd2'
    root=Path('artifacts/recovery/prefix-coordinate-temporal-20261104')
    root.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,'-u','-B','-m','human_fly.vector_ppo','--native-physics','--coordinate-readout','--readout-warmstart',
        '--recovery-prefix-bank','artifacts/verification/recovery-prefixes-20261103','--long-credit','--wide-actor-batch',
        '--early-collapse','--invalid-dynamics','terminal','--max-invalid-episodes','3',
        '--coordination-basis','artifacts/verification/command-exploration-20261102/covariance.pt','--temporal-rho','.9',
        '--worlds','4','--native-workers','2','--rollout','1024','--batch','128','--epochs','3','--warmup','2',
        '--horizon','16','--seed','2711','--steps','262144','--seconds',str(a.seconds),'--output',str(root/'training')]
    (root/'launch.json').write_text(json.dumps({'command':command,'qualification_sha256':sha256(qualified/'report.json'),
        'frozen_probe_sha256':sha256(Path('artifacts/verification/coordinate-temporal-exploration-20261104/report.json')),
        'initializer_sha256':actor['initializer_sha256'],'resume':None},indent=2)+'\n')
    with (root/'training-console.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    result=json.loads((root/'training/result.json').read_text());print(json.dumps(result),flush=True)
    if result['completed_endpoint']:
        (root/'ready-for-review.json').write_text(json.dumps({'ready':True,'checkpoint_sha256':result['checkpoint_sha256'],
            'scope':'Endpoint only; all physical and conditional endurance gates remain mandatory.'},indent=2)+'\n')


if __name__=='__main__':main()
