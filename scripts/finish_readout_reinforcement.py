"""Review the declared 262k readout continuation against both earlier controllers."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',type=Path,required=True);args=parser.parse_args()
    root=args.training.parent
    assert root.name in ('readout-correlated-20261102','readout-collapse-20261102')
    suffix='readout-collapse-20261102' if root.name.startswith('readout-collapse') else 'readout-rl-20261102'
    result=json.loads((args.training/'result.json').read_text())
    assert result['completed_endpoint'] and result['steps']==262144
    assert result['collector_counters']['numerical_terminals']<=3
    def run(name,command):
        print(name,flush=True)
        with (root/(name+'.log')).open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    run('physical-review',[sys.executable,'-u','-B','-m','scripts.finish_vector_pilot',
        '--impact','--steps','262144','--pilot',str(root),'--training',str(args.training)])
    if (root/'review.json').exists():
        run('initializer-review',[sys.executable,'-u','-B','-m','scripts.review_readout_continuation','--pilot',str(root)])
    else:
        (root/'initializer-review.json').write_text(json.dumps({'qualified':False,'available':False,
            'checkpoint_sha256':result['checkpoint_sha256'],
            'reason':'The initial native gate failed; no fifty-trial comparison or additional RL recovery gain is claimed.'},indent=2)+'\n')
    run('viewer-build',['npm','run','build','--prefix','web/viewer'])
    run('learning-replays',[sys.executable,'-u','-B','-m','scripts.build_recovery_review',
        '--pilots','artifacts/recovery/impact-readout-supervised-20261102',str(root),
        '--labels','Qualified supervised readout','Readout RL with coordinated exploration','--candidate-first',
        '--initializer-review',str(root/'initializer-review.json'),
        '--output','artifacts/three-viewer-'+suffix,
        '--review','artifacts/'+suffix.replace('-20261102','-review-20261102')+'/index.html'])
    (root/'pipeline-complete.json').write_text(json.dumps({'completed':True,
        'scope':'Declared endpoint review against original 300k and supervised initializer. No final tests or automatic promotion.'},indent=2)+'\n')


if __name__=='__main__':main()
