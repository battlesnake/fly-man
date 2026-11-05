"""Review a completed fixed PPO endpoint, then inspect the preserved good fit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',type=Path,required=True);args=parser.parse_args()
    root=Path('artifacts/recovery/impact-terminal-20261102')
    result=json.loads((args.training/'result.json').read_text())
    assert result['completed_endpoint'] and result['steps']==131072
    assert result['collector_counters']['numerical_terminals']<=3
    def run(name,command):
        print(name,flush=True)
        with (root/(name+'.log')).open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    run('physical-review',[sys.executable,'-u','-B','-m','scripts.finish_vector_pilot',
        '--impact','--steps','131072','--pilot',str(root),'--training',str(args.training)])
    preparation_error=None
    try:run('exploration-preparation',[sys.executable,'-u','-B','-m','scripts.prepare_command_exploration'])
    except subprocess.CalledProcessError as error:
        preparation_error=repr(error)
        (root/'exploration-preparation-failure.json').write_text(json.dumps({'error':preparation_error,
            'scope':'Independent optional preparation failed; do not use its covariance for learning. Native review and selected mechanics continue.'},indent=2)+'\n')
    run('viewer-build',['npm','run','build','--prefix','web/viewer'])
    run('comparison-replays',[sys.executable,'-u','-B','-m','scripts.build_recovery_review',
        '--pilots','artifacts/recovery/impact-supervised-20261102',str(root),
        '--labels','Qualified force-cued teacher fit','Force-cued PPO','--candidate-first',
        '--output','artifacts/three-viewer-impact-comparison-20261102',
        '--review','artifacts/impact-comparison-review-20261102/index.html'])
    run('selected-mechanics',[sys.executable,'-u','-B','-m','scripts.inspect_impact_recovery'])
    run('mechanics-replays',[sys.executable,'-u','-B','-m','scripts.build_impact_mechanics_viewer'])
    (root/'inspection-complete.json').write_text(json.dumps({'completed':True,'optional_exploration_preparation_error':preparation_error,
        'scope':'Declared PPO review, offline exploration checks and selected supervised-candidate mechanics. No automatic promotion.'},indent=2)+'\n')


if __name__=='__main__':main()
