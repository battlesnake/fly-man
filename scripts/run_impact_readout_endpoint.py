"""One qualified readout fit, unchanged native gates, and matched replays."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    qualification=Path('artifacts/verification/impact-readout-prerequisites-20261102/report.json')
    assert json.loads(qualification.read_text())['passed']
    root=Path('artifacts/recovery/impact-readout-supervised-20261102')
    root.mkdir(parents=True,exist_ok=False)
    def run(name,command):
        print(name,flush=True)
        with (root/(name+'.log')).open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    run('training',[sys.executable,'-u','-B','-m','scripts.train_impact_corrections','--readout',
        '--output',str(root/'training'),'--steps','4096'])
    result=json.loads((root/'training/result.json').read_text())
    assert result['steps']==4096 and result['completed_endpoint'] and result['zero_cue_archive_actions_exact']
    run('physical-review',[sys.executable,'-u','-B','-m','scripts.finish_vector_pilot',
        '--impact','--steps','4096','--pilot',str(root)])
    run('viewer-build',['npm','run','build','--prefix','web/viewer'])
    run('learning-replays',[sys.executable,'-u','-B','-m','scripts.build_recovery_review',
        '--pilots','artifacts/recovery/impact-supervised-20261102',str(root),
        '--labels','Qualified graph-input fit','Load-gated graph-readout fit','--candidate-first',
        '--output','artifacts/three-viewer-readout-learning-20261102',
        '--review','artifacts/readout-learning-review-20261102/index.html'])
    (root/'pipeline-complete.json').write_text(json.dumps({'completed':True,
        'scope':'Fixed supervised endpoint and unchanged native development review; no automatic promotion.'},indent=2)+'\n')


if __name__=='__main__':main()
