"""Native identity and actual optimizer continuation before readout learning."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    root=Path('artifacts/verification/impact-readout-prerequisites-20261102')
    root.mkdir(parents=True,exist_ok=False)
    previous=json.loads(Path('artifacts/recovery/impact-terminal-20261102/impact-review.json').read_text())
    assert not previous['qualified'] and not previous['gates']['strong_recovery_improved']
    def run(name,command):
        print(name,flush=True)
        with (root/(name+'.log')).open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    run('native',[sys.executable,'-u','-B','-m','scripts.prepare_impact_actor','--readout'])
    run('optimizer',[sys.executable,'-u','-B','-m','scripts.check_impact_supervised','--readout',
        '--output','artifacts/verification/impact-readout-supervised-20261102'])
    checks={name:json.loads(Path(path).read_text()) for name,path in (
        ('native','artifacts/verification/impact-readout-actor-20261102/report.json'),
        ('optimizer','artifacts/verification/impact-readout-supervised-20261102/report.json'))}
    assert all(report['passed'] for report in checks.values())
    (root/'report.json').write_text(json.dumps({'passed':True,'checks':checks,
        'scope':'Engineering qualification only. No selected learned endpoint or physical improvement.'},indent=2)+'\n')


if __name__=='__main__':main()
