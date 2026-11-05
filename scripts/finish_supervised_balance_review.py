"""Rebuild UI labels and inspect the completed, rejected sensory-fit endpoint."""
import json
from pathlib import Path
import subprocess
import sys

root=Path('artifacts/verification/supervised-balance-review-20261102')
root.mkdir(parents=True,exist_ok=False)


def run(name,command,cwd=None):
    with (root/(name+'.log')).open('x') as log:
        subprocess.run(command,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,check=True)


run('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'])
run('viewer-build',['npm','run','build'],'web/viewer')
run('viewer',[sys.executable,'-u','-B','-m','scripts.build_recovery_review',
    '--pilots','artifacts/recovery/supervised-balance-20261102','--labels','Supervised balance input',
    '--output','artifacts/three-viewer-supervised-balance-20261102',
    '--review','artifacts/supervised-balance-review-20261102/index.html'])
review=Path('artifacts/recovery-review-20261102/index.html')
text=review.read_text()
assert 'supervised-balance-review-20261102' not in text
section='''<h2>Additional frozen-gait fit</h2><p>The supervised balance-input endpoint improved tiny-sequence survival from 4/6 to 5/6, but reduced calm survival from 5/6 to 4/6. It is rejected; the retained controller is unchanged. <a href="../supervised-balance-review-20261102/index.html">See all twelve outcomes and selected matched replays</a>. Old gait parameters stayed fixed, but the added response still altered physical calm behavior.</p>'''
review.write_text(text.replace('</body>',section+'</body>') if '</body>' in text else text.replace('</html>',section+'</html>'))
(root/'result.json').write_text(json.dumps({'passed':True,'review':str(review),'retained_unchanged':True},indent=2)+'\n')
