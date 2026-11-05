"""Bounded CPU-only mechanics, regression tests and inspectable batch replays."""
from pathlib import Path
import subprocess
import sys

root=Path('artifacts/verification/warp-batch-review-v2-20261102')
root.mkdir(parents=True,exist_ok=False)
for name,command,cwd in (
    ('final-states',[sys.executable,'-u','-B','-m','scripts.audit_warp_mechanics','--output','artifacts/verification/warp-batch-mechanics-v2-20261102'],None),
    ('mechanics',[sys.executable,'-u','-B','-m','scripts.analyze_warp_batch'],None),
    ('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],None),
    ('build',['npm','run','build'],'web/viewer'),
    ('viewer',[sys.executable,'-u','-B','-m','scripts.build_warp_batch_review'],None)):
    print(name,flush=True)
    with (root/(name+'.log')).open('x') as log:
        subprocess.run(command,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,check=True)
