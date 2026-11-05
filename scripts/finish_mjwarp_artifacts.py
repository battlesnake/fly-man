"""CPU-only plots, pose-only viewer integration, and regression checks."""
from pathlib import Path
import subprocess
import sys

root=Path('artifacts/verification/mjwarp-review-20261102')
root.mkdir(parents=True,exist_ok=False)
for name,command,cwd in (
    ('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],None),
    ('build',['npm','run','build'],'web/viewer'),
    ('plots',[sys.executable,'-u','-B','-m','scripts.plot_mjwarp_comparison'],None),
    ('viewer',[sys.executable,'-u','-B','-m','scripts.build_mjwarp_review'],None)):
    print(name,flush=True)
    with (root/(name+'.log')).open('x') as log:
        subprocess.run(command,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,check=True)
