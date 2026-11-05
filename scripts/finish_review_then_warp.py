"""Sequential CPU review and bounded WSL-driver physics probe."""
from pathlib import Path
import subprocess
import sys

root=Path('artifacts/verification/final-review-physics-20261102')
root.mkdir(parents=True,exist_ok=False)
stages=[('review',['--overnight','--verify-cpu','--seconds','300'],
    [sys.executable,'-u','-B','-m','scripts.finish_supervised_balance_review']),
    ('physics',['--gpu','--seconds','900'],
    ['env','LD_LIBRARY_PATH=/usr/lib/wsl/lib',sys.executable,'-u','-B','-m','scripts.benchmark_mjwarp'])]
for name,flags,command in stages:
    print(name,flush=True)
    with (root/(name+'.log')).open('x') as log:
        subprocess.run([sys.executable,'-u','-B','-m','human_fly.runtime',*flags,'--',*command],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
