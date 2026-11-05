"""Serial CPU prerequisites and the bounded GPU pacing check inside AIRA."""
import subprocess
import sys
from pathlib import Path

root=Path('artifacts/verification/warp-daytime-preparation-v2-20261102')
root.mkdir(parents=True,exist_ok=False)
commands=[
 ('tests',['python','-B','-m','human_fly.runtime','--verify-cpu','--seconds','90','--',
           '.venv/bin/python','-B','-m','unittest','discover','-s','tests','-v']),
 ('bank',['python','-B','-m','human_fly.runtime','--verify-cpu','--seconds','300','--',
          '.venv/bin/python','-u','-B','-m','scripts.prepare_warp_batch','--output','artifacts/verification/warp-batch-bank-v2-20261102']),
 ('pacing',['python','-B','-m','human_fly.runtime','--gpu-daytime','--seconds','180','--',
            'env','LD_LIBRARY_PATH=/usr/lib/wsl/lib','.venv/bin/python','-u','-B','-m','scripts.check_paced_warp',
            '--output','artifacts/verification/warp-daytime-pacing-20261102'])]
for name,command in commands:
    print(name,flush=True)
    with (root/(name+'.log')).open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
