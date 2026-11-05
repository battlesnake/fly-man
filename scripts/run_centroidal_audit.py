"""Bounded CPU tests and recorded-state biomechanics inspection; no policy training."""
from pathlib import Path
import subprocess
import sys

output=Path('artifacts/verification/centroidal-audit-20261101')
output.mkdir(parents=True,exist_ok=False)
for name,command in [
    ('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_centroidal.py','-v']),
    ('inspection',[sys.executable,'-u','-B','-m','scripts.analyze_centroidal',
                   '--output','artifacts/biomechanics/centroidal-20261101']),
]:
    with (output/f'{name}.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(name+' completed',flush=True)
