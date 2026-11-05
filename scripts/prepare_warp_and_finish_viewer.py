"""Bounded serial continuation after the physical gates completed."""
import subprocess
import sys
from pathlib import Path

root = Path('artifacts/verification/review-repair-warp-20261102')
root.mkdir(parents=True, exist_ok=False)
for module in ('finish_recovery_review_20261102', 'prepare_mjwarp_fixture', 'prepare_mjwarp_memory'):
    print(module, flush=True)
    with (root/(module+'.log')).open('x') as log:
        subprocess.run([sys.executable, '-u', '-B', '-m', 'scripts.'+module],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
