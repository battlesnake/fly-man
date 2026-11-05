"""Package the 30 October whole-body results without further learning."""
from datetime import datetime
import subprocess
import sys

from human_fly.runtime import ZONE, seconds_available


def run(module, *args):
    seconds_available(datetime.now(ZONE), 1.)
    subprocess.run([sys.executable, '-u', '-B', '-m', module, *args], check=True)


run('unittest', 'discover', '-s', 'tests', '-v')
for root in ('conservative-50k-dev', 'conservative-50k-gentle-dev',
             'grouped-round2-250k-endurance-dev'):
    run('scripts.validate_balance', f'artifacts/fullbody/{root}')
run('scripts.plot_fullbody_progress',
    '--output', 'artifacts/fullbody-progress-final-20261030',
    '--candidates', 'Teacher=teacher-diagnostics-20261030',
    'Graph 100k=graph-100k-dev', 'Grouped 150k=fullbody-grouped-150k-dev',
    'Grouped 250k=grouped-round2-250k-dev', 'PPO 41k=round2-ppo-40960-dev',
    'Conservative PPO=conservative-50k-dev')
run('scripts.build_fullbody_review',
    '--viewer', 'artifacts/three-viewer-fullbody-v2',
    '--candidates', 'artifacts/fullbody/graph-100k-dev',
    'artifacts/fullbody/grouped-round2-250k-dev',
    'artifacts/fullbody/round2-ppo-40960-dev',
    'artifacts/fullbody/conservative-50k-dev',
    '--scenarios', 'calm', 'shoulder-right-jab', 'back-shove',
    '--extra-runs', 'configs/viewer-fullbody-review-extra.json',
    '--initial-episode', 'artifacts/fullbody/grouped-round2-250k-endurance-dev/calm/seed-100',
    '--progress-plot', 'artifacts/fullbody-progress-final-20261030/survival.svg',
    '--video-episodes',
    'artifacts/fullbody/grouped-round2-250k-endurance-dev/back-shove/seed-102',
    'artifacts/fullbody/grouped-250k-upper-replay/back-shove/seed-102',
    'artifacts/fullbody/grouped-250k-arms-replay/back-shove/seed-102',
    'artifacts/fullbody/grouped-round2-250k-endurance-dev/calm/seed-100',
    'artifacts/fullbody/grouped-ppo-50k-endurance-dev/gentle-left-jab/seed-103')
subprocess.run(['node', 'scripts/check_fullbody_review.mjs'], check=True)
