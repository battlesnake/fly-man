"""Audit and physically screen only the declared 308k correction endpoint."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


root = Path('artifacts/recovery/early-correction-imitation-20261102')
training = root/'training-cpu-resume'
result = json.loads((training/'result.json').read_text())
assert result['steps'] == 308000
checkpoint = training/result['checkpoint']
data = json.loads(Path('artifacts/imitation/early-correction-20261102-data/manifest.json').read_text())
shutil.copy2(__file__, root/Path(__file__).name)


def run(name, command):
    print(name, flush=True)
    with (root/f'{name}.log').open('x') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


run('endpoint-drift', [sys.executable, '-B', '-m', 'scripts.audit_behavior_drift', data['parent_checkpoint'],
    data['behavior_archive'], str(checkpoint), str(root/'endpoint-drift.json')])
run('physical-screen', [sys.executable, '-u', '-B', '-m', 'scripts.screen_retained_candidate',
    '--checkpoint', str(checkpoint), '--pilot', str(root)])
screen = json.loads((root/'report.json').read_text())
if screen['screening_passed']:
    run('expanded-development', [sys.executable, '-u', '-B', '-m', 'scripts.expand_retained_development', '--pilot', str(root)])
    run('expanded-review', [sys.executable, '-u', '-B', '-m', 'scripts.review_retained_development',
        '--pilot', str(root), '--label', 'Correction-window 308k'])
print(json.dumps({'screening_passed': screen['screening_passed'], 'expanded_review_exists': (root/'review.json').exists(),
    'retained_unchanged': True, 'scope': 'Fixed endpoint physical comparison; no final test or automatic promotion.'}), flush=True)
