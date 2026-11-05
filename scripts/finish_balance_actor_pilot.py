"""Verify and screen only the predeclared 65,536-decision sensory PPO endpoint."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


root = Path('artifacts/recovery/balance-actor-ppo-20261102')
result = json.loads((root/'training/result.json').read_text())
assert result['steps'] == 65536 and result['updates'] == 64 and not result['stopped_early']
assert not (root/'training/failure.json').exists()
checkpoint = Path(result['checkpoint'])
shutil.copy2(__file__, root/Path(__file__).name)


def run(name, command):
    print(name, flush=True)
    with (root/f'{name}.log').open('x') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


run('post-training-tests', [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'])
run('endpoint-preservation', [sys.executable, '-B', '-m', 'scripts.verify_balance_actor_archive',
    'artifacts/verification/balance-actor-20261102/native/initializer.pt',
    'artifacts/fullbody/balance-actor-behavior-20261102/behavior-anchor.npz',
    str(root/'endpoint-preservation.json'), str(checkpoint)])
run('physical-screen', [sys.executable, '-u', '-B', '-m', 'scripts.screen_retained_candidate',
    '--checkpoint', str(checkpoint), '--pilot', str(root)])
screen = json.loads((root/'report.json').read_text())
if screen['screening_passed']:
    run('expanded-development', [sys.executable, '-u', '-B', '-m', 'scripts.expand_retained_development', '--pilot', str(root)])
    run('expanded-review', [sys.executable, '-u', '-B', '-m', 'scripts.review_retained_development',
        '--pilot', str(root), '--label', 'Balance-input PPO'])
print(json.dumps({'screening_passed': screen['screening_passed'], 'expanded_review_exists': (root/'review.json').exists(),
    'retained_unchanged': True, 'scope': 'Complete fixed endpoint comparison; no final test or automatic promotion.'}), flush=True)
