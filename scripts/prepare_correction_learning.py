"""Serial CPU gates before the declared correction-window imitation endpoint."""
import json
from pathlib import Path
import subprocess
import sys


root = Path('artifacts/verification/correction-learning-20261102')
root.mkdir(parents=True, exist_ok=False)


def run(name, command):
    print(name, flush=True)
    with (root/f'{name}.log').open('x') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


run('tests', [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'])
run('curation', [sys.executable, '-u', '-B', '-m', 'scripts.prepare_correction_windows'])
data = Path('artifacts/imitation/early-correction-20261102-data')
manifest = json.loads((data/'manifest.json').read_text())
assert manifest['ready_for_declared_pilot']
run('imitation-smoke', [sys.executable, '-u', '-B', '-m', 'human_fly.imitation', '--kind', 'graph',
    '--resume', manifest['parent_checkpoint'], '--output', str(root/'imitation-smoke'), '--graph-backend', 'compiled',
    '--train-data', *manifest['original_training_roots'], '--validation-data', manifest['original_validation_root'],
    '--correction-data', str(data/'train'), '--correction-validation-data', str(data/'validation'), '--correction-fraction', '.25',
    '--behavior-data', manifest['behavior_archive'], '--behavior-weight', '10',
    '--steps', '300020', '--batch', '32', '--learning-rate', '.00001', '--report-every', '20', '--seed', '913'])
result = json.loads((root/'imitation-smoke/result.json').read_text())
assert result['steps'] == 300020
saved = json.loads((root/'imitation-smoke/manifest.json').read_text())
assert saved['correction_mixture']['rows_per_batch'] == 8 and saved['correction_mixture']['original_rows_per_batch'] == 24
assert saved['train_rows'] == manifest['original_training_rows']
run('smoke-drift', [sys.executable, '-B', '-m', 'scripts.audit_behavior_drift', manifest['parent_checkpoint'],
    manifest['behavior_archive'], str(root/'imitation-smoke/checkpoint-300020.pt'), str(root/'smoke-drift.json')])
print('Correction dataset and actual trainer smoke verified; smoke checkpoint is not a selectable candidate.', flush=True)
