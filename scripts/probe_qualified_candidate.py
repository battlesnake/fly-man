"""Bounded stress and upper-feedback diagnostics for the physically screened actor."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

from human_fly.runtime import ZONE


pilot = Path('artifacts/recovery/qualified-imitation-20261031/300k')
screen = json.loads((pilot/'report.json').read_text())
expanded = pilot/'expanded-development'
comparison = json.loads((expanded/'comparison.json').read_text())
assert screen['screening_passed']
root = Path('artifacts/fullbody/qualified-diagnostics-20261031')
root.mkdir(parents=True, exist_ok=False)
checkpoint = screen['checkpoint']
cpu = str(Path.cwd()/'.venv/bin/python')


def run(name, command):
    print(json.dumps({'stage': name, 'started': datetime.now(ZONE).isoformat()}), flush=True)
    with (root/f'{name}.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def validate(path, name):
    for module in ('scripts.validate_balance', 'scripts.analyze_push_sequence'):
        run(name+'-'+module.split('.')[-1], [cpu, '-B', '-m', module, str(path)])


# Four predeclared development starts across all tiers; 30 s allows all six
# scheduled pulses to occur if the body remains upright. Keep complete falls.
stress = root/'stress'
run('stress', [cpu, '-u', '-B', '-m', 'scripts.evaluate_fullbody',
    '--checkpoint', checkpoint, '--output', str(stress),
    '--scenarios', 'configs/fullbody-sequence-diagnostics.json',
    '--seeds', '110', '111', '112', '113', '--cycles', '30', '--max-steps', '1500'])
validate(stress, 'stress')

# Select at most three completed, physically stable four-pulse cases with a
# valid full-length calm counterpart. Selection is explicit, not an estimate
# of success prevalence. Replay only matched calm muscle commands.
results = json.loads((expanded/'candidate/results.json').read_text())
calm = {r['seed']: r for r in results if r['scenario']=='calm'}
chosen = sorted(r['seed'] for r in results if r['scenario']=='sequence-1.0'
    and r['physical_fall'] is None and r['invalid_transition'] is None
    and r['recovery']['classification']=='sequence_stable_through_observation_horizon'
    and calm[r['seed']]['physical_fall'] is None
    and calm[r['seed']]['invalid_transition'] is None)[:3]
(root/'selection.json').write_text(json.dumps({
    'checkpoint': checkpoint, 'stress_development_seeds': [110,111,112,113],
    'feedback_intervention_seeds': chosen,
    'feedback_selection': 'First three sorted 1.0x four-pulse stable survivors with no-fall matched calm through 16 s; selected-case causal diagnostic, not prevalence.',
    'scope': 'No teacher takeover and no new learning. Strong tiers may fail; no recovery-step claim follows from survival.'}, indent=2)+'\n')
for region in ('upper', 'arms'):
    if not chosen:
        break
    output = root/f'{region}-replay'
    run(region, [cpu, '-u', '-B', '-m', 'scripts.ablate_upper_feedback',
        '--checkpoint', checkpoint, '--baseline', str(expanded/'candidate'),
        '--region', region, '--output', str(output),
        '--scenarios', str(expanded/'scenarios.json'),
        '--only', 'calm', 'sequence-1.0', '--seeds', *map(str, chosen),
        '--cycles', '20', '--max-steps', '800'])
    validate(output, region)
print(json.dumps({'completed': str(root), 'feedback_seeds': chosen}), flush=True)
