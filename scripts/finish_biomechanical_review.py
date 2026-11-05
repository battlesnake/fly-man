"""Repair the undefined post-fall pendulum diagnostic and finish missing trials."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


root=Path('artifacts/recovery/biomechanical-comparison-20261101/resume')
root.mkdir(parents=True,exist_ok=False)
pilot=Path('artifacts/recovery/impulse-preserved-20261101')
candidate=pilot/'expanded-development/candidate'

def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

cached={str(path.parent):{name:sha(path.parent/name) for name in ('metrics.json','traces.npz','telemetry.json')}
        for path in candidate.glob('*/seed-*/metrics.json')}
assert len(cached)==36
(root/'preserved-recordings.json').write_text(json.dumps(cached,indent=2)+'\n')

def run(name,command):
    print(name,flush=True)
    with (root/f'{name}.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)

run('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'])
run('remaining-evaluation',[sys.executable,'-u','-B','-m','scripts.expand_retained_development',
                            '--pilot',str(pilot),'--resume'])
for folder,files in cached.items():
    assert all(sha(Path(folder)/name)==digest for name,digest in files.items()), folder
assert len(json.loads((candidate/'results.json').read_text()))==50
undefined=[]
for path in candidate.glob('*/seed-*/metrics.json'):
    m=json.loads(path.read_text())
    rows=json.loads((path.parent/'telemetry.json').read_text())
    bad=[r['time'] for r in rows if r['aligned_balance']['targets'].get('pendulum_approximation_valid') is False]
    if bad:
        assert m['physical_fall'] and min(bad)>=m['physical_fall']['time'], 'Invalid pendulum domain occurred before recorded fall'
        undefined.append({'episode':str(path.parent),'frames':len(bad),'first_time':min(bad),'fall':m['physical_fall'],
                          'invalid_transition':m['invalid_transition']})
(root/'repair-evidence.json').write_text(json.dumps({'preserved_complete_episodes':len(cached),
    'completed_expanded_trials':50,'undefined_pendulum_after_fall':undefined,
    'scope':'Measured momentum retained. No clamping or fictitious below-ground capture/placement target; physical falls and invalid-transition handling unchanged.'},indent=2)+'\n')
run('review',[sys.executable,'-B','-m','scripts.review_retained_development','--pilot',str(pilot),'--label','Impulse-data 310k'])
run('viewer',[sys.executable,'-u','-B','-m','scripts.build_biomechanical_review',
              '--pilots','artifacts/recovery/centroidal-ppo-20261101',str(pilot),
              '--output','artifacts/three-viewer-biomechanical-20261101'])
print('Completed remaining trials, preserved cached recordings, review and selected viewer.',flush=True)
