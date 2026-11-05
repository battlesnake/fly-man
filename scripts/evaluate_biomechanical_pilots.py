"""Evaluate only the two predeclared endpoints and expand only passing candidates."""
import json
from pathlib import Path
import subprocess
import sys


root=Path('artifacts/recovery/biomechanical-comparison-20261101');root.mkdir(parents=True,exist_ok=False)
ppo=Path('artifacts/recovery/centroidal-ppo-20261101')
imitation=Path('artifacts/recovery/impulse-preserved-20261101')
training=Path('artifacts/imitation/impulse-preserved-310k-20261101')
assert json.loads((ppo/'training/result.json').read_text())['steps']==24576
assert json.loads((training/'result.json').read_text())['steps']==310000
jobs=[('centroidal-ppo',ppo,ppo/'training/checkpoint-0024576.pt'),
      ('impulse-data-310k',imitation,training/'checkpoint-310000.pt')]
def run(name,command):
    print(name,flush=True)
    with (root/f'{name}.log').open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
for name,pilot,checkpoint in jobs:
    run(name+'-screen',[sys.executable,'-u','-B','-m','scripts.screen_retained_candidate',
        '--checkpoint',str(checkpoint),'--pilot',str(pilot)])
    report=json.loads((pilot/'report.json').read_text())
    print(json.dumps({'candidate':name,'calm':report['calm_gate'],'sequence':report['sequence_gate'],
                     'motion':report['motion_gate'],'passed':report['screening_passed']}),flush=True)
for name,pilot,checkpoint in jobs:
    if not json.loads((pilot/'report.json').read_text())['screening_passed']:continue
    run(name+'-expanded',[sys.executable,'-u','-B','-m','scripts.expand_retained_development','--pilot',str(pilot)])
    run(name+'-review',[sys.executable,'-u','-B','-m','scripts.review_retained_development','--pilot',str(pilot),'--label',name])
run('viewer',[sys.executable,'-u','-B','-m','scripts.build_biomechanical_review','--pilots',str(ppo),str(imitation),
    '--output','artifacts/three-viewer-biomechanical-20261101'])
print('Fixed-endpoint comparisons and selected replays completed; retained manifest still unchanged.',flush=True)
