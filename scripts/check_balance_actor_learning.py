"""Serial CPU prerequisites for the declared balance-sensory GPU experiment."""
import json
from pathlib import Path
import subprocess
import sys

root=Path('artifacts/verification/balance-actor-20261102');root.mkdir(parents=True,exist_ok=False)
initial=root/'native'
anchor=Path('artifacts/fullbody/balance-actor-behavior-20261102')

def run(name,command):
    print(name,flush=True)
    with (root/f'{name}.log').open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)

run('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'])
run('native',[sys.executable,'-u','-B','-m','scripts.prepare_balance_actor',str(initial)])
run('behavior',[sys.executable,'-u','-B','-m','scripts.collect_behavior_anchor','--checkpoint',str(initial/'initializer.pt'),
    '--output',str(anchor),'--seeds',*map(str,range(600,616)),'--reuse-calm',str(initial/'converted/calm')])
run('anchor-validation',[sys.executable,'-u','-B','-m','scripts.verify_balance_actor_archive',str(initial/'initializer.pt'),str(anchor/'behavior-anchor.npz'),str(root/'anchor-check.json')])
run('ppo-smoke',[sys.executable,'-u','-B','-m','human_fly.ppo','--checkpoint',str(initial/'initializer.pt'),
    '--output',str(root/'ppo-smoke'),'--biomechanical','--actor-scope','balance_encoder',
    '--steps','128','--rollout','64','--batch','32','--epochs','1','--anchor-weight','0',
    '--behavior-data',str(anchor/'behavior-anchor.npz'),'--behavior-weight','1','--behavior-std','.01',
    '--std','.01','--learning-rate','.000001','--critic-warmup-updates','1','--horizon','2',
    '--seconds','120','--seed','903','--save-every','1','--calm-probability','1'])
run('smoke-validation',[sys.executable,'-u','-B','-m','scripts.verify_balance_actor_archive',str(initial/'initializer.pt'),str(anchor/'behavior-anchor.npz'),str(root/'smoke-check.json'),str(root/'ppo-smoke/checkpoint-0000128.pt')])
result=json.loads((root/'ppo-smoke/result.json').read_text())
assert result['steps']==128 and result['updates']==2
history=[json.loads(line) for line in (root/'ppo-smoke/history.jsonl').read_text().splitlines()]
assert history[0]['actor_updates']==0 and history[1]['actor_updates']>0
print('Complete CPU verification passed. Conversion and smoke checkpoints are not recovery candidates.',flush=True)
