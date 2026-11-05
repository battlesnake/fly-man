"""Bounded sequential CPU verification, including an actual PPO update."""
import json
from pathlib import Path
import subprocess
import sys

root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=False)
checkpoint=Path(json.loads(Path('configs/retained-controller.json').read_text())['checkpoint'])
commands=[('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v']),
          ('teacher-validation',[sys.executable,'-B','-m','scripts.validate_balance','artifacts/fullbody/impulse-teacher-20261101/episodes']),
          ('teacher-aligned-analysis',[sys.executable,'-B','-m','scripts.analyze_aligned_balance','artifacts/fullbody/impulse-teacher-20261101/episodes']),
          ('native',[sys.executable,'-u','-B','-m','scripts.verify_biomechanical_env',str(root/'native')]),
          ('ppo-smoke',[sys.executable,'-u','-B','-m','human_fly.ppo','--checkpoint',str(checkpoint),
            '--output',str(root/'ppo-smoke'),'--biomechanical','--steps','128','--rollout','64','--batch','32',
            '--epochs','1','--anchor-weight','0','--std','.005','--learning-rate','.000001',
            '--critic-warmup-updates','1','--horizon','2','--seconds','120','--seed','902',
            '--save-every','1','--calm-probability','1']),
          ('imitation-smoke',[sys.executable,'-u','-B','-m','scripts.verify_behavior_imitation',str(root/'imitation-smoke')])]
for name,command in commands:
    with (root/f'{name}.log').open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(name+' completed',flush=True)
result=json.loads((root/'ppo-smoke/result.json').read_text())
assert result['steps']==128 and result['updates']==2
history=[json.loads(line) for line in (root/'ppo-smoke/history.jsonl').read_text().splitlines()]
assert history[0]['actor_updates']==0 and history[1]['actor_updates']>0
print('Both privileged critic fitting and fly actor update verified; smoke checkpoint is not a candidate.',flush=True)
