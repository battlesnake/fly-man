"""Tiny supervised daytime trainer checks; outputs are not candidate promotions."""
import json
import os
from pathlib import Path
import subprocess
import sys

if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED')!='1':
    raise RuntimeError('Run only under runtime --gpu-daytime')
root=Path('artifacts/verification/paced-trainers-20261030')
root.mkdir(parents=True,exist_ok=False)
parent='artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt'
def run(module,*args):
    subprocess.run([sys.executable,'-u','-B','-m',module,*args],check=True,timeout=120)

run('human_fly.imitation','--kind','graph','--resume',parent,'--graph-backend','compiled',
    '--train-data','artifacts/imitation/fullbody-teacher-train',
    '--validation-data','artifacts/imitation/fullbody-teacher-validation',
    '--output',str(root/'imitation'),'--steps','250032','--batch','8',
    '--report-every','16','--learning-rate','0.0000002','--device','cuda:0')
run('human_fly.ppo','--checkpoint',parent,'--output',str(root/'ppo'),
    '--device','cuda:0','--steps','256','--rollout','128','--batch','8',
    '--epochs','1','--horizon','4','--learning-rate','0.0000002',
    '--anchor-space','commands','--anchor-weight','5','--seed','601','--seconds','90',
    '--invalid-dynamics','terminal','--max-invalid-episodes','3','--max-generalized-speed','1000')
reports={name:json.loads((root/name/'result.json').read_text()) for name in ('imitation','ppo')}
for report in reports.values():
    p=report['pacing']
    assert p['enabled'] and p['yields']>0 and p['measured_sleep_seconds']>=p['yields']*.001
summary={'passed':True,'trainers':reports,'scope':'Tiny pacing/integration checks only; neither checkpoint is selected for locomotion quality. GPU limits/peaks are in the enclosing runtime record.'}
(root/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({name:r['pacing'] for name,r in reports.items()}),flush=True)
