"""One whole-body correction-data initialization, followed by unchanged physical gates."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess

from human_fly.runtime import ZONE


root=Path('artifacts/recovery/qualified-imitation-20261031');root.mkdir(parents=True,exist_ok=False)
data=Path('artifacts/fullbody/teacher-rescue-20261031/qualified')
metadata=json.loads((data/'manifest.json').read_text())
if metadata['total_rows']<2400 or len({e['seed'] for e in metadata['episodes']})<3:
    raise ValueError('Too little qualified evidence for this correction-data pilot')
cpu=str(Path.cwd()/'.venv/bin/python');cuda='/home/mark/tmp/human-fly/venv-cuda/bin/python'
environment={**os.environ,'HUMAN_FLY_DEVICE':'cpu','CUDA_VISIBLE_DEVICES':''}
def run(name,command,cpu_work=False):
    print(json.dumps({'stage':name,'started':datetime.now(ZONE).isoformat()}),flush=True)
    with (root/f'{name}.log').open('x') as log:
        subprocess.run(command,env=environment if cpu_work else None,stdout=log,stderr=subprocess.STDOUT,check=True)
run('screen-check',[cpu,'-B','-m','scripts.check_development_screen'],True)
run('finish-teacher-review',[cpu,'-u','-B','-m','scripts.finish_teacher_rescue'],True)
training=Path('artifacts/imitation/fullbody-qualified-recovery-300k')
run('training',[cuda,'-u','-B','-m','human_fly.imitation','--kind','graph','--graph-backend','compiled','--device','cuda:0',
    '--resume','artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt',
    '--train-data','artifacts/imitation/fullbody-teacher-train','artifacts/imitation/fullbody-queries-round1',
    'artifacts/imitation/fullbody-queries-round2',str(data),
    '--validation-data','artifacts/imitation/fullbody-teacher-validation','--output',str(training),
    '--steps','300000','--batch','32','--report-every','25000','--learning-rate','.00003','--seed','30'])
for step in (275000,300000):
    pilot=root/f'{step//1000}k';pilot.mkdir()
    checkpoint=training/f'checkpoint-{step:06}.pt';evaluation=pilot/'development'
    run(f'development-{step}',[cpu,'-u','-B','-m','scripts.evaluate_fullbody','--checkpoint',str(checkpoint),
        '--output',str(evaluation),'--scenarios','configs/fullbody-curriculum-calibration.json',
        '--only','calm','sequence-0.1','--seeds','100','101','102','103','104','105','--cycles','20','--max-steps','800'],True)
    for module,name in [('scripts.validate_balance','native-validation'),('scripts.analyze_push_sequence','sequence-analysis')]:
        run(f'{name}-{step}',[cpu,'-B','-m',module,str(evaluation)],True)
    # Import only after the GPU child exits, keeping parent memory small during training.
    from human_fly.development_screen import screen
    report=screen(evaluation,'artifacts/fullbody/curriculum-preparation-20261031/calibration')
    report.update(checkpoint=str(checkpoint),created_at=datetime.now(ZONE).isoformat(),
        scope='Pure graph controller after whole-body supervised correction data; no teacher takeover during evaluation, no RL-improvement claim.')
    (pilot/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    if report['screening_passed']:
        run(f'expanded-development-{step}',[cpu,'-u','-B','-m','scripts.expand_behavior_development','--pilot',str(pilot)],True)
        break
