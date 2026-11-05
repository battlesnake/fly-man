"""Two-update CPU integration check using small real-data slices and exact parent anchor."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from human_fly.stage0 import sha256

root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=False)
retained=json.loads(Path('configs/retained-controller.json').read_text())
for name,source in [('train',Path('artifacts/imitation/fullbody-teacher-train/seed-32')),
                    ('validation',Path('artifacts/imitation/fullbody-teacher-validation/seed-107'))]:
    target=root/name/source.name;target.mkdir(parents=True)
    metadata=json.loads((source/'metrics.json').read_text())
    with np.load(source/'traces.npz') as data:
        np.savez_compressed(target/'traces.npz',policy_observation=data['policy_observation'][:16],policy_action=data['policy_action'][:16])
    metadata.update(steps=16,source_sha256=sha256(source/'traces.npz'),scope='Existing-data slice for trainer integration verification only')
    (target/'metrics.json').write_text(json.dumps(metadata)+'\n')
command=[sys.executable,'-u','-B','-m','human_fly.imitation','--kind','graph','--graph-backend','compiled',
         '--resume',retained['checkpoint'],'--train-data',str(root/'train'),'--validation-data',str(root/'validation'),
         '--output',str(root/'training'),'--steps','300002','--batch','4','--report-every','1','--learning-rate','.00001',
         '--behavior-data',retained['behavior_anchor']['path'],'--behavior-weight','10']
subprocess.run(command,check=True)
history=[json.loads(line) for line in (root/'training/history.jsonl').read_text().splitlines()]
assert history[0]['initializer_action_drift']['action_mse']<1e-10
assert history[-1]['step']==300002 and history[-1]['initializer_action_drift']['action_mse']>0
print('Exact-parent preservation loss and real optimizer updates verified; checkpoint is not a candidate.',flush=True)
