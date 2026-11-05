"""Verify anchor-preserving resume, then finish the interrupted fixed fit on CPU."""
import json
from pathlib import Path
import subprocess
import sys
import torch
from scripts.migrate_imitation_anchor import migrate


root=Path('artifacts/verification/correction-resume-20261102')
root.mkdir(parents=True,exist_ok=False)
pilot=Path('artifacts/recovery/early-correction-imitation-20261102')
data=Path('artifacts/imitation/early-correction-20261102-data')
manifest=json.loads((data/'manifest.json').read_text())


def same(a,b):
    if isinstance(a,torch.Tensor):
        assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    else:assert a==b


def convert(source,target):
    migration=migrate(source,target)
    old=torch.load(source,map_location='cpu',weights_only=True)
    new=torch.load(target,map_location='cpu',weights_only=True)
    for key in old:same(old[key],new[key])
    return migration


def fit(source,target,steps,report):
    command=[sys.executable,'-u','-B','-m','human_fly.imitation','--kind','graph',
        '--device','cpu','--resume',str(source),'--output',str(target),'--graph-backend','compiled',
        '--train-data',*manifest['original_training_roots'],'--validation-data',manifest['original_validation_root'],
        '--correction-data',str(data/'train'),'--correction-validation-data',str(data/'validation'),
        '--correction-fraction','.25','--behavior-data',manifest['behavior_archive'],'--behavior-weight','10',
        '--steps',str(steps),'--batch','32','--learning-rate','.00001','--report-every',str(report),'--seed','913']
    print(json.dumps({'stage':'fit','source':str(source),'target':str(target),'steps':steps}),flush=True)
    with (root/(target.name+'.log')).open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)


smoke=Path('artifacts/verification/correction-learning-20261102/imitation-smoke/checkpoint-300020.pt')
convert(smoke,root/'smoke-resumable.pt')
fit(root/'smoke-resumable.pt',root/'smoke-resumed',300022,2)
fit(manifest['parent_checkpoint'],root/'smoke-uninterrupted',300022,22)
a=torch.load(root/'smoke-resumed/checkpoint-300022.pt',map_location='cpu',weights_only=True)
b=torch.load(root/'smoke-uninterrupted/checkpoint-300022.pt',map_location='cpu',weights_only=True)
for key in ('state_dict','optimizer','sampling_rng','torch_rng'):same(a[key],b[key])
assert a['behavior_anchor_checkpoint_sha256']==b['behavior_anchor_checkpoint_sha256']==manifest['parent_sha256']
(root/'resume-check.json').write_text(json.dumps({'passed':True,'steps':300022,
    'exact_cpu_continuation':['state_dict','optimizer','sampling_rng','torch_rng'],
    'scope':'Same-device 20+2 and uninterrupted 22 updates agree exactly. GPU-to-CPU continuation changes numerical backend; exact cross-device optimization is not claimed.'},indent=2)+'\n')
print('Exact CPU resume verified; continuing declared endpoint from saved GPU step 302000.',flush=True)
migration=convert(pilot/'training/checkpoint-302000.pt',pilot/'resume/checkpoint-302000.pt')
fit(pilot/'resume/checkpoint-302000.pt',pilot/'training-cpu-resume',308000,1000)
result=json.loads((pilot/'training-cpu-resume/result.json').read_text())
assert result['steps']==308000
print(json.dumps({'completed':str(pilot/'training-cpu-resume'),'migration':migration}),flush=True)
