"""Verify exact CPU continuation, then finish the same interrupted endpoint."""
import json
from pathlib import Path
import subprocess
import sys
import torch

root=Path('artifacts/recovery/supervised-balance-20261102')
verification=root/'resume-verification'
verification.mkdir(exist_ok=False)


def run(name, command):
    print(name,flush=True)
    with (verification/(name+'.log')).open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)


def fit(output,steps,resume=None):
    command=[sys.executable,'-u','-B','-m','scripts.train_balance_corrections','--output',str(output),'--steps',str(steps)]
    if resume:command+=['--resume',str(resume)]
    run(output.name,command)


fit(verification/'first-ten',10)
fit(verification/'split-twenty',20,verification/'first-ten/checkpoint-000010.pt')
a=torch.load(root/'cpu-smoke/checkpoint-000020.pt',map_location='cpu',weights_only=True)
b=torch.load(verification/'split-twenty/checkpoint-000020.pt',map_location='cpu',weights_only=True)
def identical(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:identical(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):identical(x,y)
    else:assert a==b
for key in ('state_dict','optimizer','sampling_rng','torch_rng'):identical(a[key],b[key])
(verification/'report.json').write_text(json.dumps({'passed':True,'cpu_uninterrupted_vs_10_plus_10':'bit-identical policy, Adam, sampling RNG and Torch RNG',
    'scope':'CPU continuation identity only; GPU-to-CPU arithmetic need not match uninterrupted GPU fitting.'},indent=2)+'\n')
fit(root/'training-cpu-resume',4096,root/'training/checkpoint-000512.pt')
run('physical-comparison',[sys.executable,'-u','-B','-m','scripts.finish_supervised_balance_pilot',
    '--training',str(root/'training-cpu-resume')])
