"""Actual optimizer/serialization and observation compatibility qualification."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from human_fly.imitation import checkpoint_policy
from human_fly.stage0 import sha256
from scripts.prepare_planner_distillation import OUTPUT as DATA


def main():
    root=Path('artifacts/verification/planner-distillation-20261103');root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    def run(name,command):
        with (root/(name+'.log')).open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    run('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'])
    manifest=json.loads((DATA/'manifest.json').read_text());assert manifest['passed']
    parent=manifest['initializer_parent'];assert sha256(Path(parent['checkpoint']))==parent['checkpoint_sha256']
    original=checkpoint_policy(torch.load(parent['checkpoint'],map_location='cpu',weights_only=True),backend='compiled')
    converted=checkpoint_policy(torch.load('artifacts/verification/stability-actor-20261103/initializer.pt',map_location='cpu',weights_only=True),backend='compiled')
    with np.load(DATA/'dataset.npz') as archive,torch.no_grad():
        for family in manifest['counts']:
            x=torch.from_numpy(archive[family+'_observations'])
            for n in (1,4,16,64):torch.testing.assert_close(original(x[:n]),converted(x[:n]),rtol=0,atol=0)
    del original,converted
    results=[]
    for name,steps,resume in (('prefix',10,None),('resumed',20,root/'prefix/checkpoint-000010.pt'),('uninterrupted',20,None)):
        command=[sys.executable,'-u','-B','-m','scripts.train_planner_distillation','--output',str(root/name),'--steps',str(steps)]
        if resume:command+=['--resume',str(resume)]
        run(name,command);r=json.loads((root/name/'result.json').read_text())
        assert r['completed_endpoint'] and r['steps']==steps and r['frozen_parameters_exact'] and r['checkpoint_reload_actions_exact']
        assert r['adaptive_parameter_max_change_this_segment']>0
        results.append(r)
    a=torch.load(results[1]['checkpoint'],map_location='cpu',weights_only=True)
    b=torch.load(results[2]['checkpoint'],map_location='cpu',weights_only=True)
    for key,value in a['state_dict'].items():assert torch.equal(value,b['state_dict'][key]),key
    for key,state in a['optimizer']['state'].items():
        for name,value in state.items():assert torch.equal(value,b['optimizer']['state'][key][name]),(key,name)
    assert a['optimizer']['param_groups']==b['optimizer']['param_groups']
    for key in ('sampling_rng','torch_rng'):assert torch.equal(a[key],b[key]),key
    report={'passed':True,'dataset_sha256':manifest['dataset_sha256'],'zero_branch_data_parity_exact':True,
        'uninterrupted_vs_resumed_weights_optimizer_rng_exact':True,'results':results,
        'scope':'Supervised engineering qualification only; these 10/20-update actors are unselectable.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'passed':True}),flush=True)


if __name__=='__main__':main()
