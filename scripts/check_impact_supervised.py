"""Actual data, optimizer and exact same-device continuation qualification."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch
from scripts.prepare_impact_corrections import OUTPUT as DATA
from human_fly.stage0 import sha256


def main():
    torch.set_num_threads(2)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('artifacts/verification/impact-supervised-v3-20261102'))
    p.add_argument('--readout',action='store_true')
    args=p.parse_args();root=args.output;root.mkdir(parents=True,exist_ok=False)
    def run(name,command):
        print(name,flush=True)
        with (root/(name+'.log')).open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    run('regression',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'])
    if not (DATA/'manifest.json').exists():run('curation',[sys.executable,'-u','-B','-m','scripts.prepare_impact_corrections'])
    dataset=json.loads((DATA/'manifest.json').read_text());assert dataset['passed']
    assert sha256(DATA/'dataset.npz')==dataset['dataset_sha256']
    for path,digest in dataset['source_manifests'].items():assert sha256(Path(path))==digest
    (root/'curation-reused.json').write_text(json.dumps({'manifest':str(DATA/'manifest.json'),
        'manifest_sha256':sha256(DATA/'manifest.json'),'dataset_sha256':dataset['dataset_sha256']},indent=2)+'\n')
    for name,steps,resume in [('continuous',20,None),('prefix',10,None),('resumed',20,root/'prefix/checkpoint-000010.pt')]:
        run(name,[sys.executable,'-u','-B','-m','scripts.train_impact_corrections','--output',str(root/name),'--steps',str(steps),
            *(['--readout'] if args.readout else []),
            *(['--resume',str(resume)] if resume else [])])
        result=json.loads((root/name/'result.json').read_text())
        assert result['steps']==steps and result['completed_endpoint'] and result['frozen_parameters_exact']
        assert result['zero_cue_archive_actions_exact'] and result['checkpoint_reload_active_balance_actions_exact']
    a,b=[torch.load(root/name/'checkpoint-000020.pt',map_location='cpu',weights_only=True) for name in ('continuous','resumed')]
    for key in a['state_dict']:assert torch.equal(a['state_dict'][key],b['state_dict'][key]),key
    for key in ('sampling_rng','torch_rng'):assert torch.equal(a[key],b[key]),key
    assert a['optimizer']['param_groups']==b['optimizer']['param_groups']
    for key,row in a['optimizer']['state'].items():
        for name,value in row.items():assert torch.equal(value,b['optimizer']['state'][key][name]),name
    report={'passed':True,'actual_optimizer_updates':40,'uninterrupted_vs_resumed_weights_optimizer_rng_exact':True,
        'scope':'Training-only prerequisites. Smoke endpoints are not evaluated or selectable.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
