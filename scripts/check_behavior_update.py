"""Measure actual actor updates and initializer-state drift on CPU."""
import argparse
import json
from pathlib import Path
import torch

from human_fly.behavior_anchor import load_behavior_anchor,behavior_kl
from human_fly.imitation import checkpoint_policy
from human_fly.ppo import command_anchor_targets

p=argparse.ArgumentParser()
for key in ('parent','checkpoint','behavior-data','output'): p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--scope',choices=('all','decoder'),required=True)
p.add_argument('--warmup-checkpoint',type=Path)
args=p.parse_args();torch.set_num_threads(2)
parent=torch.load(args.parent,map_location='cpu',weights_only=True)
if args.warmup_checkpoint:
    warm=torch.load(args.warmup_checkpoint,map_location='cpu',weights_only=True)
    assert all(torch.equal(value,parent['state_dict'][name]) for name,value in warm['state_dict'].items())
    del warm
saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
changes={k:float((v-parent['state_dict'][k]).abs().max()) for k,v in saved['state_dict'].items()}
if args.scope=='decoder':
    assert all(delta==0 for key,delta in changes.items() if not key.startswith('decoder.'))
assert any(delta>0 for key,delta in changes.items() if key.startswith('decoder.'))
policy=checkpoint_policy(saved,backend='compiled').eval()
x,y,metadata=load_behavior_anchor(args.behavior_data,3601,700)
y=command_anchor_targets(y,policy.config['muscle_groups'])
total=maximum=0.
with torch.no_grad():
    for start in range(0,len(x),32):
        predicted=policy.latent_actions(x[start:start+32]);target=y[start:start+32]
        total+=float(behavior_kl(predicted,target,.01))*len(predicted)
        maximum=max(maximum,float((predicted-target).abs().max()))
regions={}
for label,upper in [('legs',False),('upper',True)]:
    ids=[i for i,group in enumerate(policy.config['muscle_groups']) if all((j>=100)==upper for j in group)]
    before=parent['state_dict']['decoder.weight'][ids]
    after=saved['state_dict']['decoder.weight'][ids]
    regions[label]={'groups':len(ids),'max_readout_weight_change':float((after-before).abs().max())}
report={'passed':True,'actor_scope':args.scope,'max_parameter_changes':changes,
        'warmup_actor_bit_identical_to_parent':True if args.warmup_checkpoint else None,
        'initializer_state_mean_behavior_kl':total/len(x),'initializer_state_max_command_drift':maximum,
        'readout_regions':regions,'scope':'Parameter/action changes are not evidence of useful physical recovery.'}
args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
