"""Check full archive reproduction or bounded adapter drift and frozen parameters."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from human_fly.behavior_anchor import load_behavior_anchor
from human_fly.imitation import Student
from human_fly.ppo import command_anchor_targets
from human_fly.stage0 import sha256

torch.set_num_threads(2)
initial,archive,output=map(Path,sys.argv[1:4])
candidate=Path(sys.argv[4]) if len(sys.argv)>4 else initial
parent=Student(initial,backend='compiled');student=Student(candidate,backend='compiled')
x,y,metadata=load_behavior_anchor(archive,3636,700)
assert metadata['checkpoint_sha256']==sha256(initial)
assert metadata['balance_feature_version']==parent.balance_feature_version==student.balance_feature_version
assert len(x)>=1000
y=command_anchor_targets(y,parent.policy.config['muscle_groups'])
errors=[]
with torch.no_grad():
    for offset in range(0,len(x),64):
        predicted=student.policy.latent_actions(x[offset:offset+64])
        errors.append(predicted-y[offset:offset+64])
errors=torch.cat(errors)
report={'initializer_sha256':sha256(initial),'candidate_sha256':sha256(candidate),'archive_sha256':sha256(archive),
    'rows':len(x),'mean_command_mse':float(errors.square().mean()),
    'maximum_absolute_command_error':float(errors.abs().max()),
    'maximum_state_rms':float(errors.square().mean(1).sqrt().max()),
    'p95_state_rms':float(torch.quantile(errors.square().mean(1).sqrt(),.95)),
    'scope':'Training-only action reproduction/drift, not a physical recovery score.'}
if candidate==initial:
    assert report['maximum_absolute_command_error']<1e-5
else:
    a,b=parent.policy.state_dict(),student.policy.state_dict()
    assert all(torch.equal(a[k],b[k]) for k in a if k!='balance_encoder.weight')
    assert not torch.equal(a['balance_encoder.weight'],b['balance_encoder.weight'])
    report['old_actor_parameters_bit_identical']=True
    report['sensory_weight_l2_change']=float((b['balance_encoder.weight']-a['balance_encoder.weight']).norm())
output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
