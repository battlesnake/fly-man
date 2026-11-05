"""Complete initializer-action archive drift; not a physical success metric."""
import json
from pathlib import Path
import sys
import torch
from human_fly.behavior_anchor import load_behavior_anchor
from human_fly.imitation import Student
from human_fly.ppo import command_anchor_targets
from human_fly.stage0 import sha256


torch.set_num_threads(2)
initial, archive, candidate, output = map(Path, sys.argv[1:5])
parent, student = Student(initial, backend='compiled'), Student(candidate, backend='compiled')
assert parent.controller_type == student.controller_type == 'graph'
from human_fly.sensory import uses_impact_cue, actor_feature_size
impact=uses_impact_cue(student.balance_feature_version)
extra=actor_feature_size(student.balance_feature_version)
configuration=dict(student.policy.config)
if impact:
    configuration.pop('balance_feature_version');configuration['observation_dim']-=extra
assert parent.policy.config == configuration
x, y, metadata = load_behavior_anchor(archive, parent.policy.config['observation_dim'], 700)
assert metadata['checkpoint_sha256'] == sha256(initial)
y = command_anchor_targets(y, parent.policy.config['muscle_groups'])
errors = []
with torch.no_grad():
    for start in range(0, len(x), 64):
        batch=x[start:start+64]
        if impact:
            augmented=torch.cat([batch,torch.zeros(len(batch),extra)],dim=1)
            predicted=student.policy.latent_actions(augmented)
            torch.testing.assert_close(predicted,parent.policy.latent_actions(batch),rtol=0,atol=0)
        else:predicted=student.policy.latent_actions(batch)
        errors.append(predicted-y[start:start+64])
errors = torch.cat(errors)
report = {'initializer_sha256': sha256(initial), 'candidate_sha256': sha256(candidate), 'archive_sha256': sha256(archive),
    'rows': len(x), 'mean_command_mse': float(errors.square().mean()),
    'maximum_absolute_command_error': float(errors.abs().max()),
    'maximum_state_rms': float(errors.square().mean(1).sqrt().max()),
    'p95_state_rms': float(torch.quantile(errors.square().mean(1).sqrt(), .95)),
    'zero_force_cue_parent_actions_exact':True if impact else None,
    'scope': 'Original initializer-action archive drift in independent command space; not a physical recovery result'}
output.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report), flush=True)
