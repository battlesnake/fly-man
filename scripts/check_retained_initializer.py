"""Verify selected-checkpoint provenance and its new training-only behavior anchor."""
import json
from pathlib import Path
import torch

from human_fly.behavior_anchor import load_behavior_anchor, behavior_kl
from human_fly.imitation import checkpoint_policy
from human_fly.ppo import command_anchor_targets
from human_fly.stage0 import sha256

torch.set_num_threads(2)
selected=json.loads(Path('configs/retained-controller.json').read_text())
checkpoint=Path(selected['checkpoint'])
assert sha256(checkpoint)==selected['checkpoint_sha256']
review=json.loads(Path(selected['decision_evidence']).read_text())
assert review['development_candidate_qualified']
assert review['checkpoint_sha256']==selected['checkpoint_sha256']
saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
assert saved.get('algorithm','imitation')!='ppo' and saved['step']==300000
policy=checkpoint_policy(saved,backend='compiled').eval()
root=Path('artifacts/fullbody/qualified-behavior-20261031')
x,y,metadata=load_behavior_anchor(root/'behavior-anchor.npz',3601,700)
assert metadata['checkpoint_sha256']==selected['checkpoint_sha256']
assert {row['seed'] for row in metadata['episodes']}==set(range(220,236))
targets=command_anchor_targets(y,policy.config['muscle_groups'])
maximum=total=0.
with torch.no_grad():
    for start in range(0,len(x),32):
        predicted=policy.latent_actions(x[start:start+32]);target=targets[start:start+32]
        maximum=max(maximum,float((predicted-target).abs().max()))
        total+=float(behavior_kl(predicted,target,.01))*len(predicted)
assert maximum<1e-5
result={'passed':True,'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
    'rows':len(x),'anchor_sha256':sha256(root/'behavior-anchor.npz'),
    'max_independent_command_error':maximum,'mean_behavior_kl_at_std_0_01':total/len(x),
    'scope':'Cached single-step CPU actions reproduced by batched compiled inference. Readout supports all 700 muscles; no new PPO training or held-out recovery claim.'}
(root/'anchor-check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
