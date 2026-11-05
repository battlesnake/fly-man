"""Verify real graph feature calibration and a readout-search checkpoint round trip."""
import json
from pathlib import Path
import tempfile
import torch
from human_fly.behavior_anchor import load_behavior_anchor
from human_fly.imitation import Student
from human_fly.parameter_search import calibrated_delta,readout_commands
from human_fly.stage0 import sha256


torch.set_num_threads(2)
selected=json.loads(Path('configs/retained-controller.json').read_text())
checkpoint=Path(selected['checkpoint']);assert sha256(checkpoint)==selected['checkpoint_sha256']
student=Student(checkpoint,backend='compiled');policy=student.policy
x,y,_=load_behavior_anchor(Path(selected['behavior_anchor']['path']),3601,700)
x=x[::7];y=y[::7]
features=[]
handle=policy.decoder.register_forward_pre_hook(lambda module,inputs:features.append(inputs[0].detach().clone()))
with torch.no_grad():
    original=torch.cat([policy(batch) for batch in x.split(64)])
handle.remove();features=torch.cat(features)
assert float((original-y).abs().max())<1e-5
center=[policy.decoder.weight.detach().clone(),policy.decoder.bias.detach().clone()]
commands=readout_commands(features,center)
assert float((policy.expand_actions(commands)-original).abs().max())<1e-5
generator=torch.Generator().manual_seed(41)
delta=calibrated_delta(features,center,[torch.randn(v.shape,generator=generator) for v in center],.001)
with torch.no_grad():
    policy.decoder.weight.add_(delta[0]);policy.decoder.bias.add_(delta[1])
    changed=torch.cat([policy(batch) for batch in x.split(64)])
new_commands=readout_commands(features,[a+b for a,b in zip(center,delta)])
assert abs(float((new_commands-commands).square().mean().sqrt())-.001)<1e-7
assert float((policy.expand_actions(new_commands)-changed).abs().max())<1e-5
saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
data={k:saved[k] for k in ('kind','config','graph_sha256')}
data.update(state_dict=policy.state_dict(),algorithm='readout_search_preflight_not_trained',step=0)
with tempfile.TemporaryDirectory(prefix='readout-preflight-',dir='/home/mark/tmp/human-fly/tmp') as temporary:
    path=Path(temporary)/'checkpoint.pt';torch.save(data,path)
    reloaded=Student(path,backend='compiled')
    for row in x[::40]:
        a,_=student.predict(row.numpy());b,_=reloaded.predict(row.numpy())
        assert (a==b).all()
report={'passed':True,'parent_sha256':sha256(checkpoint),'rows':len(x),
    'cached_feature_max_action_error':float((policy.expand_actions(commands)-original).abs().max()),
    'command_rms_drift':float((new_commands-commands).square().mean().sqrt()),
    'leg_action_rms_drift':float((changed[:,:100]-original[:,:100]).square().mean().sqrt()),
    'upper_action_rms_drift':float((changed[:,100:]-original[:,100:]).square().mean().sqrt()),
    'checkpoint_roundtrip_bit_identical':True,'scope':'CPU algebra/checkpoint verification only, not physics or learning.'}
out=Path('artifacts/verification/readout-search-20261101');out.mkdir(parents=True,exist_ok=True)
(out/'preflight.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
