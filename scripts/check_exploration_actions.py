"""Reproduce every recorded command from the pinned actor and private noise RNG."""
import json
from pathlib import Path
import numpy as np
import torch
from human_fly.exploration import CommandNoise
from human_fly.imitation import Student
from human_fly.stage0 import sha256


torch.set_num_threads(2)
root=Path('artifacts/fullbody/exploration-probe-20261101')
manifest=json.loads((root/'manifest.json').read_text());checkpoint=Path(manifest['checkpoint'])
assert sha256(checkpoint)==manifest['checkpoint_sha256']
student=Student(checkpoint,backend='compiled');checks=[]
with torch.no_grad():
    for sigma in manifest['scales']:
        for file in sorted((root/f'std-{sigma:g}').glob('*/seed-*/metrics.json')):
            metrics=json.loads(file.read_text());noise=CommandNoise(sigma,100000+metrics['seed'])
            with np.load(file.parent/'traces.npz') as trace:
                observations=torch.as_tensor(trace['policy_observation'],dtype=torch.float32)
                expected=trace['policy_action']
            assert len(observations)==len(expected)==metrics['steps']
            maximum=0.;offset=0
            for batch in observations.split(64):
                means=student.policy.latent_actions(batch)
                # Preserve the per-step RNG draw shape, including fall aftermath.
                for mean in means:
                    actual=student.policy.expand_actions(noise.sample(mean[None]))[0].numpy()
                    error=float(np.max(np.abs(actual-expected[offset])))
                    maximum=max(maximum,error);offset+=1
            assert maximum<1e-5,(str(file),maximum)
            checks.append({'episode':str(file.parent),'steps':len(expected),'max_action_error':maximum})
assert len(checks)==96
report={'passed':True,'episodes':len(checks),'actions':sum(r['steps'] for r in checks),
    'checkpoint_sha256':sha256(checkpoint),'max_action_error':max(r['max_action_error'] for r in checks),
    'scope':'Every saved raw 700-muscle command is reproduced from its recorded normalized input, pinned checkpoint and independent-command noise seed; batched CPU rounding tolerance 1e-5. No physics rerun.',
    'checks':checks}
(root/'action-validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='checks'}),flush=True)
