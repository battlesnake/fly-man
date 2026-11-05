"""Verify that a generous speed envelope rejects the exploding finite transition."""
import json
from pathlib import Path
import numpy as np
import torch
from human_fly.imitation import Student
from human_fly.recovery import RecoveryEnv
from human_fly.stage0 import sha256


torch.set_num_threads(2)
output=Path('artifacts/verification/fullbody-speed-envelope-20261030')
output.mkdir(parents=True,exist_ok=False)
checkpoint=Path('artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt')
student=Student(checkpoint,backend='compiled')
scenarios=json.loads(Path('configs/fullbody-diagnostics.json').read_text())
config=next(r['config'] for r in scenarios if r['name']=='shoulder-right-jab')
env=RecoveryEnv(config,15.,output/'fault','terminal',1000.)
with np.load('artifacts/fullbody/grouped-round2-250k-dev/shoulder-right-jab/seed-101/traces.npz') as archive:
    expected={key:archive[key] for key in ('qpos','qvel','act')}
try:
    observation=env.reset(101)
    found=False
    for step in range(300):
        action,_=student.predict(observation)
        previous=observation.copy()
        observation,reward,terminated,truncated,info=env.step(action)
        if info['invalid_transition']:
            detail=info['invalid_transition']
            assert detail['reason']=='generalized_speed_envelope'
            assert abs(info['time']-2.74)<1e-9 and abs(env.base.data.time-2.76)<1e-9
            assert terminated and not truncated and reward==-20. and info['physical_fall'] is None
            np.testing.assert_array_equal(observation,previous)
            found=True
            break
        for key in expected:
            np.testing.assert_array_equal(getattr(env.base.data,key),expected[key][step+1])
    assert found
    report={'checkpoint_sha256':sha256(checkpoint),'passed':True,'valid_prefix_bit_identical':True,
            'accepted_physical_steps':info['steps'],'rejected':detail,
            'scope':'Training-only numerical failure envelope, not a biological speed limit or a revised fall criterion'}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
finally:
    env.close()
