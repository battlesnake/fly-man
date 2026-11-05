"""Verify preservation targets and physical training parity before GPU learning."""
import json
from pathlib import Path
import subprocess
import sys

# Keep the test child's memory separate from this process's model imports.
subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],check=True)
import numpy as np
import torch

from human_fly.behavior_anchor import load_behavior_anchor,behavior_kl
from human_fly.imitation import Student
from human_fly.ppo import command_anchor_targets
from human_fly.recovery import RecoveryEnv


torch.set_num_threads(2)
root=Path('artifacts/fullbody/curriculum-preparation-20261031')
student=Student(Path('artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt'),backend='compiled')
x,y,metadata=load_behavior_anchor(root/'behavior-anchor.npz',3601,700)
y=command_anchor_targets(y,student.policy.config['muscle_groups'])
worst=total=0.
with torch.no_grad():
    for start in range(0,len(x),32):
        prediction=student.policy.latent_actions(x[start:start+32])
        target=y[start:start+32]
        worst=max(worst,float((prediction-target).abs().max()))
        total+=float(behavior_kl(prediction,target,.01))*len(prediction)
assert worst<1e-5,(worst,'Initializer must match its own stored actions')
assert total/len(x)<1e-6
assert not ({e['seed'] for e in metadata['episodes']} & (set(range(100,110))|set(range(1000,1020))))
config=next(s['config'] for s in json.loads(Path('configs/fullbody-curriculum-calibration.json').read_text()) if s['name']=='sequence-0.02')
env=RecoveryEnv(config,16,invalid_mode='terminal',speed_limit=1000)
try:
    obs=env.reset(100)
    with np.load(root/'calibration/sequence-0.02/seed-100/traces.npz') as trace:
        for i in range(80):
            action,_=student.predict(obs)
            obs,reward,terminated,truncated,info=env.step(action)
            assert not terminated and not truncated
            for key in ('qpos','qvel','act'):
                np.testing.assert_array_equal(getattr(env.base.data,key),trace[key][i+1])
        actual=env.pulse_evidence()
        expected=trace['external_force'][:80,1]
        assert len(actual)==1
        assert actual[0]['valid_intervals']==int(np.count_nonzero(np.linalg.norm(expected,axis=1)))
        np.testing.assert_allclose(actual[0]['impulse_world_newton_seconds'],expected.sum(axis=0)*.02,atol=1e-12)
finally:
    env.close()
report={'passed':True,'anchor_rows':len(x),'initializer_max_action_error':worst,
        'initializer_mean_behavior_kl':total/len(x),'physical_training_prefix_steps':80,
        'physical_training_prefix':'qpos/qvel/act bit-identical to evaluation recorder',
        'applied_pulses':actual,'scope':'Learning infrastructure verification; no recovery improvement claim'}
(root/'learning-check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
