"""Check opt-in physical observations/reward preserve native transitions."""
import json
from pathlib import Path
import sys
import numpy as np
from human_fly.recovery import RecoveryEnv
from human_fly.biomechanics import FEATURE_SIZE
from human_fly.stage0 import sha256


output=Path(sys.argv[1]);output.mkdir(parents=True,exist_ok=False)
source=Path('artifacts/fullbody/teacher-rescue-20261031/teacher/calm/seed-400/traces.npz')
with np.load(source) as trace:actions=trace['policy_action'][:100].copy()
config={'push':{'location':'right_upper_arm','force_world_newtons':[0,50,0],'start_seconds':1.,'duration_seconds':.1}}
env=RecoveryEnv(config,horizon=3.,biomechanical=True)
try:
    observations=[];states=[];rewards=[];features=[]
    initial=env.reset(400)
    for action in actions:
        obs,reward,terminated,truncated,info=env.step(action)
        assert not terminated and not truncated and info['invalid_transition'] is None
        critic=env.critic_observation(obs)
        assert critic.shape==(len(obs)+FEATURE_SIZE,) and np.isfinite(critic).all()
        np.testing.assert_array_equal(critic[:len(obs)],obs)
        observations.append(obs.copy());states.append(env.base.data.qpos.copy());rewards.append(reward);features.append(critic[-FEATURE_SIZE:])
    env.biomechanical=False;env.aligned_sampler=None
    np.testing.assert_array_equal(initial,env.reset(400))
    for i,action in enumerate(actions):
        obs,reward,terminated,truncated,info=env.step(action)
        np.testing.assert_array_equal(obs,observations[i]);np.testing.assert_array_equal(env.base.data.qpos,states[i])
        np.testing.assert_array_equal(env.critic_observation(obs),obs)
    report={'frames':len(actions),'source':str(source),'source_sha256':sha256(source),
        'bit_identical_actor_observations_and_positions':True,'critic_extra_features':FEATURE_SIZE,
        'minimum_new_reward':min(rewards),'maximum_new_reward':max(rewards),
        'maximum_absolute_critic_feature':float(np.max(np.abs(features))),
        'scope':'Same replayed teacher commands under matched physical push; no learning or closed-loop recovery claim.'}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
finally:env.close()
