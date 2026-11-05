"""Engineering-only native PPO wrapper with one real injected collapse."""
import sys
from unittest.mock import patch
import mujoco
from human_fly.native_recovery import NativeRecovery
from human_fly.vector_ppo import main


class InjectedCollector(NativeRecovery):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.test_calls=0

    def step(self,action):
        self.test_calls+=1
        if '--resume' not in sys.argv and self.test_calls==5:
            env=self.envs[0];model=env.base.model;data=env.base.data
            data.qpos[model.joint('pelvis_ty').qposadr[0]]=-.65
            data.qpos[model.joint('pelvis_list').qposadr[0]]=1.2
            data.qvel[:]=0.
            mujoco.mj_forward(model,data)
            result=super().step(action)
            assert result[2][0] and result[4][0]['training_collapse'] is not None
            assert result[4][0]['physical_fall'] is None
            return result
        return super().step(action)


if __name__=='__main__':
    with patch('human_fly.native_recovery.NativeRecovery',InjectedCollector):main()
