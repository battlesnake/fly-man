"""Test-only PPO wrapper: one deliberate numerical terminal before checkpointing."""
import sys
from unittest.mock import patch
import numpy as np
from human_fly.warp_recovery import WarpRecovery
from human_fly.vector_ppo import main


class InjectedCollector(WarpRecovery):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.test_calls=0

    def step(self,action):
        self.test_calls+=1
        if '--resume' not in sys.argv and self.test_calls==5:
            with self.pacer.block():
                qpos=self.wd.qpos.numpy();qpos[0,:]=np.nan;self.wd.qpos.assign(qpos)
        return super().step(action)


if __name__=='__main__':
    with patch('human_fly.vector_ppo.WarpRecovery',InjectedCollector):main()
