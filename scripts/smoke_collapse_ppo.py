"""Test-only PPO wrapper with one explicitly injected training collapse."""
import sys
from unittest.mock import patch
from human_fly.warp_recovery import WarpRecovery
from human_fly.warp_pacing import advance
from human_fly.vector_ppo import main


class InjectedCollector(WarpRecovery):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.test_calls=0

    def step(self,action):
        self.test_calls+=1
        if '--resume' not in sys.argv and self.test_calls==5:
            def injected(*args,**kwargs):
                advance(*args,**kwargs)
                with self.pacer.block():
                    qpos=self.wd.qpos.numpy();qvel=self.wd.qvel.numpy()
                    qpos[0,self.base.model.joint('pelvis_ty').qposadr[0]]=-.65
                    qpos[0,self.base.model.joint('pelvis_list').qposadr[0]]=1.2
                    qvel[0]=0.
                    self.wd.qpos.assign(qpos);self.wd.qvel.assign(qvel)
                    self.mjw.forward(self.wm,self.wd)
            with patch('human_fly.warp_recovery.advance',side_effect=injected):
                result=super().step(action)
            assert result[2][0] and result[4][0]['training_collapse'] is not None
            assert result[4][0]['physical_fall'] is None
            return result
        return super().step(action)


if __name__=='__main__':
    with patch('human_fly.vector_ppo.WarpRecovery',InjectedCollector):main()
