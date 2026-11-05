"""Engineering-only prefix PPO: one collapse and refusal of planner use in step."""
import json
import sys
from unittest.mock import patch
import mujoco
from human_fly.prefix_recovery import PrefixRecovery
from human_fly.vector_ppo import main


class InjectedPrefix(PrefixRecovery):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.test_calls=0
        (self.output.parent/'engineering-initializations.json').write_text(json.dumps({
            'records':self.records,'counters':self.counters()},indent=2)+'\n')

    def step(self,action):
        self.test_calls+=1;inject='--resume' not in sys.argv and self.test_calls==5
        if inject:
            env=self.envs[0];model=env.base.model;data=env.base.data
            data.qpos[model.joint('pelvis_ty').qposadr[0]]=-.65
            data.qpos[model.joint('pelvis_list').qposadr[0]]=1.2
            data.qvel[:]=0.;mujoco.mj_forward(model,data)
        with patch.object(self.prefix_student.policy,'latent_actions',side_effect=AssertionError('Initialization planner called during learner-controlled step')):
            result=super().step(action)
        if inject:
            assert result[2][0] and result[4][0]['training_collapse'] is not None
            assert result[4][0]['physical_fall'] is None
            (self.output.parent/'engineering-collapse.json').write_text(json.dumps({'injected':True,'learner_vector_step':5,
                'prefix_counters':self.counters(),'event':result[4][0]['training_collapse']},indent=2)+'\n')
        return result


if __name__=='__main__':
    with patch('human_fly.prefix_recovery.PrefixRecovery',InjectedPrefix):main()
