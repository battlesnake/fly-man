"""Current kinematic features on private data; no stepping or future information."""
from pathlib import Path

import mujoco
import numpy as np

from human_fly.foot_feedback import FootFeedbackSampler

BODY = Path('artifacts/verification/free-root-20261104/model.mjb')
FEATURE_VERSION = 'current-body-foot-position-velocity-gap-v1'


class PredictorFeet:
    def __init__(self):
        self.model = mujoco.MjModel.from_binary_path(str(BODY))
        self.data = mujoco.MjData(self.model)
        self.sampler = FootFeedbackSampler(self.model)
        self.pelvis = self.model.body('pelvis').id
        self.bodies = [[self.model.body(n+'_'+s).id for n in ('calcn','toes')]
                       for s in ('r','l')]
        self.jacobian = np.empty((3,self.model.nv))

    def __call__(self, qpos, qvel):
        if np.shape(qpos)!=(86,) or np.shape(qvel)!=(85,):
            raise ValueError('Qualified quaternion body state required')
        d,m=self.data,self.model
        d.qpos[:]=qpos;d.qvel[:]=qvel
        mujoco.mj_fwdPosition(m,d);mujoco.mj_fwdVelocity(m,d)
        foot=self.sampler.physical(d,expected_time=float(d.time))
        result=[]
        for side,bodies in enumerate(self.bodies):
            for body in bodies:
                result.extend(d.xpos[body]-d.xpos[self.pelvis])
            for body in bodies:
                mujoco.mj_jacBody(m,d,self.jacobian,None,body)
                result.extend(self.jacobian@d.qvel)
            result.extend(foot[side*4:side*4+2])
        result=np.asarray(result,dtype=np.float32)
        if result.shape!=(28,) or not np.isfinite(result).all():
            raise ValueError('Invalid current foot features')
        return result
