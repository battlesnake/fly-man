"""Saved-state CPU parity, no native integration, GPU, labels or policy inference."""
import json
import unittest
from pathlib import Path
import mujoco
import numpy as np
import torch
from human_fly.free_mocap import physical_state, normalize
from human_fly.warp_observations import normalized_batch


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model=mujoco.MjModel.from_binary_path('artifacts/verification/free-root-20261104/model.mjb')
        prepared=Path('artifacts/verification/free-mocap-data-20261104')
        cls.keys=json.loads((prepared/'report.json').read_text())['key_body_ids']
        cls.pelvis=cls.model.body('pelvis').id
        with np.load(prepared/'normalization.npz') as a:cls.mean=a['mean'].copy();cls.var=a['var'].copy()
        folder=Path('artifacts/verification/full-recurrent-mobility-20261107/native')
        fields=('qpos','qvel','act','xpos','xmat','actuator_length','actuator_velocity')
        values={k:[] for k in fields};expected=[];commands=[]
        for name in ('continuous/initial','split-a/final','continuous/final'):
            d=mujoco.MjData(cls.model)
            with np.load(folder/(name+'.npz')) as a:
                mujoco.mj_setState(cls.model,d,a['integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_fwdPosition(cls.model,d);mujoco.mj_fwdVelocity(cls.model,d)
            cmd=np.asarray(json.loads((folder/(name+'.json')).read_text())['command'],dtype=np.float32)
            commands.append(cmd)
            for k in fields:values[k].append(getattr(d,k).copy())
            expected.append(np.r_[normalize(physical_state(cls.model,d,cls.keys),cls.mean,cls.var),cmd])
        cls.values={k:torch.tensor(np.asarray(v),dtype=torch.float32) for k,v in values.items()}
        cls.commands=torch.tensor(np.asarray(commands))
        cls.expected=np.asarray(expected)

    def build(self, values=None):
        return normalized_batch(self.values if values is None else values,self.keys,self.pelvis,
            torch.tensor(self.mean,dtype=torch.float32),torch.tensor(self.var,dtype=torch.float32),self.commands)

    def test_saved_state_parity_and_inputs_unmodified(self):
        before={k:v.clone() for k,v in self.values.items()}
        result=self.build()
        np.testing.assert_allclose(result.numpy(),self.expected,atol=2e-5,rtol=2e-5)
        for k,v in before.items():torch.testing.assert_close(self.values[k],v,rtol=0,atol=0)
        torch.testing.assert_close(result[:,-15:],self.commands,rtol=0,atol=0)

    def test_batch_worlds_do_not_mix(self):
        perm=torch.tensor([2,0,1])
        commands=self.commands[perm]
        result=normalized_batch({k:v[perm] for k,v in self.values.items()},self.keys,self.pelvis,
            torch.tensor(self.mean,dtype=torch.float32),torch.tensor(self.var,dtype=torch.float32),commands)
        torch.testing.assert_close(result,self.build()[perm],rtol=0,atol=0)

    def test_refuses_old_body_shape(self):
        values=dict(self.values,qpos=self.values['qpos'][:,:85])
        with self.assertRaises(ValueError):self.build(values)
