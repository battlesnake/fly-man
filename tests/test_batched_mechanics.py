"""Refresh three saved states only; zero integration or teacher/actor calls."""
import unittest
from pathlib import Path
import mujoco
import numpy as np
import torch
from human_fly.free_balance_features import BalanceFeatures
from human_fly.batched_mechanics import measurements

class MechanicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model=mujoco.MjModel.from_binary_path('artifacts/verification/free-root-20261104/model.mjb')
        helper=BalanceFeatures(model)
        root=Path('artifacts/verification/full-recurrent-mobility-20261107/native')
        fields=('xpos','geom_xpos','subtree_com','subtree_linvel','subtree_angmom')
        arrays={k:[] for k in fields}; expected=[]
        for name in ('continuous/initial','split-a/final','continuous/final'):
            data=mujoco.MjData(model)
            with np.load(root/(name+'.npz')) as saved:
                mujoco.mj_setState(model,data,saved['integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION)
            features=helper.sample(data)
            d=helper.data
            expected.append(dict(com=d.subtree_com[helper.root].copy(),com_velocity=d.subtree_linvel[helper.root].copy(),
                linear_momentum=helper.mass*d.subtree_linvel[helper.root],angular_momentum=d.subtree_angmom[helper.root].copy(),
                upright=features[-2],pelvis_height=features[-1]))
            for k in fields: arrays[k].append(getattr(d,k).copy())
        cls.args=dict(pelvis=helper.root,upper=helper.upper,floor=helper.floor,mass=helper.mass)
        cls.values={k:torch.tensor(np.asarray(v),dtype=torch.float32) for k,v in arrays.items()}
        cls.expected={k:np.asarray([r[k] for r in expected]) for k in expected[0]}

    def test_saved_native_parity_and_nonmutation(self):
        before={k:v.clone() for k,v in self.values.items()}
        actual=measurements(self.values,**self.args)
        for k,v in actual.items(): np.testing.assert_allclose(v.numpy(),self.expected[k],rtol=2e-5,atol=2e-5)
        for k,v in before.items(): torch.testing.assert_close(v,self.values[k],rtol=0,atol=0)
        actual['com'][0]=0
        torch.testing.assert_close(before['subtree_com'],self.values['subtree_com'],rtol=0,atol=0)

    def test_world_permutation_and_invalid_shapes(self):
        order=torch.tensor([2,0,1])
        first=measurements(self.values,**self.args)
        other=measurements({k:v[order] for k,v in self.values.items()},**self.args)
        for k in first: torch.testing.assert_close(other[k],first[k][order],rtol=0,atol=0)
        with self.assertRaises(ValueError): measurements(dict(self.values,subtree_angmom=self.values['subtree_angmom'][:1]),**self.args)

if __name__=='__main__': unittest.main()
