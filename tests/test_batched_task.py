import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from human_fly import batched_task
from human_fly.task_objective import reward,boundaries


class BatchedTaskTests(unittest.TestCase):
    def test_saved_native_rewards(self):
        root=Path('artifacts/verification/native-task-recorder-20261107')
        count=0
        for name in ('case-26-271','restored-26'):
            folder=root/name;data=folder/'transitions.npz'
            meta=json.loads((folder/'result.json').read_text())
            self.assertEqual(hashlib.sha256(data.read_bytes()).hexdigest(),meta['transitions_sha256'])
            with np.load(data,allow_pickle=False) as a:
                mechanics={k:torch.tensor(a['mechanics_after__'+k],dtype=torch.float64) for k in
                    ('com_velocity','angular_momentum','upright','pelvis_height')}
                total,terms=batched_task.reward(mechanics,torch.tensor(a['controls']),torch.tensor(a['command'][:,12:14]),torch.tensor(a['terminated']))
                np.testing.assert_allclose(total.numpy(),a['reward'],rtol=1e-6,atol=1e-7)
                for k,v in terms.items():np.testing.assert_allclose(v.numpy(),a['reward_terms__'+k],rtol=1e-6,atol=1e-7)
                count+=len(total)
        self.assertGreater(count,0)

    def test_reward_edges_world_isolation_and_invalid_refusal(self):
        m=dict(com_velocity=torch.tensor([[0.,0.,0.],[30.,-20.,1.]],dtype=torch.float64),
            angular_momentum=torch.tensor([[0.,0.,0.],[1000.,0.,0.]],dtype=torch.float64),
            upright=torch.tensor([1.1,-.1],dtype=torch.float64),pelvis_height=torch.tensor([.9,.4],dtype=torch.float64))
        c=torch.stack([torch.zeros(700),torch.ones(700)]).double();v=torch.tensor([[0.,0.],[-.5,.75]],dtype=torch.float64);f=torch.tensor([False,True])
        actual,_=batched_task.reward(m,c,v,f)
        expected=[reward({k:x[i].numpy() for k,x in m.items()},c[i].numpy(),v[i].numpy(),bool(f[i]))[0] for i in range(2)]
        np.testing.assert_allclose(actual.numpy(),expected,rtol=1e-12,atol=1e-12)
        perm=torch.tensor([1,0]);swapped,_=batched_task.reward({k:x[perm] for k,x in m.items()},c[perm],v[perm],f[perm]);torch.testing.assert_close(swapped,actual[perm])
        for bad in (float('nan'),1.01,-.01):
            cc=c.clone();cc[0,0]=bad
            with self.assertRaises(ValueError):batched_task.reward(m,cc,v,f)

    def test_boundaries_match_native_including_fall_at_horizon(self):
        f=torch.tensor([False,False,True,True]);t=torch.tensor([1,10,5,10]);h=torch.full((4,),10)
        a,b=batched_task.boundaries(f,t,h)
        self.assertEqual(list(zip(a.tolist(),b.tolist())),[boundaries(bool(x),int(y),10) for x,y in zip(f,t)])
        with self.assertRaises(ValueError):batched_task.boundaries(f,t+10,h)

    def test_gae_bootstraps_timeout_but_does_not_leak_episodes_or_worlds(self):
        r=torch.tensor([[1.,1.],[2.,2.],[3.,3.]]);v=torch.zeros_like(r);nv=r*10
        term=torch.zeros_like(r,dtype=torch.bool);trunc=term.clone();term[1,1]=True;trunc[0,0]=True
        adv,ret=batched_task.advantages(r,v,nv,term,trunc,1,1)
        torch.testing.assert_close(adv,torch.tensor([[11.,13.],[55.,2.],[33.,33.]]));torch.testing.assert_close(ret,adv)
        for i in range(2):
            solo,_=batched_task.advantages(r[:,i:i+1],v[:,i:i+1],nv[:,i:i+1],term[:,i:i+1],trunc[:,i:i+1],1,1)
            torch.testing.assert_close(solo[:,0],adv[:,i])
        with self.assertRaises(ValueError):batched_task.advantages(r,v,nv,term,term,1,1)
