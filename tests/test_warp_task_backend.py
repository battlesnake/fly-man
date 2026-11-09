"""Synthetic orchestration/physical-rule tests; zero simulation or policy calls."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import numpy as np
import torch

from human_fly.batched_falls import BatchedFalls
from human_fly.batched_collector import Frontier,PolicyOutput,collect
from human_fly.disturbances import FallMonitor
from human_fly.warp_task_backend import WarpTaskBackend


class FallTests(unittest.TestCase):
    def test_native_duration_and_interruption(self):
        names={'head_neck':2,'thoracic1':1,'floor':0,'r_pelvis':1,'l_pelvis':2,'sacrum':3,'skull':4}
        model=NS(body=lambda s:NS(id=names[s]),geom=lambda s:NS(id=names[s],name=s))
        d=NS(xpos=np.zeros((3,3)),contact=[],time=0.)
        native=FallMonitor(NS(model=model,data=d,pelvis_id=0))
        batched=BatchedFalls(1,'cpu',floor=0,fall_geoms=(1,2,3,4))
        # Interrupt the first low interval; the second lasts exactly12 intervals.
        for tick in range(25):
            low=tick!=10
            d.time=tick*.02;d.xpos[0]=[0,0,.5 if low else .8]
            d.xpos[1]=d.xpos[0]+([1,0,0] if low else [0,0,1])
            native.sample()
            actual=batched.sample(torch.tensor([d.xpos[0,2]]),torch.tensor([0. if low else 1.]),
                torch.tensor([tick]),torch.empty(0,dtype=torch.int32),torch.empty((0,2),dtype=torch.int32),0)
            self.assertEqual(bool(actual[0]),native.first is not None)
            self.assertEqual(bool(actual[0]),tick>=23)

    def test_contact_holes_and_selective_reset(self):
        monitor=BatchedFalls(3,'cpu',floor=0,fall_geoms=(1,2,3,4))
        args=(torch.tensor([.8,.8,.8]),torch.ones(3),torch.tensor([1,1,1]),
              torch.tensor([-1,2,1,0]),torch.tensor([[0,1],[1,0],[0,9],[0,1]]),3)
        self.assertEqual(monitor.sample(*args).tolist(),[False,False,True])
        monitor.reset(torch.tensor([0]));self.assertTrue(monitor.fallen[2])
        monitor.reset(torch.tensor([2]));self.assertFalse(monitor.fallen.any())

    def test_immediate_height_and_invalid_sample(self):
        monitor=BatchedFalls(1,'cpu',floor=0,fall_geoms=(1,))
        tail=(torch.ones(1),torch.zeros(1,dtype=torch.int64),torch.empty(0,dtype=torch.int64),torch.empty((0,2),dtype=torch.int64),0)
        self.assertTrue(monitor.sample(torch.tensor([.399]),*tail)[0])
        with self.assertRaises(ValueError):monitor.sample(torch.tensor([float('nan')]),*tail)

    def test_invalid_occupied_owner_refused_but_unused_payload_ignored(self):
        monitor=BatchedFalls(1,'cpu',floor=0,fall_geoms=(1,))
        args=(torch.ones(1),torch.ones(1),torch.zeros(1,dtype=torch.int64),
              torch.tensor([2]),torch.tensor([[0,1]]))
        self.assertFalse(monitor.sample(*args,0).any())
        with self.assertRaisesRegex(ValueError,'contact owner'):monitor.sample(*args,1)


class BackendTests(unittest.TestCase):
    def fixture(self):
        n=2
        d=NS(nworld=n,ctrl=torch.zeros(n,700),qpos=torch.zeros(n,86),qvel=torch.zeros(n,85),
             qacc=torch.zeros(n,85),act=torch.zeros(n,700),time=torch.zeros(n),
             xfrc_applied=torch.zeros(n,3,6),qfrc_applied=torch.zeros(n,85),
             overflow=torch.zeros(n,dtype=torch.bool),xpos=torch.zeros(n,3,3),
             nacon=torch.tensor([0]),contact=NS(worldid=torch.tensor([-1]),geom=torch.tensor([[0,1]])))
        d.xpos[:,0,2]=.8
        calls=[]
        def step(model,data):
            calls.append('step');data.time+=.002;data.qpos[:,0]+=.1
        def refresh(b):
            obs=b.data.qpos[:,:2].clone()
            mechanics=dict(com_velocity=torch.zeros(n,3),angular_momentum=torch.zeros(n,3),
                           upright=torch.ones(n),pelvis_height=torch.full((n,),.8))
            return obs,mechanics
        def reset(indices,choices):
            calls.append(('reset',indices.tolist(),choices.tolist()))
            d.qpos[indices]=0;d.time[indices]=0
        wp=NS(synchronize=lambda:None,to_torch=lambda x:x)
        mjw=NS(step=step)
        patcher=patch.object(WarpTaskBackend,'_refresh',refresh);patcher.start();self.addCleanup(patcher.stop)
        backend=WarpTaskBackend(wp,mjw,NS(opt=NS(timestep=torch.tensor([.002]))),d,NS(reset=reset),
            key_ids=list(range(6)),pelvis=0,upper=1,floor=0,fall_geoms=(1,),mass=70.,
            mean=torch.zeros(2289),variance=torch.ones(2289),commands=torch.zeros(n,15),
            horizons=torch.tensor([1,3]),choose_templates=lambda indices:torch.zeros_like(indices))
        return backend,d,calls

    def test_collector_actual_next_value_then_selective_reset(self):
        b,d,calls=self.fixture()
        policy=lambda obs,memory:PolicyOutput(torch.full((2,700),.1),torch.zeros(2),obs[:,0])
        state=Frontier(b.observation,torch.zeros(2,dtype=torch.int64),torch.zeros(2,dtype=torch.int64))
        r=collect(state,steps=2,action_size=700,max_retained_bytes=100000,
                  policy=policy,value_fn=lambda obs:obs[:,0],backend=b)
        torch.testing.assert_close(r.data['next_value'],torch.tensor([[1.,1.],[1.,2.]]))
        self.assertEqual(r.data['truncated'].tolist(),[[True,False],[True,False]])
        self.assertEqual(r.frontier.ticks.tolist(),[0,2])
        self.assertEqual(r.frontier.episode_ids.tolist(),[2,0])
        self.assertEqual([x for x in calls if isinstance(x,tuple)],[('reset',[0],[0]),('reset',[0],[0])])
        self.assertEqual(b.completed_substeps,40)

    def test_partial_step_failure_is_latched_and_counted(self):
        b,d,calls=self.fixture()
        def fail(model,data):
            data.qpos[0,0]+=1
            raise RuntimeError('Injected integration failure')
        b.mjw.step=fail
        with self.assertRaisesRegex(RuntimeError,'Injected'):b.step(torch.zeros(2,700))
        self.assertEqual((b.attempted_substeps,b.completed_substeps),(2,0))
        with self.assertRaisesRegex(RuntimeError,'previously'):b.step(torch.zeros(2,700))
        self.assertEqual(float(d.qpos[0,0]),1.)

    def test_refuse_next_step_without_reset_and_invalid_action(self):
        b,d,calls=self.fixture()
        b.step(torch.zeros(2,700))
        with self.assertRaisesRegex(ValueError,'unreset'):b.step(torch.zeros(2,700))
        self.assertEqual(b.attempted_substeps,20)
        b,d,calls=self.fixture()
        with self.assertRaises(ValueError):b.step(torch.full((2,700),1.1))
        self.assertEqual(b.attempted_substeps,0)


if __name__=='__main__':unittest.main()
