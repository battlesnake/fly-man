import json
from pathlib import Path
import unittest

import numpy as np
from scipy import sparse
import torch

from human_fly.common_students import CommonStudent,tensor_differences


class CommonStudents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        # Directed cyclic fixture, each node has positive and negative incoming links.
        cls.matrix=sparse.csr_matrix((np.tile([.4,-.2],16),
            (np.repeat(np.arange(16),2),np.array([[(i+1)%16,(i+5)%16] for i in range(16)]).ravel())),shape=(16,16))

    def make(self,kind,arithmetic='sparse'):
        return CommonStudent(kind,self.groups,np.zeros(2289),np.ones(2289),seed=61,
            matrix=self.matrix,graph_arithmetic=arithmetic,graph_inputs=4,graph_outputs=3,
            mlp_widths=(16,8),hidden=8)

    def test_causal_sequence_matches_stream_and_reset(self):
        x=torch.randn(2,7,2304,generator=torch.Generator().manual_seed(71))
        for kind in ('mlp','gru','graph'):
            actor=self.make(kind);whole,_=actor.sequence(x);state=None;rows=[]
            for tick in range(7):
                y,state=actor.step(x[:,tick],state);rows.append(y)
            torch.testing.assert_close(torch.stack(rows,1),whole,rtol=1e-5,atol=1e-6)
            changed=x.clone();changed[:,4:]+=2
            other,_=actor.sequence(changed)
            torch.testing.assert_close(other[:,:4],whole[:,:4],rtol=0,atol=0)
            if kind=='gru':
                reset,_=actor.step(x[:,0],state,reset=torch.ones(2,dtype=torch.bool))
                fresh,_=actor.step(x[:,0])
                torch.testing.assert_close(reset,fresh,rtol=0,atol=0)

    def test_dense_graph_preserves_outputs_and_gradients(self):
        a,b=self.make('graph'),self.make('graph','dense');b.load_state_dict(a.state_dict())
        x=torch.randn(2,3,2304,generator=torch.Generator().manual_seed(72))
        y,_=a.sequence(x);z,_=b.sequence(x)
        torch.testing.assert_close(y,z,rtol=1e-5,atol=1e-6)
        y.square().mean().backward();z.square().mean().backward()
        for (_,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
            torch.testing.assert_close(p.grad,q.grad,rtol=2e-4,atol=1e-6)

    def test_graph_silence_removes_input_dependence(self):
        actor=self.make('graph')
        x=torch.randn(2,3,2304,generator=torch.Generator().manual_seed(73))
        y,_=actor.sequence(x,silence_graph=True)
        z,_=actor.sequence(x+1,silence_graph=True)
        torch.testing.assert_close(y,z,rtol=0,atol=0)
        normal,_=actor.sequence(x)
        self.assertGreater(float((normal-y).abs().max()),1e-5)

    def test_group_outputs_and_no_global_rng_mutation(self):
        before=torch.get_rng_state().clone()
        actor=self.make('mlp')
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        y,_=actor.step(torch.zeros(1,2304))
        for group in self.groups:
            torch.testing.assert_close(y[:,group],y[:,group[:1]].expand(-1,len(group)),rtol=0,atol=0)
        self.assertLessEqual(float(y.abs().max()),1.)

    def test_continuation_failure_has_tensor_path_and_error(self):
        a={'optimizer':{'moment':torch.tensor([1.,2.])}}
        b={'optimizer':{'moment':torch.tensor([1.,2.25])}}
        report=tensor_differences(a,b)
        self.assertEqual(report,[dict(path='root.optimizer.moment',reason='values',unequal=1,
                                      maximum_absolute_error=.25,finite=True)])
        self.assertEqual(tensor_differences(a,a),[])
