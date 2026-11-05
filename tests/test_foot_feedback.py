import unittest
import numpy as np
from scipy import sparse
import torch
from human_fly.graph_policy import ConnectomePolicy
from human_fly.foot_feedback import fixed_projection,graph_feedback_features


class FootFeedbackTests(unittest.TestCase):
    def models(self):
        matrix=sparse.csr_matrix(np.asarray([[0,0,0,0,0,0],[0,0,0,0,0,0],[0,0,0,0,0,0],
            [1,-.3,0,.1,0,0],[.2,.8,-.1,0,.1,0],[-.2,0,.9,0,0,.1]],dtype=np.float32))
        config=dict(observation_dim=4,action_dim=2,rounds=2,input_nodes=[0,1,2],output_nodes=[3,4,5])
        torch.manual_seed(42)
        full=ConnectomePolicy(matrix,**config,backend='full')
        compiled=ConnectomePolicy(matrix,**config,backend='compiled');compiled.load_state_dict(full.state_dict())
        return full,compiled

    def test_hook_reference_and_backends(self):
        full,compiled=self.models();features=torch.randn(4,43).clamp(-5,5)
        projection=torch.from_numpy(fixed_projection(3));x=torch.randn(4,4)
        values=[]
        for p in (full,compiled):
            before={k:v.clone() for k,v in p.state_dict().items()}
            legacy=p(x).detach().clone()
            handle=p.encoder.register_forward_hook(lambda module,args,out:features@projection.T)
            try:reference=p.graph_features(x)
            finally:handle.remove()
            actual=graph_feedback_features(p,features,projection)
            torch.testing.assert_close(actual,reference,rtol=0,atol=0)
            torch.testing.assert_close(p(x),legacy,rtol=0,atol=0)
            self.assertEqual(torch.count_nonzero(graph_feedback_features(p,features,projection,silence=True)),0)
            self.assertTrue(all(torch.equal(v,p.state_dict()[k]) for k,v in before.items()))
            values.append(actual)
        torch.testing.assert_close(values[0],values[1],rtol=1e-5,atol=1e-6)

    def test_signals_use_graph_edges(self):
        _,p=self.models();projection=torch.from_numpy(fixed_projection(3))
        a=torch.zeros(1,43);b=a.clone();b[0,0]=1
        self.assertFalse(torch.equal(graph_feedback_features(p,a,projection),graph_feedback_features(p,b,projection)))
        # Remove graph transmission entirely: both inputs must now have identical output.
        for level in range(p.rounds):
            operator=getattr(p,f'operator_{level}')
            operator.values().zero_()
        torch.testing.assert_close(graph_feedback_features(p,a,projection),graph_feedback_features(p,b,projection),rtol=0,atol=0)

    def test_invalid_features_refused(self):
        _,p=self.models();projection=torch.from_numpy(fixed_projection(3))
        for x in (torch.zeros(1,42),torch.full((1,43),float('nan')),torch.full((1,43),6.)):
            with self.assertRaises(ValueError):graph_feedback_features(p,x,projection)
        with self.assertRaises(ValueError):graph_feedback_features(p,torch.zeros(1,43),projection[:,:42])
        with self.assertRaises(ValueError):fixed_projection(0)


if __name__=='__main__':unittest.main()
