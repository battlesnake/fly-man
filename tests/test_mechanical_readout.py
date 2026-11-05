import io
import unittest
import numpy as np
from scipy import sparse
import torch
from human_fly.graph_policy import ConnectomePolicy
from human_fly.foot_feedback import fixed_projection
from human_fly.sensory import IMPACT_READOUT_VERSION,MECHANICAL_READOUT_VERSION,append_balance_observation
from human_fly.behavior_anchor import actor_parameters


class MechanicalReadoutTests(unittest.TestCase):
    def models(self,backend='compiled'):
        torch.manual_seed(71)
        matrix=sparse.csr_matrix(np.array([[0,0,0,0,0,0],[0,0,0,0,0,0],[0,0,0,0,0,0],
            [1,-.3,0,0,0,0],[.2,.8,-.1,0,0,0],[-.2,0,.9,0,0,0]],dtype=np.float32))
        config=dict(observation_dim=5,action_dim=10,rounds=1,input_nodes=[0,1,2],output_nodes=[3,4,5],backend=backend)
        parent=ConnectomePolicy(matrix,**config,balance_feature_version=IMPACT_READOUT_VERSION)
        with torch.no_grad():parent.impact_decoder.weight.normal_(0,.1)
        basis=torch.randn(10,8);basis=basis/(2*basis.norm(dim=1,keepdim=True))
        actor=ConnectomePolicy(matrix,**(config|{'observation_dim':48}),balance_feature_version=MECHANICAL_READOUT_VERSION,
            coordination_basis=basis,mechanical_projection=fixed_projection(3))
        loaded=actor.load_state_dict(parent.state_dict(),strict=False)
        self.assertEqual(set(loaded.missing_keys),{'coordinate_decoder.weight','coordination_basis','mechanical_projection'})
        self.assertFalse(loaded.unexpected_keys)
        return matrix,parent,actor

    def test_zero_parity_and_isolated_feedback(self):
        _,parent,actor=self.models();x=torch.cat([torch.randn(7,4),torch.rand(7,1),torch.randn(7,43).clamp(-5,5)],1)
        torch.testing.assert_close(actor(x),parent(x[:,:5].contiguous()),rtol=0,atol=0)
        with torch.no_grad():actor.coordinate_decoder.weight.normal_(0,.01)
        a=actor.coordinate_mean(x)
        other=x.clone();other[:,:5]=0
        torch.testing.assert_close(actor.coordinate_mean(other),a,rtol=0,atol=0)
        other=x.clone();other[:,5:]=0
        self.assertFalse(torch.equal(actor.coordinate_mean(other),a))
        torch.testing.assert_close(actor(x,True),parent(x[:,:5].contiguous(),True),rtol=0,atol=0)
        torch.testing.assert_close(actor.latent_actions(x),actor.coordinate_actions(x,actor.coordinate_mean(x)),rtol=0,atol=0)

    def test_only_new_head_updates_and_reload(self):
        matrix,_,actor=self.models();x=torch.cat([torch.randn(7,4),torch.rand(7,1),torch.randn(7,43).clamp(-5,5)],1)
        before={k:v.clone() for k,v in actor.state_dict().items()}
        trainable=actor_parameters(actor,'coordinate_decoder');optimizer=torch.optim.Adam(trainable,lr=.001)
        actor(x).square().mean().backward();optimizer.step()
        self.assertFalse(torch.equal(actor.coordinate_decoder.weight,before['coordinate_decoder.weight']))
        for k,v in before.items():
            if k!='coordinate_decoder.weight':torch.testing.assert_close(v,actor.state_dict()[k],rtol=0,atol=0)
        stream=io.BytesIO();torch.save({'config':actor.config,'state':actor.state_dict()},stream);stream.seek(0)
        saved=torch.load(stream,weights_only=True)
        clone=ConnectomePolicy(matrix,**saved['config'],input_nodes=[0,1,2],output_nodes=[3,4,5]);clone.load_state_dict(saved['state'])
        torch.testing.assert_close(actor(x),clone(x),rtol=0,atol=0)
        bad=dict(saved['state']);bad['mechanical_projection']=-bad['mechanical_projection']
        with self.assertRaises(ValueError):clone.load_state_dict(bad)

    def test_backends(self):
        _,_,full=self.models('full');_,_,compiled=self.models('compiled');compiled.load_state_dict(full.state_dict())
        with torch.no_grad():
            full.coordinate_decoder.weight.normal_(0,.002);compiled.load_state_dict(full.state_dict())
        x=torch.cat([torch.randn(7,4),torch.rand(7,1),torch.randn(7,43).clamp(-5,5)],1)
        for p in (full,compiled):actor_parameters(p,'coordinate_decoder');p(x).square().sum().backward()
        torch.testing.assert_close(full(x),compiled(x),rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(full.coordinate_decoder.weight.grad,compiled.coordinate_decoder.weight.grad,rtol=1e-4,atol=1e-6)

    def test_features_required_and_cue_layout(self):
        state={'measurement_version':'aligned-centroidal-v1'}
        body=np.zeros(3601,dtype=np.float32);f=np.arange(43,dtype=np.float32)/10
        x=append_balance_observation(body,state,MECHANICAL_READOUT_VERSION,impact_gate=.3,mechanical_feedback=f)
        self.assertEqual(x.shape,(3645,));np.testing.assert_array_equal(x[-43:],f);self.assertAlmostEqual(x[3601],.3)
        with self.assertRaises(ValueError):append_balance_observation(body,state,MECHANICAL_READOUT_VERSION,impact_gate=.3)
        with self.assertRaises(ValueError):append_balance_observation(body,state,MECHANICAL_READOUT_VERSION,impact_gate=.3,mechanical_feedback=f*100)


if __name__=='__main__':unittest.main()
