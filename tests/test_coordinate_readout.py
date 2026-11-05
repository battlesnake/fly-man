import io
import unittest
import numpy as np
from scipy import sparse
import torch
from human_fly.graph_policy import ConnectomePolicy
from human_fly.behavior_anchor import actor_parameters
from human_fly.sensory import IMPACT_READOUT_VERSION,COORDINATE_READOUT_VERSION
from human_fly.ppo import gaussian_log_prob


class CoordinateTests(unittest.TestCase):
    def models(self,backend='compiled'):
        torch.manual_seed(3711)
        matrix=sparse.csr_matrix(np.array([[0,0,0,0,0,0],[0,0,0,0,0,0],[0,0,0,0,0,0],
            [1,-.3,0,0,0,0],[.2,.8,-.1,0,0,0],[-.2,0,.9,0,0,0]],dtype=np.float32))
        config=dict(observation_dim=5,action_dim=20,rounds=1,input_nodes=[0,1,2],output_nodes=[3,4,5],backend=backend,
            muscle_groups=[[2*i,2*i+1] for i in range(10)])
        parent=ConnectomePolicy(matrix,**config,balance_feature_version=IMPACT_READOUT_VERSION)
        with torch.no_grad():parent.impact_decoder.weight.normal_(0,.1)
        basis=torch.randn(10,8);basis=basis/(2*basis.norm(dim=1,keepdim=True))
        added=ConnectomePolicy(matrix,**config,balance_feature_version=COORDINATE_READOUT_VERSION,coordination_basis=basis)
        r=added.load_state_dict(parent.state_dict(),strict=False)
        self.assertEqual(set(r.missing_keys),{'coordination_basis','coordinate_decoder.weight'})
        self.assertFalse(r.unexpected_keys)
        return matrix,parent,added

    def test_zero_and_nonzero_graph_feedback(self):
        _,parent,added=self.models();x=torch.cat([torch.randn(16,4),torch.rand(16,1)],1)
        for n in (1,2,3,4,16):torch.testing.assert_close(added(x[:n]),parent(x[:n]),rtol=0,atol=0)
        with torch.no_grad():added.coordinate_decoder.weight.normal_(0,.02)
        x[:,-1]=0
        self.assertFalse(torch.equal(added(x),parent(x)))
        torch.testing.assert_close(added(x,True),parent(x,True),rtol=0,atol=0)
        torch.testing.assert_close(added.latent_actions(x),added.coordinate_actions(x,added.coordinate_mean(x)),rtol=0,atol=0)

    def test_transform_and_raw_likelihood(self):
        _,parent,p=self.models();x=torch.cat([torch.randn(11,4),torch.rand(11,1)],1)
        raw=torch.randn(11,8)*.2;base=parent.latent_actions(x)
        actual=p.coordinate_actions(x,raw)
        expected=np.clip(base.detach().numpy()+np.clip(np.clip(raw.numpy(),-.08,.08)@p.coordination_basis.numpy().T,-.1,.1),-1,1)
        np.testing.assert_allclose(actual.detach().numpy(),expected,rtol=0,atol=1e-7)
        self.assertEqual(p.expand_actions(actual).shape,(11,20))
        self.assertTrue(torch.all((actual>=-1)&(actual<=1)))
        mean=torch.zeros_like(raw)
        expected_lp=torch.distributions.Normal(mean,.02).log_prob(raw).sum(-1)
        torch.testing.assert_close(gaussian_log_prob(raw,mean,.02),expected_lp,rtol=1e-6,atol=1e-5)
        self.assertFalse(torch.equal(gaussian_log_prob(raw,mean,.02),gaussian_log_prob(raw.clamp(-.08,.08),mean,.02)))
        with self.assertRaises(ValueError):p.coordinate_actions(x,raw[:,:7])
        raw[0,0]=float('nan')
        with self.assertRaises(ValueError):p.coordinate_actions(x,raw)

    def test_gradient_frozen_basis_and_serialization(self):
        matrix,_,full=self.models('full');_,_,compiled=self.models()
        with torch.no_grad():full.coordinate_decoder.weight.normal_(0,.002)
        compiled.load_state_dict(full.state_dict());x=torch.cat([torch.randn(7,4),torch.rand(7,1)],1)
        old={k:v.clone() for k,v in compiled.state_dict().items()}
        for p in (full,compiled):
            actor_parameters(p,'coordinate_decoder');p(x).square().sum().backward()
        torch.testing.assert_close(full(x),compiled(x),rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(full.coordinate_decoder.weight.grad,compiled.coordinate_decoder.weight.grad,rtol=1e-4,atol=1e-6)
        torch.optim.Adam([compiled.coordinate_decoder.weight],lr=.001).step()
        self.assertFalse(torch.equal(old['coordinate_decoder.weight'],compiled.coordinate_decoder.weight))
        for k,v in old.items():
            if k!='coordinate_decoder.weight':torch.testing.assert_close(v,compiled.state_dict()[k],rtol=0,atol=0)
        stream=io.BytesIO();torch.save({'config':compiled.config,'state':compiled.state_dict()},stream);stream.seek(0)
        saved=torch.load(stream,weights_only=True)
        clone=ConnectomePolicy(matrix,**saved['config'],input_nodes=[0,1,2],output_nodes=[3,4,5]);clone.load_state_dict(saved['state'])
        torch.testing.assert_close(clone(x),compiled(x),rtol=0,atol=0)
        bad=dict(saved['state']);bad['coordination_basis']=bad['coordination_basis']*-.9
        with self.assertRaises(ValueError):clone.load_state_dict(bad)


if __name__=='__main__':unittest.main()
