import io
import unittest
import numpy as np
from scipy import sparse
import torch
from human_fly.graph_policy import ConnectomePolicy
from human_fly.behavior_anchor import actor_parameters,soft_command_prior
from human_fly.sensory import IMPACT_READOUT_VERSION,STABILITY_READOUT_VERSION,append_balance_observation


class StabilityReadoutTests(unittest.TestCase):
    def models(self,backend='compiled'):
        torch.manual_seed(3021)
        matrix=sparse.csr_matrix(np.array([
            [0,0,0,0,0,0],[0,0,0,0,0,0],[0,0,0,0,0,0],
            [1,-.3,0,0,0,0],[.2,.8,-.1,0,0,0],[-.2,0,.9,0,0,0]],dtype=np.float32))
        config=dict(observation_dim=5,action_dim=3,rounds=1,input_nodes=[0,1,2],output_nodes=[3,4,5],backend=backend)
        parent=ConnectomePolicy(matrix,**config,balance_feature_version=IMPACT_READOUT_VERSION)
        with torch.no_grad():parent.impact_decoder.weight.normal_(0,.1)
        added=ConnectomePolicy(matrix,**config,balance_feature_version=STABILITY_READOUT_VERSION)
        result=added.load_state_dict(parent.state_dict(),strict=False)
        self.assertEqual(result.missing_keys,['stability_decoder.weight'])
        self.assertFalse(result.unexpected_keys)
        return matrix,parent,added

    def test_zero_conversion_and_unforced_feedback(self):
        _,parent,added=self.models()
        x=torch.cat([torch.randn(16,4),torch.rand(16,1)],1)
        for batch in (1,2,3,4,16):
            torch.testing.assert_close(added(x[:batch]),parent(x[:batch]),rtol=0,atol=0)
        with torch.no_grad():added.stability_decoder.weight.normal_(0,.02)
        x[:,-1]=0.
        self.assertFalse(torch.equal(added(x),parent(x)))
        torch.testing.assert_close(added(x,True),parent(x,True),rtol=0,atol=0)
        state={'measurement_version':'aligned-centroidal-v1'}
        np.testing.assert_array_equal(append_balance_observation(x[0,:4].numpy(),state,STABILITY_READOUT_VERSION,4,impact_gate=0.),x[0].numpy())

    def test_full_compiled_gradient_frozen_weights_and_reload(self):
        matrix,_,full=self.models('full');_,_,compiled=self.models()
        with torch.no_grad():full.stability_decoder.weight.normal_(0,.02)
        compiled.load_state_dict(full.state_dict())
        x=torch.cat([torch.randn(7,4),torch.rand(7,1)],1)
        old={k:v.clone() for k,v in compiled.state_dict().items()}
        for p in (full,compiled):
            actor_parameters(p,'stability_decoder');p(x).square().sum().backward()
        torch.testing.assert_close(full(x),compiled(x),rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(full.stability_decoder.weight.grad,compiled.stability_decoder.weight.grad,rtol=1e-4,atol=1e-6)
        torch.optim.Adam([compiled.stability_decoder.weight],lr=.001).step()
        self.assertFalse(torch.equal(old['stability_decoder.weight'],compiled.stability_decoder.weight))
        for key,value in old.items():
            if key!='stability_decoder.weight':torch.testing.assert_close(compiled.state_dict()[key],value,rtol=0,atol=0)
        stream=io.BytesIO();torch.save({'config':compiled.config,'state':compiled.state_dict()},stream);stream.seek(0)
        saved=torch.load(stream,weights_only=True)
        clone=ConnectomePolicy(matrix,**saved['config'],input_nodes=[0,1,2],output_nodes=[3,4,5]);clone.load_state_dict(saved['state'])
        torch.testing.assert_close(clone(x),compiled(x),rtol=0,atol=0)

    def test_soft_prior_scale_is_independent_of_command_count(self):
        for count in (3,138):
            target=torch.zeros(5,count);predicted=torch.full_like(target,.05,requires_grad=True)
            loss=soft_command_prior(predicted,target)
            self.assertAlmostEqual(float(loss),.01,places=7)
            loss.backward();self.assertTrue(torch.all(predicted.grad>0))
        with self.assertRaises(ValueError):soft_command_prior(torch.zeros(2,3),torch.zeros(3,2))


if __name__=='__main__':unittest.main()
