import io
import unittest
import numpy as np
from scipy import sparse
import torch

from human_fly.behavior_anchor import actor_parameters
from human_fly.graph_policy import ConnectomePolicy
from human_fly.sensory import BALANCE_ACTOR_VERSION, IMPACT_ACTOR_VERSION, FEATURE_SIZE, append_balance_observation


class SensoryTests(unittest.TestCase):
    def models(self, backend='compiled',version=BALANCE_ACTOR_VERSION):
        torch.manual_seed(39)
        matrix=sparse.csr_matrix(np.array([[0.,0.,0.,0.,0.,0.], [0.,0.,0.,0.,0.,0.],
            [0.,0.,0.,0.,0.,0.], [1.,-.3,0.,0.,0.,0.], [.2,.8,-.1,0.,0.,0.],
            [-.2,0.,.9,0.,0.,0.]],dtype=np.float32))
        args=dict(observation_dim=4,action_dim=3,rounds=1,input_nodes=[0,1,2],output_nodes=[3,4,5],backend=backend)
        parent=ConnectomePolicy(matrix,**args)
        added=ConnectomePolicy(matrix,**{**args,'observation_dim':4+FEATURE_SIZE,'balance_feature_version':version})
        result=added.load_state_dict(parent.state_dict(),strict=False)
        self.assertEqual(result.missing_keys,['balance_encoder.weight']);self.assertEqual(result.unexpected_keys,[])
        return matrix,args,parent,added

    def test_zero_projection_preserves_parent_and_only_projection_updates(self):
        _,_,parent,added=self.models()
        x=torch.randn(11,4);augmented=torch.cat([x,torch.randn(11,FEATURE_SIZE)],dim=1)
        torch.testing.assert_close(added(augmented),parent(x),rtol=0,atol=0)
        before={k:v.clone() for k,v in added.state_dict().items()}
        optimizer=torch.optim.Adam(actor_parameters(added,'balance_encoder'),lr=.001)
        added(augmented).square().mean().backward();optimizer.step()
        self.assertGreater(float(added.balance_encoder.weight.grad.abs().sum()),0.)
        self.assertFalse(torch.equal(before['balance_encoder.weight'],added.balance_encoder.weight))
        for name,value in added.state_dict().items():
            if name!='balance_encoder.weight':torch.testing.assert_close(value,before[name],rtol=0,atol=0)
        self.assertIsNone(added.encoder.weight.grad);self.assertIsNone(added.decoder.weight.grad)

    def test_compiled_and_full_projection_gradients_agree(self):
        _,_,_,full=self.models('full');_,_,_,compiled=self.models('compiled')
        with torch.no_grad():full.balance_encoder.weight.normal_(0,.1)
        compiled.load_state_dict(full.state_dict())
        x=torch.randn(7,4+FEATURE_SIZE)
        a,b=full(x),compiled(x)
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        a.square().sum().backward();b.square().sum().backward()
        torch.testing.assert_close(full.balance_encoder.weight.grad,compiled.balance_encoder.weight.grad,rtol=1e-4,atol=1e-6)

    def test_arbitrary_impact_encoder_weights_cannot_change_zero_cue_actions(self):
        _,_,parent,added=self.models(version=IMPACT_ACTOR_VERSION)
        with torch.no_grad():added.balance_encoder.weight.normal_(0,3.)
        x=torch.randn(16,4);zero=torch.cat([x,torch.zeros(16,FEATURE_SIZE)],dim=1)
        for n in (1,2,3,4,16):torch.testing.assert_close(added(zero[:n]),parent(x[:n]),rtol=0,atol=0)
        active=torch.cat([x,torch.randn(16,FEATURE_SIZE)],dim=1)
        self.assertFalse(torch.equal(added(active),parent(x)))
        torch.testing.assert_close(added(active,True),added(zero,True),rtol=0,atol=0)

    def test_new_signals_have_no_readout_bypass(self):
        _,_,_,model=self.models()
        with torch.no_grad():model.balance_encoder.weight.normal_(0,.2)
        x=torch.randn(5,4+FEATURE_SIZE);changed=x.clone();changed[:,4:]+=2.
        self.assertFalse(torch.equal(model(x),model(changed)))
        torch.testing.assert_close(model(x,True),model(changed,True),rtol=0,atol=0)

    def test_state_round_trip_and_incompatible_version_refusal(self):
        matrix,args,parent,model=self.models()
        stream=io.BytesIO();torch.save({'config':model.config,'weights':model.state_dict()},stream);stream.seek(0)
        saved=torch.load(stream,weights_only=True)
        loaded=ConnectomePolicy(matrix,**saved['config'],input_nodes=[0,1,2],output_nodes=[3,4,5])
        loaded.load_state_dict(saved['weights'])
        x=torch.randn(9,4+FEATURE_SIZE)
        torch.testing.assert_close(loaded(x),model(x),rtol=0,atol=0)
        with self.assertRaises(ValueError):ConnectomePolicy(matrix,**args,balance_feature_version='unknown')
        with self.assertRaises(ValueError):model(x[:,:4])
        with self.assertRaises(ValueError):actor_parameters(parent,'balance_encoder')

    def test_resume_accepts_implicit_alignment_and_rejects_changed_actor_inputs(self):
        from human_fly.sensory import validate_recorded_features
        legacy={'observation_dim':3601}
        validate_recorded_features({},legacy)
        config={'observation_dim':3636,'balance_feature_version':BALANCE_ACTOR_VERSION}
        metrics={'aligned_measurement_version':'aligned-centroidal-v1',
            'actor_balance_feature_version':BALANCE_ACTOR_VERSION,'policy_observation_count':3636}
        validate_recorded_features(metrics,config,False)
        validate_recorded_features(metrics,config,True)
        for change in ({'policy_observation_count':3601},{'actor_balance_feature_version':None},
                       {'aligned_measurement_version':None},{'aligned_measurement_version':'unknown'}):
            with self.assertRaises(ValueError):validate_recorded_features({**metrics,**change},config)
        with self.assertRaises(ValueError):validate_recorded_features(metrics,legacy)

    def test_feature_normalization_is_separate_and_critic_does_not_duplicate(self):
        from human_fly.recovery import RecoveryEnv
        state={'measurement_version':'aligned-centroidal-v1', 'com_world':[0.,0.,1.],
            'com_velocity_world':[1.,.2,0.], 'whole_body_angular_momentum':[0.,0.,0.],
            'pelvis_angular_velocity_world':[0.,0.,0.], 'upright_cosine':1.,'pelvis_height':1.,'heading_radians':0.,
            'feet':{side:{'position_world':[0.,y,0.],'clearance_m':0.,'normal_force_newtons':300.} for side,y in [('r',-.1),('l',.1)]},
            'contact_solver':{'centre_of_pressure_world_m':None},
            'targets':{'mass_kg':60.,'braking_distance_to_last_contact_hull_m':None,'braking_cmp_offset_from_com_xy_m':[0.,.03]},
            'angular_by_region_kg_m2_s':{'right-arm':[0.,0.,0.],'left-arm':[0.,0.,0.],'trunk-head-pelvis':[0.,0.,0.]}}
        base=np.arange(4,dtype=np.float32)
        x=append_balance_observation(base,state,BALANCE_ACTOR_VERSION,base_size=4)
        np.testing.assert_array_equal(x[:4],base);self.assertAlmostEqual(float(x[5]),.2)
        self.assertIs(append_balance_observation(base,None,None),base)
        with self.assertRaises(ValueError):append_balance_observation(base,None,BALANCE_ACTOR_VERSION,4)
        env=RecoveryEnv.__new__(RecoveryEnv);env.biomechanical=True;env.actor_balance_version=BALANCE_ACTOR_VERSION
        self.assertIs(env.critic_observation(x),x)
        from human_fly.biomechanics import critic_features
        for gate in (0.,.3,1.):
            gated=append_balance_observation(base,state,IMPACT_ACTOR_VERSION,4,impact_gate=gate)
            np.testing.assert_array_equal(gated[4:],critic_features(state)*np.float32(gate))
        with self.assertRaises(ValueError):append_balance_observation(base,state,IMPACT_ACTOR_VERSION,4)
        with self.assertRaises(ValueError):append_balance_observation(base,{**state,'measurement_version':'gpu-state-cpu-kinematics-v1'},IMPACT_ACTOR_VERSION,4,impact_gate=0.)
        env.actor_balance_version=IMPACT_ACTOR_VERSION;env.last_aligned_balance=state
        from human_fly.impact import ImpactTrace
        env.impact=ImpactTrace()
        full=append_balance_observation(np.zeros(3601,np.float32),state,IMPACT_ACTOR_VERSION,impact_gate=0.)
        np.testing.assert_array_equal(env.critic_observation(full)[3601:3636],critic_features(state))
        self.assertEqual(env.critic_observation(full)[-1],0.)


if __name__=='__main__':unittest.main()
