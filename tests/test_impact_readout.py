import io
import unittest
import numpy as np
from scipy import sparse
import torch

from human_fly.graph_policy import ConnectomePolicy
from human_fly.behavior_anchor import actor_parameters
from human_fly.sensory import IMPACT_READOUT_VERSION, actor_feature_size, append_balance_observation, validate_recorded_features


class ImpactReadoutTests(unittest.TestCase):
    def models(self, backend='compiled'):
        torch.manual_seed(3011)
        matrix = sparse.csr_matrix(np.array([
            [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0],
            [1, -.3, 0, 0, 0, 0], [.2, .8, -.1, 0, 0, 0], [-.2, 0, .9, 0, 0, 0]], dtype=np.float32))
        config = dict(observation_dim=4, action_dim=3, rounds=1,
                      input_nodes=[0, 1, 2], output_nodes=[3, 4, 5], backend=backend)
        parent = ConnectomePolicy(matrix, **config)
        added = ConnectomePolicy(matrix, **{**config, 'observation_dim':5,
                                           'balance_feature_version':IMPACT_READOUT_VERSION})
        result = added.load_state_dict(parent.state_dict(), strict=False)
        self.assertEqual(result.missing_keys, ['impact_decoder.weight'])
        self.assertEqual(result.unexpected_keys, [])
        return matrix, parent, added

    def test_zero_initializer_and_arbitrary_zero_cue_preserve_original(self):
        _, parent, added = self.models()
        body = torch.randn(16, 4)
        active = torch.cat([body, torch.rand(16, 1)], 1)
        torch.testing.assert_close(added(active), parent(body), rtol=0, atol=0)
        with torch.no_grad():added.impact_decoder.weight.normal_(0, .3)
        zero = torch.cat([body, torch.zeros(16, 1)], 1)
        for count in (1, 2, 3, 4, 16):
            torch.testing.assert_close(added(zero[:count]), parent(body[:count]), rtol=0, atol=0)
        self.assertFalse(torch.equal(added(active), parent(body)))
        # Removing graph activity removes all state/load-dependent corrections.
        torch.testing.assert_close(added(active, True), parent(body, True), rtol=0, atol=0)

    def test_only_new_readout_updates_and_full_compiled_gradients_match(self):
        _, _, full = self.models('full')
        _, _, compiled = self.models('compiled')
        with torch.no_grad():full.impact_decoder.weight.normal_(0, .02)
        compiled.load_state_dict(full.state_dict())
        x = torch.cat([torch.randn(7, 4), torch.rand(7, 1)], 1)
        old = {k:v.clone() for k,v in compiled.state_dict().items()}
        for policy in (full, compiled):
            actor_parameters(policy, 'impact_decoder')
            policy(x).square().sum().backward()
        torch.testing.assert_close(full(x), compiled(x), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(full.impact_decoder.weight.grad, compiled.impact_decoder.weight.grad, rtol=1e-4, atol=1e-6)
        optimizer = torch.optim.Adam([compiled.impact_decoder.weight], lr=.001)
        optimizer.step()
        self.assertFalse(torch.equal(old['impact_decoder.weight'], compiled.impact_decoder.weight))
        for key, value in old.items():
            if key != 'impact_decoder.weight':torch.testing.assert_close(compiled.state_dict()[key], value, rtol=0, atol=0)
        self.assertIsNone(compiled.encoder.weight.grad)
        self.assertIsNone(compiled.decoder.weight.grad)

    def test_versioned_load_trace_and_checkpoint_reload(self):
        matrix, _, policy = self.models()
        state = {'measurement_version':'aligned-centroidal-v1'}
        x = append_balance_observation(np.arange(4, dtype=np.float32), state, IMPACT_READOUT_VERSION, 4, impact_gate=.4)
        np.testing.assert_array_equal(x, np.asarray([0., 1., 2., 3., .4], dtype=np.float32))
        self.assertEqual(actor_feature_size(IMPACT_READOUT_VERSION), 1)
        for gate in (None, -1, 2, np.nan):
            with self.assertRaises(ValueError):append_balance_observation(x[:4], state, IMPACT_READOUT_VERSION, 4, impact_gate=gate)
        with torch.no_grad():policy.impact_decoder.weight.normal_(0, .1)
        stream = io.BytesIO()
        torch.save({'config':policy.config, 'weights':policy.state_dict()}, stream)
        stream.seek(0);saved = torch.load(stream, weights_only=True)
        loaded = ConnectomePolicy(matrix, **saved['config'], input_nodes=[0,1,2], output_nodes=[3,4,5])
        loaded.load_state_dict(saved['weights'])
        torch.testing.assert_close(loaded(torch.from_numpy(x)[None]), policy(torch.from_numpy(x)[None]), rtol=0, atol=0)
        for gate in (-1, 2, float('nan')):
            bad = torch.from_numpy(x.copy())[None];bad[0, -1] = gate
            with self.assertRaises(ValueError):policy(bad)
        metrics = {'actor_balance_feature_version':IMPACT_READOUT_VERSION,
                   'aligned_measurement_version':'aligned-centroidal-v1', 'policy_observation_count':5,
                   'external_force_cue_version':'external-load-trace-v1'}
        validate_recorded_features(metrics, policy.config)
        with self.assertRaises(ValueError):validate_recorded_features({**metrics, 'external_force_cue_version':None}, policy.config)

    def test_vector_readout_has_one_causal_column_and_ungated_critic(self):
        from types import SimpleNamespace
        from human_fly.warp_recovery import WarpRecovery
        env=WarpRecovery.__new__(WarpRecovery)
        env.obs=np.arange(3*3601,dtype=np.float32).reshape(3,3601)
        mechanics=np.arange(3*35,dtype=np.float32).reshape(3,35)
        env.critic_obs=np.concatenate([env.obs,mechanics],axis=1)
        env.impacts=[SimpleNamespace(value=g) for g in (0.,.3,1.)]
        actor=env.actor_observations(IMPACT_READOUT_VERSION)
        critic=env.critic_input(IMPACT_READOUT_VERSION)
        self.assertEqual(actor.shape,(3,3602));self.assertEqual(critic.shape,(3,3637))
        np.testing.assert_array_equal(actor[:,:3601],env.obs)
        np.testing.assert_array_equal(critic[:,:3636],env.critic_obs)
        np.testing.assert_array_equal(actor[:,-1],np.asarray([0.,.3,1.],np.float32))
        np.testing.assert_array_equal(actor[:,-1],critic[:,-1])
        with self.assertRaises(ValueError):env.actor_observations('unqualified')
        with self.assertRaises(ValueError):env.critic_input('unqualified')


if __name__ == '__main__':unittest.main()
