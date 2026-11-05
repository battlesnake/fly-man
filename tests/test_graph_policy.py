import unittest

import numpy as np
from scipy import sparse
import torch

from human_fly.graph_policy import ConnectomePolicy, FixedSparseMultiply, csr_tensor


class GraphPolicyTests(unittest.TestCase):
    def test_grouped_commands_cover_muscles_preserve_gradients_and_reload(self):
        matrix = sparse.csr_matrix(np.array([[0.,0.,0.,0.],[0.,0.,0.,0.],
                                            [1.,0.,0.,0.],[0.,-1.,0.,0.]],dtype=np.float32))
        args = dict(observation_dim=3,action_dim=5,rounds=1,input_nodes=[0,1],output_nodes=[2,3],
                    muscle_groups=[[0,2,4],[1,3]],backend='compiled')
        model = ConnectomePolicy(matrix,**args)
        x = torch.randn(6,3)
        latent = model.latent_actions(x)
        physical = model(x)
        self.assertEqual(tuple(latent.shape),(6,2))
        self.assertEqual(tuple(physical.shape),(6,5))
        torch.testing.assert_close(physical[:,[0,2,4]],latent[:,0,None].expand(-1,3),rtol=0,atol=0)
        physical.square().mean().backward()
        self.assertGreater(float(model.encoder.weight.grad.abs().sum()),0.)
        reloaded = ConnectomePolicy(matrix,**args); reloaded.load_state_dict(model.state_dict())
        torch.testing.assert_close(reloaded(x),physical,rtol=0,atol=0)
        with self.assertRaises(ValueError):
            ConnectomePolicy(matrix,**{**args,'muscle_groups':[[0,1],[1,2,3,4]]})

    def test_compiled_dependencies_preserve_bias_paths_outputs_and_gradients(self):
        torch.manual_seed(17)
        rng = np.random.default_rng(17)
        dense = rng.normal(size=(13, 13)).astype(np.float32)
        dense[rng.random(dense.shape) < .7] = 0
        matrix = sparse.csr_matrix(dense)
        for rounds in (1, 2, 3):
            args = dict(observation_dim=5, action_dim=3, rounds=rounds,
                        input_nodes=[0, 2, 4], output_nodes=[12, 9])
            full = ConnectomePolicy(matrix, **args)
            with torch.no_grad():
                full.bias.normal_(0., .2)
                full.raw_gain.normal_(0., .3)
            compiled = ConnectomePolicy(matrix, **args, backend="compiled")
            compiled.load_state_dict(full.state_dict())
            observation = torch.randn(7, 5)
            expected, actual = full(observation), compiled(observation)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            expected.square().mean().backward()
            actual.square().mean().backward()
            for (name, a), (_, b) in zip(full.named_parameters(), compiled.named_parameters()):
                torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=1e-6, msg=name)

    def test_fixed_sparse_forward_and_input_gradient_match_dense(self):
        dense = torch.tensor([[0., 0., 0.], [2., 0., 0.], [0., -3., 0.]])
        matrix = sparse.csr_matrix(dense.numpy())
        x = torch.randn(3, 2, requires_grad=True)
        y = FixedSparseMultiply.apply(x, csr_tensor(matrix), csr_tensor(matrix.T))
        torch.testing.assert_close(y, dense @ x)
        gradient = torch.randn_like(y)
        y.backward(gradient)
        torch.testing.assert_close(x.grad, dense.T @ gradient)

    def test_commands_depend_on_graph_and_encoder_receives_gradient(self):
        torch.manual_seed(3)
        matrix = sparse.csr_matrix(np.array([[0., 0., 0., 0.], [0., 0., 0., 0.],
                                            [1., 0., 0., 0.], [0., -1., 0., 0.]], dtype=np.float32))
        model = ConnectomePolicy(matrix, observation_dim=3, action_dim=2,
                                 rounds=1, input_nodes=[0, 1], output_nodes=[2, 3])
        observation = torch.randn(5, 3)
        action = model(observation)
        self.assertEqual(tuple(action.shape), (5, 2))
        self.assertTrue(torch.isfinite(action).all())
        self.assertLessEqual(float(action.detach().abs().max()), 1)
        self.assertFalse(torch.equal(action, model(observation, silence_readout=True)))
        action.square().sum().backward()
        self.assertGreater(float(model.encoder.weight.grad.abs().sum()), 0)
        self.assertTrue(torch.isfinite(model.raw_gain.grad).all())
        self.assertNotIn("incoming", model.state_dict())


if __name__ == "__main__":
    unittest.main()
