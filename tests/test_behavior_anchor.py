import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from human_fly.behavior_anchor import load_behavior_anchor,behavior_kl,actor_parameters
from human_fly.stage0 import sha256


class BehaviorAnchorTests(unittest.TestCase):
    def test_readout_only_updates_cannot_change_frozen_features(self):
        policy=torch.nn.Module()
        policy.encoder=torch.nn.Linear(4,3);policy.decoder=torch.nn.Linear(3,2)
        before=policy.encoder.weight.detach().clone()
        optimizer=torch.optim.SGD(actor_parameters(policy,'decoder'),lr=.1)
        loss=policy.decoder(policy.encoder(torch.ones(2,4))).square().mean()
        loss.backward();optimizer.step()
        self.assertIsNone(policy.encoder.weight.grad)
        torch.testing.assert_close(policy.encoder.weight,before,rtol=0,atol=0)
        self.assertIsNotNone(policy.decoder.weight.grad)
        actor_parameters(policy,'all')
        self.assertTrue(all(p.requires_grad for p in policy.parameters()))

    def test_independent_command_kl_is_zero_at_initializer_and_has_correct_gradient(self):
        target=torch.zeros(2,3)
        predicted=torch.zeros(2,3,requires_grad=True)
        self.assertEqual(float(behavior_kl(predicted,target,.1).detach()),0.)
        predicted=torch.tensor([[.1,0.,0.],[0.,.2,0.]],requires_grad=True)
        loss=behavior_kl(predicted,target,.1)
        self.assertAlmostEqual(float(loss.detach()),1.25)
        loss.backward()
        torch.testing.assert_close(predicted.grad,torch.tensor([[5.,0.,0.],[0.,10.,0.]]))
        with self.assertRaises(ValueError): behavior_kl(predicted,target,0.)

    def test_archive_verifies_controller_identity_dimensions_and_content(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as tmp:
            path=Path(tmp)/'anchor.npz';checkpoint=Path(tmp)/'controller.pt'
            checkpoint.write_bytes(b'controller provenance fixture')
            np.savez(path,observations=np.ones((2,4)),actions=np.ones((2,3)))
            metadata={'format':'initializer-behavior-v1','data_sha256':sha256(path),
                      'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
                      'rows':2,'episodes':[{'seed':200,'rows':2}]}
            path.with_suffix('.json').write_text(json.dumps(metadata))
            x,y,_=load_behavior_anchor(path,4,3)
            self.assertEqual(x.dtype,torch.float32);self.assertEqual(tuple(y.shape),(2,3))
            with self.assertRaises(ValueError): load_behavior_anchor(path,4,7)
            checkpoint.write_bytes(b'changed controller')
            with self.assertRaises(ValueError): load_behavior_anchor(path,4,3)
