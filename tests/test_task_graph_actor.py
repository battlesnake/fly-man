import copy
import json
from pathlib import Path
import unittest

import numpy as np
from scipy import sparse
import torch

from human_fly.task_graph_actor import TaskGraphActor, squashed_sample


class TaskGraphActorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        cls.matrix=sparse.csr_matrix((np.tile([.4,-.2],16),
            (np.repeat(np.arange(16),2),np.array([[(i+1)%16,(i+5)%16] for i in range(16)]).ravel())),shape=(16,16))

    def make(self):
        return TaskGraphActor(self.groups,np.zeros(2289),np.ones(2289),matrix=self.matrix,
                              seed=71101,graph_inputs=4,graph_outputs=3)

    def test_density_matches_torch_transform_in_group_space(self):
        mean=torch.linspace(-.4,.4,276,dtype=torch.float64).reshape(2,138).requires_grad_()
        log_std=torch.full_like(mean,-1.,requires_grad=True)
        sampled=squashed_sample(mean,log_std,torch.Generator().manual_seed(1))
        normal=torch.distributions.Normal(mean,log_std.exp())
        transform=torch.distributions.TanhTransform(cache_size=1)
        independent=(normal.log_prob(sampled['pre_tanh'])-
            transform.log_abs_det_jacobian(sampled['pre_tanh'],sampled['group'])).sum(-1,keepdim=True)
        torch.testing.assert_close(sampled['log_prob'],independent,rtol=1e-12,atol=1e-12)
        self.assertEqual(sampled['log_prob'].shape,(2,1))
        sampled['log_prob'].sum().backward()
        self.assertTrue(torch.isfinite(mean.grad).all() and torch.isfinite(log_std.grad).all())

    def test_saturation_has_finite_density_and_gradients(self):
        mean=torch.full((2,138),100.,requires_grad=True)
        log_std=torch.full((2,138),-2.,requires_grad=True)
        sampled=squashed_sample(mean,log_std,torch.Generator().manual_seed(2))
        self.assertTrue((sampled['group']==1).all())
        self.assertTrue(torch.isfinite(sampled['log_prob']).all())
        sampled['log_prob'].sum().backward()
        self.assertTrue(torch.isfinite(mean.grad).all() and torch.isfinite(log_std.grad).all())

    def test_mean_is_once_squashed_and_groups_expand_exactly(self):
        actor=self.make();raw=torch.randn((2,2304),generator=torch.Generator().manual_seed(3))
        old,_=actor.features.step(raw)
        torch.testing.assert_close(actor.deterministic(raw),old,rtol=0,atol=0)
        sample=actor.sample(raw,generator=torch.Generator().manual_seed(4))
        self.assertEqual(sample['group'].shape,(2,138))
        self.assertEqual(sample['action'].shape,(2,700))
        for i,group in enumerate(self.groups):
            torch.testing.assert_close(sample['action'][:,group],sample['group'][:,i:i+1].expand(-1,len(group)),rtol=0,atol=0)

    def test_both_heads_have_no_observation_bypass(self):
        actor=self.make();raw=torch.randn((2,2304),generator=torch.Generator().manual_seed(5))
        # Nonzero std weights exercise its graph route, beyond constant initial std.
        with torch.no_grad(): actor.log_std_head.weight.fill_(.02); actor.log_std_head.weight[:,0]=.08
        a=actor.distribution(raw,silence_graph=True);b=actor.distribution(raw+1,silence_graph=True)
        for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
        mean,std=actor.distribution(raw)
        (mean.square().mean()+std.square().mean()).backward()
        self.assertGreater(float(actor.features.core.encoder.weight.grad.abs().sum()),0)
        self.assertGreater(float(actor.log_std_head.weight.grad.abs().sum()),0)
        self.assertGreater(float((mean-a[0]).abs().max()),0)
        self.assertGreater(float((std-a[1]).abs().max()),0)

    def test_explicit_sampling_rng_restores_without_mutating_global_rng(self):
        before=torch.get_rng_state().clone();actor=self.make()
        torch.testing.assert_close(before,torch.get_rng_state(),rtol=0,atol=0)
        generator=torch.Generator().manual_seed(6);rng=generator.get_state()
        raw=torch.zeros(2,2304);a=actor.sample(raw,generator=generator)
        generator.set_state(rng);b=actor.sample(raw,generator=generator)
        for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        torch.testing.assert_close(before,torch.get_rng_state(),rtol=0,atol=0)
        with self.assertRaises(ValueError): actor.sample(raw,generator=None)

    def test_changed_configuration_or_fixed_buffers_refused(self):
        actor=self.make();saved=dict(config=copy.deepcopy(actor.config),state_dict=copy.deepcopy(actor.state_dict()))
        self.make().load_checked(saved)
        changed=copy.deepcopy(saved);changed['config']['log_std_bounds'][0]=-4
        with self.assertRaises(ValueError):self.make().load_checked(changed)
        changed=copy.deepcopy(saved);changed['state_dict']['features.mean'][0]=1
        with self.assertRaisesRegex(ValueError,'features.mean'): self.make().load_checked(changed)


if __name__ == '__main__':unittest.main()
