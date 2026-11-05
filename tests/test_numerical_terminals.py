import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from human_fly.numerical_terminals import NumericalTerminals
from human_fly.warp_batch import HostBatch
from human_fly.ppo import advantages


class NumericalTerminalTests(unittest.TestCase):
    def test_default_abort_and_infrastructure_errors_do_not_consume_budget(self):
        with self.assertRaises(RuntimeError):NumericalTerminals().accept({0:['nonfinite_qpos']})
        policy=NumericalTerminals('terminal')
        for reason in ('overflow','nonfinite_clock','clock_error','unknown'):
            with self.assertRaises(RuntimeError):policy.accept({0:['nonfinite_qpos'],1:[reason]})
            self.assertEqual(policy.count,0)

    def test_limit_includes_all_worlds_and_restores_across_segments(self):
        policy=NumericalTerminals('terminal')
        self.assertEqual(policy.accept({1:['nonfinite_qpos','excessive_speed'],2:['nonfinite_act']}),{1,2})
        restored=NumericalTerminals('terminal',count=policy.count)
        restored.accept({3:['nonfinite_qacc']})
        with self.assertRaises(RuntimeError):restored.accept({0:['nonfinite_qvel']})
        self.assertEqual(restored.count,3)
        self.assertEqual(restored.accept({}),set())

    def test_held_observations_never_read_invalid_world(self):
        batch=HostBatch.__new__(HostBatch);batch.records=[{},{}];batch.base=object();batch.normalizer=None;batch.frame=None
        seen=[];batch.activate=lambda i,values:seen.append(i)
        previous=(np.array([[1.,2.],[3.,4.]]),np.array([[5.,6.],[7.,8.]]))
        with patch('human_fly.warp_batch.observation',return_value=(np.array([9.,10.]),np.array([11.,12.]))):
            raw,obs=batch.observations({'qpos':np.array([[np.nan],[0.]])},held={0},previous=previous)
        self.assertEqual(seen,[1]);np.testing.assert_array_equal(raw[0],previous[0][0]);np.testing.assert_array_equal(obs[0],previous[1][0])

    def test_absorbing_terminal_has_no_bootstrap_or_reset_episode_gae(self):
        reward=np.array([[1.],[-20.],[500.]])
        value=np.zeros_like(reward);next_value=np.full_like(reward,1000.)
        terminal=np.array([[False],[True],[False]]);ended=terminal.copy()
        adv,ret=advantages(reward,value,next_value,terminal,ended,.99,.95)
        self.assertEqual(ret[1,0],-20.)
        changed=reward.copy();changed[2]=999999.
        adv2,_=advantages(changed,value,next_value,terminal,ended,.99,.95)
        np.testing.assert_array_equal(adv[:2],adv2[:2])
