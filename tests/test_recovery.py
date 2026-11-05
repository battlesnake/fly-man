import json
import unittest
import numpy as np
import torch

from human_fly.balance import recovery_summary, stable, footfall_events, align_footfalls
from human_fly.ppo import advantages, clipped_objective, gaussian_log_prob, command_anchor_targets
from human_fly.recovery import physical_reward, numerical_failure_result, episode_disturbances


def state(speed=1.):
    return {'com_velocity_world':[speed,0.,0.], 'upright_cosine':1.,
            'pelvis_height':.95,'pelvis_angular_velocity_world':[0.,0.,0.]}


class RecoveryTests(unittest.TestCase):
    def test_positive_value_unit_scaling_preserves_standardized_advantages(self):
        rewards=np.array([1.,2.,-10.,3.]);values=np.array([4.,5.,6.,7.]);next_values=np.array([5.,6.,0.,8.])
        terminated=np.array([0,0,1,0]);ended=np.array([0,0,1,1])
        a,r=advantages(rewards,values,next_values,terminated,ended,gamma=.995,lam=.98)
        scaled,sr=advantages(.02*rewards,.02*values,.02*next_values,terminated,ended,gamma=.995,lam=.98)
        np.testing.assert_allclose(sr,.02*r,rtol=1e-6,atol=1e-7)
        np.testing.assert_allclose((scaled-scaled.mean())/scaled.std(),(a-a.mean())/a.std(),rtol=1e-6,atol=1e-6)

    def test_footfall_matching_can_cross_push_boundary_without_reusing_calm_steps(self):
        actual=[{'side':'r','time':t} for t in (1.04,1.63,1.95,2.21,4.)]
        reference=[{'side':'r','time':t} for t in (1.,1.6,2.2)]
        rows=align_footfalls(actual,reference,3.)
        self.assertAlmostEqual(rows[1]['seconds_earlier_than_matched_calm'],-.03)
        self.assertEqual(rows[2]['status'],'unmatched_within_time_window')
        self.assertEqual(rows[-1]['status'],'calm_observation_ended')
        self.assertEqual(len({r['matched_calm']['time'] for r in rows if r['matched_calm']}),3)

    def test_calm_episode_mix_is_seeded_and_does_not_modify_configuration(self):
        config={'push_sequence':{'count':4}}
        self.assertEqual(episode_disturbances(config,3,1.),{})
        self.assertIs(episode_disturbances(config,3,0.),config)
        a=[bool(episode_disturbances(config,i,.5)) for i in range(200)]
        self.assertEqual(a,[bool(episode_disturbances(config,i,.5)) for i in range(200)])
        self.assertTrue(70<sum(a)<130)
        self.assertEqual(config,{'push_sequence':{'count':4}})
        with self.assertRaises(ValueError): episode_disturbances(config,3,1.1)

    def test_footfalls_reject_contact_chatter_and_require_air_time(self):
        rows=[]
        for i in range(30):
            feet={s:{'contact':True,'position_world':[0.,0.,0.]} for s in ('r','l')}
            feet['r']['contact']=not (5<=i<10 or i==20)
            rows.append({'time':i*.02,'balance':{'feet':feet}})
        events=footfall_events(rows)
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['side'],'r')
        self.assertAlmostEqual(events[0]['time'],.2)
        # A contact blip interrupts continuous flight, even when its touchdown
        # was rejected for failing the minimum contact dwell.
        for i,row in enumerate(rows):
            row['balance']['feet']['r']['contact']=not (5<=i<10 or i==11)
        self.assertEqual(footfall_events(rows),[])

    def test_command_anchor_keeps_independent_targets_and_rejects_group_variation(self):
        target=torch.tensor([[.1,.2,.1,.2],[.3,.4,.3,.4]])
        actual=command_anchor_targets(target,[[0,2],[1,3]])
        torch.testing.assert_close(actual,target[:,:2],rtol=0,atol=0)
        target[0,2]=.9
        with self.assertRaises(ValueError):
            command_anchor_targets(target,[[0,2],[1,3]])

    def test_numerical_failure_is_distinct_terminal_without_reset_state_or_bootstrap(self):
        last=np.array([1.,2.],dtype=np.float32)
        observation,reward,terminated,truncated,info=numerical_failure_result(
            last,{'episode_return':30.,'time':2.76},{'observed_simulator_time':.02})
        np.testing.assert_array_equal(observation,last)
        observation[0]=100.; self.assertEqual(last[0],1.)
        self.assertTrue(terminated); self.assertFalse(truncated)
        self.assertEqual(reward,-20.); self.assertEqual(info['episode_return'],10.)
        self.assertIsNone(info['physical_fall'])
        self.assertEqual(info['termination_kind'],'numerical_failure')
        _,returns=advantages(np.array([reward]),np.array([0.]),np.array([100000.]),
                             np.array([terminated]),np.array([terminated]))
        self.assertEqual(float(returns[0]),-20.)
        json.dumps(info)
        with self.assertRaises(ValueError):
            numerical_failure_result(np.array([np.nan]),{'episode_return':0.},{})

    def test_stability_flag_is_serializable_in_episode_logs(self):
        self.assertEqual(json.loads(json.dumps({'stable':stable(state())})),{'stable':True})
        self.assertEqual(json.loads(json.dumps({'stable':stable(state(0.))})),{'stable':False})

    def test_timeouts_bootstrap_terminal_falls_do_not_and_resets_break_gae(self):
        r=np.array([1.,2.,3.]); v=np.array([.5,.6,.7]); nv=np.array([.6,10.,20.])
        adv,returns=advantages(r,v,nv,np.array([0,0,1]),np.array([0,1,1]),gamma=.9,lam=1.)
        np.testing.assert_allclose(returns,[1.+.9*(2.+.9*10.),2.+.9*10.,3.],rtol=1e-6)
        self.assertAlmostEqual(float(adv[2]),2.3,places=5)

    def test_raw_gaussian_action_likelihood_and_clipped_surrogate(self):
        mean=torch.tensor([[.99,-.99]],requires_grad=True)
        raw=torch.tensor([[1.1,-1.1]])
        old=gaussian_log_prob(raw,mean.detach(),.025)
        lp=gaussian_log_prob(raw,mean,.025)
        loss,kl=clipped_objective(lp,old,torch.tensor([2.]))
        self.assertEqual(float(kl.detach()),0.)
        self.assertAlmostEqual(float(loss.detach()),-2.)
        self.assertNotEqual(float(lp.detach()),float(gaussian_log_prob(raw.clamp(-1,1),mean,.025).detach()))
        loss.backward()
        self.assertTrue(torch.isfinite(mean.grad).all())
        self.assertGreater(float(mean.grad.abs().sum()),0.)

    def test_motion_and_physical_fall_matter_more_than_exact_pose(self):
        control=np.full(700,.1)
        walking,_=physical_reward(state(),control,control,.05,False)
        standing,_=physical_reward(state(0.),control,control,.05,False)
        deviated,_=physical_reward(state(),control,control,.8,False)
        fallen,_=physical_reward(state(),control,control,.05,True)
        self.assertGreater(walking,standing+.5)
        self.assertLess(walking-deviated,.05)
        self.assertLess(fallen,walking-10.)

    def test_recovery_requires_departure_dwell_and_no_later_fall(self):
        metrics={'disturbances':{'config':{'push':{'start_seconds':1.,'duration_seconds':.1}}}}
        rows=[{'time':float(t),'balance':state()} for t in np.arange(0,4,.02)]
        self.assertEqual(recovery_summary(rows,metrics)['classification'],'maintained_stability')
        for row in rows:
            if 1. < row['time'] < 1.5:
                row['balance']=state(0.)
        result=recovery_summary(rows,metrics)
        self.assertEqual(result['classification'],'recovered_through_observation_horizon')
        self.assertAlmostEqual(result['recovery_seconds'],.4)
        metrics['physical_fall']={'time':3.8}
        self.assertEqual(recovery_summary(rows,metrics)['classification'],'fell_or_invalid')

    def test_sequence_recovery_windows_do_not_cross_the_next_push(self):
        metrics={'disturbances':{'config':{'pushes':[{'start_seconds':1.,'duration_seconds':.1},
                  {'start_seconds':1.5,'duration_seconds':.1},{'start_seconds':5.,'duration_seconds':.1}]}}}
        rows=[{'time':float(t),'balance':state()} for t in np.arange(0,4,.02)]
        rows[55]['balance']=state(0.)
        result=recovery_summary(rows,metrics)
        self.assertEqual(result['per_push'][0]['classification'],'censored_by_next_push')
        self.assertEqual(result['per_push'][1]['classification'],'maintained_stability')
        self.assertEqual(result['per_push'][2]['classification'],'not_reached')
        self.assertNotEqual(result['classification'],'sequence_stable_through_observation_horizon')
        metrics['physical_fall']={'time':3.5};metrics['disturbances']['pushes_cancelled_at_seconds']=3.5
        result=recovery_summary(rows,metrics)
        self.assertEqual(result['classification'],'sequence_fell_or_invalid')
        self.assertEqual(result['per_push'][2]['classification'],'not_applied_after_fall')


if __name__=='__main__':
    unittest.main()
