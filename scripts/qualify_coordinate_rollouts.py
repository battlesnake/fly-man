"""Audit actual engineering raw-action likelihood and native physical transforms."""
import json
from pathlib import Path
import numpy as np
import torch
from human_fly.imitation import checkpoint_policy
from human_fly.ppo import gaussian_log_prob


def verify_temporal(a,policy,snapshot):
    """Independently reconstruct histories and conditional densities from native data."""
    length,worlds=a['raw'].shape[:2]
    fresh=a['previous_fresh']
    np.testing.assert_array_equal(fresh,np.concatenate((np.ones((1,worlds),dtype=bool),a['ended'][:-1])))
    live=~fresh[1:]
    for key,original in (('observation','obs'),('raw','raw'),('mean','mean')):
        np.testing.assert_array_equal(a['previous_'+key][1:][live],a[original][:-1][live])
    residual=(a['previous_raw']-a['previous_mean'])/.02
    residual[fresh]=0.
    assert a['critic_obs'].shape==(256,4,3647) and snapshot['critic_dim']==3647
    np.testing.assert_allclose(a['critic_obs'][...,3637:3645],residual,rtol=1e-6,atol=1e-6)
    np.testing.assert_array_equal(a['critic_obs'][...,3645],fresh)
    for t in range(length):
        np.testing.assert_array_equal(a['critic_obs'][t,:,3646],np.full(worlds,1.-t/length,dtype=np.float32))
        expected=np.concatenate(((a['raw'][t]-a['mean'][t])/.02,np.zeros((worlds,1)),
            np.full((worlds,1),1.-(t+1)/length)),axis=1).astype(np.float32)
        if t==length-1:expected[:,:8]=0.;expected[:,8:]=1.
        np.testing.assert_allclose(a['next_critic_observation'][t,:,3637:],expected,rtol=1e-6,atol=1e-6)
    active=~a['ended'][:-1]
    np.testing.assert_array_equal(a['next_critic_observation'][:-1,:,:3601][active],a['obs'][1:,:,:3601][active])
    np.testing.assert_array_equal(a['next_critic_observation'][:-1,:,3636][active],a['obs'][1:,:,3601][active])
    flat={k:torch.from_numpy(a[k].reshape(-1,*a[k].shape[2:])) for k in a.files}
    conditional=flat['mean']+torch.where(flat['previous_fresh'][:,None],0.,.9*(flat['previous_raw']-flat['previous_mean']))
    scale=torch.where(flat['previous_fresh'][:,None],.02,.02*np.sqrt(1.-.9**2))
    expected_lp=torch.distributions.Normal(conditional,scale).log_prob(flat['raw']).sum(-1)
    torch.testing.assert_close(flat['lp'],expected_lp,rtol=1e-6,atol=1e-5)
    critic=torch.nn.Sequential(torch.nn.Linear(3647,128),torch.nn.Tanh(),torch.nn.Linear(128,128),torch.nn.Tanh(),torch.nn.Linear(128,1))
    critic.load_state_dict(snapshot['critic'])
    mean_error=lp_error=value_error=0.
    for indices in np.array_split(np.random.default_rng(18).permutation(length*worlds),2):
        mean=policy.coordinate_mean(flat['obs'][indices])
        previous=policy.coordinate_mean(flat['previous_observation'][indices])
        conditional=mean+torch.where(flat['previous_fresh'][indices,None],0.,.9*(flat['previous_raw'][indices]-previous))
        lp=torch.distributions.Normal(conditional,scale[indices]).log_prob(flat['raw'][indices]).sum(-1)
        mean_error=max(mean_error,float((mean-flat['mean'][indices]).abs().max()))
        lp_error=max(lp_error,float((lp-flat['lp'][indices]).abs().max()))
        value_error=max(value_error,float((critic(flat['next_critic_observation'][indices]).flatten()-flat['next_value'][indices]).abs().max()))
    assert mean_error<1e-5 and lp_error<.002 and value_error<1e-5,(mean_error,lp_error,value_error)
    return {'shuffled_mean_max_error':mean_error,'shuffled_log_probability_max_error':lp_error,
        'bootstrap_value_max_error':value_error,'history_and_next_value_contexts_verified':True,
        'fresh_decisions':int(fresh.sum()),'terminated':int(a['terminal'].sum()),
        'truncated':int((a['ended']&~a['terminal']).sum())}


def verify(folder,endpoint):
    assert endpoint['training_configuration']['raw_action_dim']==8
    assert 'exploration_covariance_sha256' not in endpoint['training_configuration']
    rows=[]
    for path in sorted(Path(folder).glob('rollout-*.npz')):
        snapshot=torch.load(path.with_name(path.name.replace('rollout-','behavior-').replace('.npz','.pt')),map_location='cpu',weights_only=True)
        policy=checkpoint_policy(snapshot,backend='compiled');policy.eval()
        with np.load(path) as a,torch.no_grad():
            assert a['raw'].shape==a['mean'].shape==(256,4,8)
            assert a['base_commands'].shape==a['physical_commands'].shape==(256,4,138)
            assert a['physical_actions'].shape==(256,4,700)
            raw=torch.from_numpy(a['raw'].reshape(-1,8));mean=torch.from_numpy(a['mean'].reshape(-1,8))
            temporal_checks={}
            if 'temporal_rho' in endpoint['training_configuration']:
                assert endpoint['training_configuration']['temporal_rho']==.9
                temporal_checks=verify_temporal(a,policy,snapshot)
            else:
                expected=torch.distributions.Normal(mean,.02).log_prob(raw).sum(-1)
                torch.testing.assert_close(torch.from_numpy(a['lp'].reshape(-1)),expected,rtol=1e-6,atol=1e-5)
                torch.testing.assert_close(gaussian_log_prob(raw,mean,.02),expected,rtol=1e-6,atol=1e-5)
            for index in range(256):
                x=torch.from_numpy(a['obs'][index]);h=policy.graph_features(x)
                torch.testing.assert_close(policy.coordinate_decoder(h),torch.from_numpy(a['mean'][index]),rtol=0,atol=0)
                base=policy.base_commands(x,h)
                torch.testing.assert_close(base,torch.from_numpy(a['base_commands'][index]),rtol=0,atol=0)
                commands=policy.apply_coordinates(base,torch.from_numpy(a['raw'][index]))
                torch.testing.assert_close(commands,torch.from_numpy(a['physical_commands'][index]),rtol=0,atol=0)
                torch.testing.assert_close(policy.expand_actions(commands),torch.from_numpy(a['physical_actions'][index]),rtol=0,atol=0)
            clipped=np.abs(a['raw'])>.08
            np.testing.assert_array_equal(clipped,a['coefficient_clipped'])
            assert np.max(np.abs(a['physical_actions']))<=1.
            assert np.max(np.abs(a['command_offset']))<=.1000001
            rows.append({'path':str(path),'decisions':1024,'clipped_raw_coefficients':int(clipped.sum()),
                'maximum_command_offset':float(np.max(np.abs(a['command_offset']))),
                'exact_behavior_mean_base_and_physical_actions':True,**temporal_checks})
    assert rows
    report={'passed':True,'rows':rows,'scope':'Actual native engineering draws only; no physical recovery selection.'}
    (Path(folder)/'coordinate-action-audit.json').write_text(json.dumps(report,indent=2)+'\n')
