"""Audit actual conditional native collection, PPO updates and continuation."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from torch import nn
from human_fly.autoregressive_exploration import AutoregressiveCommandGaussian
from human_fly.imitation import checkpoint_policy
from human_fly.stage0 import sha256


def audit(folder,covariance):
    ar=AutoregressiveCommandGaussian(covariance,.9);checks=[]
    for path in sorted(folder.glob('rollout-*.npz')):
        saved=torch.load(path.with_name(path.name.replace('rollout-','behavior-')).with_suffix('.pt'),map_location='cpu',weights_only=True)
        policy=checkpoint_policy(saved,backend='compiled')
        critic=nn.Sequential(nn.Linear(3777,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,1))
        critic.load_state_dict(saved['critic']);assert saved['critic_dim']==3777
        with np.load(path) as loaded:a={k:loaded[k] for k in loaded.files}
        length,worlds=a['raw'].shape[:2];assert (length,worlds)==(64,4)
        expected_fresh=np.concatenate((np.ones((1,worlds),dtype=bool),a['ended'][:-1]),axis=0)
        np.testing.assert_array_equal(a['previous_fresh'],expected_fresh)
        live=~a['previous_fresh'][1:]
        for key,original in (('observation','obs'),('raw','raw'),('mean','mean')):
            np.testing.assert_array_equal(a['previous_'+key][1:][live],a[original][:-1][live])
        residual=(a['previous_raw']-a['previous_mean'])/.02
        residual[a['previous_fresh']]=0.
        np.testing.assert_allclose(a['critic_obs'][...,3637:3775],residual,rtol=1e-6,atol=1e-6)
        np.testing.assert_array_equal(a['critic_obs'][...,3775],a['previous_fresh'])
        for t in range(length):
            np.testing.assert_array_equal(a['critic_obs'][t,:,3776],np.full(worlds,1.-t/length,dtype=np.float32))
            expected=np.concatenate(((a['raw'][t]-a['mean'][t])/.02,np.zeros((worlds,1)),
                np.full((worlds,1),1.-(t+1)/length)),axis=1).astype(np.float32)
            if t==length-1:
                expected[:,:138]=0.;expected[:,138:]=1.
            np.testing.assert_allclose(a['next_critic_observation'][t,:,3637:],expected,rtol=1e-6,atol=1e-6)
        active=~a['ended'][:-1]
        np.testing.assert_array_equal(a['next_critic_observation'][:-1,:,:3601][active],a['obs'][1:,:,:3601][active])
        np.testing.assert_array_equal(a['next_critic_observation'][:-1,:,3636][active],a['obs'][1:,:,3601][active])
        flat={k:torch.from_numpy(v.reshape(-1,*v.shape[2:])) for k,v in a.items()}
        permutation=np.random.default_rng(18).permutation(length*worlds)
        action_error=lp_error=value_error=0.
        with torch.no_grad():
            for indices in np.array_split(permutation,4):
                mean=policy.latent_actions(flat['obs'][indices])
                previous=policy.latent_actions(flat['previous_observation'][indices])
                action_error=max(action_error,float((mean-flat['mean'][indices]).abs().max()))
                lp=ar.log_prob(flat['raw'][indices],mean,flat['previous_raw'][indices],previous,flat['previous_fresh'][indices])
                lp_error=max(lp_error,float((lp-flat['lp'][indices]).abs().max()))
                actual=critic(flat['next_critic_observation'][indices]).flatten()
                value_error=max(value_error,float((actual-flat['next_value'][indices]).abs().max()))
        assert action_error<1e-5 and lp_error<.002 and value_error<1e-5,(action_error,lp_error,value_error)
        checks.append({'path':str(path),'decisions':length*worlds,'terminated':int(a['terminal'].sum()),
            'truncated':int((a['ended']&~a['terminal']).sum()),'fresh_decisions':int(a['previous_fresh'].sum()),
            'shuffled_mean_max_error':action_error,'shuffled_log_probability_max_error':lp_error,
            'bootstrap_value_max_error':value_error,'history_and_next_value_contexts_verified':True})
    return checks


def main():
    root=Path('artifacts/verification/temporal-ppo-20261103');root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    with (root/'tests.log').open('x') as log:
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
    covariance_path=Path('artifacts/verification/command-exploration-20261102/covariance.pt')
    covariance=torch.load(covariance_path,map_location='cpu',weights_only=True)['covariance']
    qualification=Path('artifacts/verification/stability-actor-20261103/report.json')
    qualified=json.loads(qualification.read_text());assert qualified['passed']
    results=[];checks=[]
    for name,steps in (('prefix',512),('resumed',768)):
        command=[sys.executable,'-u','-B','-m','scripts.smoke_native_ppo',
            '--native-physics','--stability-readout','--readout-warmstart','--early-collapse','--invalid-dynamics','terminal',
            '--exploration-covariance',str(covariance_path),'--temporal-rho','.9','--audit-temporal-collection',
            '--worlds','4','--rollout','64','--batch','64','--epochs','1','--warmup','0',
            '--horizon','2','--seed','3011','--seconds','240','--steps',str(steps),'--output',str(root/name)]
        if results:command+=['--resume',results[-1]['checkpoint']]
        with (root/(name+'.log')).open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        result=json.loads((root/name/'result.json').read_text())
        assert result['completed_endpoint'] and result['steps']==steps
        assert result['collector_counters']['training_collapses']==1 and result['collector_counters']['numerical_terminals']==0
        assert result['collector_counters']['returned_decisions']==steps
        assert result['frozen_parameters_exact'] and result['checkpoint_reload_active_balance_actions_exact']
        assert result['adaptive_parameter_max_change_this_segment']>0
        assert result['timed_gpu_physics_steps']==0 and result['gpu_step_ms_max'] is None
        saved=torch.load(result['checkpoint'],map_location='cpu',weights_only=True)
        config=saved['training_configuration']
        assert saved['trainer']=='native-temporal-ppo-v1' and config['temporal_rho']==.9 and config['critic_dim']==3777
        assert config['action_prior']=='soft-per-command-v1' and config['hard_archive_rollback'] is False
        assert saved['initializer_sha256']==qualified['initializer_sha256']
        history=[json.loads(line) for line in (root/name/'history.jsonl').read_text().splitlines()]
        assert not any(row['actor_update_rejected'] for row in history)
        checks.extend(audit(root/name,covariance));results.append(result)
    assert results[-1]['resume_optimizer_and_rng_exact']
    assert sum(r['terminated'] for r in checks)>=1 and sum(r['truncated'] for r in checks)>=1
    report={'passed':True,'actual_test_decisions':768,'qualification_sha256':sha256(qualification),
        'covariance_sha256':sha256(covariance_path),'results':results,'collection_checks':checks,
        'optimizer_and_rng_resume_exact':True,'injected_collapse_count_persists':1,
        'scope':'Native conditional-PPO engineering qualification; no selectable recovery actor.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
