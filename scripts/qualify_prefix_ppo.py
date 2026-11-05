"""Qualify actual native prefix collector, optimizer and resume; unselectable actors."""
import json
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import torch
import numpy as np
from human_fly.stage0 import sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--long-credit',action='store_true')
    parser.add_argument('--wide-actor-batch',action='store_true')
    parser.add_argument('--coordinate-readout',action='store_true')
    parser.add_argument('--coordinate-temporal',action='store_true')
    args=parser.parse_args()
    if args.coordinate_temporal and not args.coordinate_readout:parser.error('Coordinate temporal qualification requires coordinate actor')
    if args.coordinate_readout and not (args.long_credit and args.wide_actor_batch):parser.error('Coordinate qualification requires declared wide-batch lambda=1 method')
    if args.wide_actor_batch and not args.long_credit:parser.error('Wide actor batch qualification requires long credit')
    torch.set_num_threads(2)
    bank=Path('artifacts/verification/recovery-prefixes-20261103')
    prepared=json.loads((bank/'report.json').read_text());assert prepared['passed']
    root=Path('artifacts/verification')/('prefix-long-credit-ppo-20261103' if args.long_credit else 'prefix-ppo-v2-20261103')
    if args.wide_actor_batch:root=Path('artifacts/verification/prefix-wide-batch-ppo-20261104')
    if args.coordinate_readout:root=Path('artifacts/verification/prefix-coordinate-ppo-20261104')
    if args.coordinate_temporal:root=Path('artifacts/verification/prefix-coordinate-temporal-ppo-20261104')
    root.mkdir(parents=True,exist_ok=False)
    paths=['scripts/qualify_prefix_ppo.py','scripts/smoke_prefix_ppo.py','human_fly/vector_ppo.py','human_fly/prefix_recovery.py','human_fly/recovery_prefix.py','ops/recovery-prefix-curriculum-20261103.md']
    if args.long_credit:paths+=['scripts/smoke_prefix_long_credit.py','ops/prefix-long-credit-learning-20261103.md']
    if args.wide_actor_batch:paths+=['ops/wide-actor-batch-learning-20261104.md','tests/test_wide_actor_batch.py']
    if args.coordinate_readout:paths+=['ops/coordinate-recovery-learning-20261104.md','tests/test_coordinate_readout.py','human_fly/graph_policy.py']
    if args.coordinate_temporal:paths+=['ops/coordinate-temporal-learning-20261104.md','scripts/qualify_coordinate_rollouts.py','human_fly/autoregressive_exploration.py','human_fly/temporal_context.py']
    for path in paths:
        shutil.copy2(path,root/Path(path).name)
    results=[];starts=[];target_checks=[]
    try:
        with (root/'unit-tests.log').open('x') as log:
            subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
        first_steps,last_steps=(3072,4096) if args.wide_actor_batch else (512,768)
        for name,steps in (('prefix',first_steps),('resumed',last_steps)):
            command=[sys.executable,'-u','-B','-m','scripts.smoke_prefix_long_credit' if args.long_credit else 'scripts.smoke_prefix_ppo','--native-physics','--coordinate-readout' if args.coordinate_readout else '--stability-readout',
                '--readout-warmstart','--recovery-prefix-bank',str(bank),'--early-collapse','--invalid-dynamics','terminal',
                '--coordination-basis' if args.coordinate_readout else '--exploration-covariance','artifacts/verification/command-exploration-20261102/covariance.pt',
                '--worlds','4','--rollout','256' if args.wide_actor_batch else '64',
                '--batch','128' if args.wide_actor_batch else '64','--epochs','3' if args.wide_actor_batch else '1',
                '--warmup','2' if args.wide_actor_batch else '0','--horizon','16',
                '--seed','3511','--seconds','480' if args.wide_actor_batch else '240','--steps',str(steps),'--output',str(root/name)]
            if args.long_credit:command+=['--long-credit','--audit-credit-collection']
            if args.wide_actor_batch:command+=['--wide-actor-batch']
            if args.coordinate_temporal:command+=['--temporal-rho','.9','--audit-temporal-collection']
            if results:command+=['--resume',results[-1]['checkpoint']]
            with (root/(name+'.log')).open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
            result=json.loads((root/name/'result.json').read_text());counter=result['collector_counters']
            assert result['completed_endpoint'] and result['steps']==steps and counter['returned_decisions']==steps
            assert counter['training_collapses']>=1 and counter['numerical_terminals']==0
            assert counter['prefix_initialization_decisions']>0 and counter['prefix_resets']>0
            assert result['frozen_parameters_exact'] and result['checkpoint_reload_active_balance_actions_exact']
            assert result['adaptive_parameter_max_change_this_segment']>0 and result['timed_gpu_physics_steps']==0
            saved=torch.load(result['checkpoint'],map_location='cpu',weights_only=True)
            expected_trainer='native-prefix-long-credit-ppo-v1' if args.long_credit else 'native-prefix-ppo-v1'
            if args.wide_actor_batch:expected_trainer='native-prefix-wide-batch-ppo-v1'
            if args.coordinate_readout:expected_trainer='native-prefix-coordinate-ppo-v1'
            if args.coordinate_temporal:expected_trainer='native-prefix-coordinate-temporal-ppo-v1'
            assert saved['trainer']==expected_trainer
            if args.coordinate_temporal:
                assert saved['training_configuration']['temporal_rho']==.9
                assert saved['training_configuration']['critic_dim']==3647
                assert saved['training_configuration']['exploration_distribution']=='conditional-eight-coordinate-gaussian-v1'
            if args.wide_actor_batch:
                assert saved['training_configuration']['actor_batch']==512 and saved['training_configuration']['batch']==128
                history=[json.loads(line) for line in (root/name/'history.jsonl').read_text().splitlines()]
                for row in history:
                    assert row['actor_batch_sizes']==([] if row['update']<=2 else [512])
                    assert row['actor_sample_visits']==512*row['actor_minibatches']
                    assert row['critic_minibatches']==24 and row['critic_sample_visits']==3072
                assert sum(row['actor_sample_visits'] for row in history)>0
            assert saved['training_configuration']['lambda']==(1. if args.long_credit else .98)
            assert saved['training_configuration']['coordination_basis_sha256' if args.coordinate_readout else 'exploration_covariance_sha256']=='cb688218b04dd8fc2c0248771ff7e8ac1e0d42ad8e7d279b3c9bbcd46cf2a8e8'
            assert saved['training_configuration']['recovery_prefix_bank_sha256']==sha256(bank/'report.json')
            assert saved['collector_resume']['prefix_initialization_decisions']==counter['prefix_initialization_decisions']
            initial=json.loads((root/name/'engineering-initializations.json').read_text());starts+=initial['records']
            if not results:
                assert initial['counters']['returned_decisions']==0
                assert initial['counters']['prefix_initialization_decisions']==sum(r['initialization_decisions'] for r in initial['records'])
            else:
                assert initial['counters']['returned_decisions']==first_steps
                prior=results[-1]['collector_counters']['prefix_initialization_decisions']
                assert initial['counters']['prefix_initialization_decisions']==prior+sum(r['initialization_decisions'] for r in initial['records'])
                assert result['resume_optimizer_and_rng_exact']
            results.append(result);print(json.dumps({'stage':name,'steps':steps,'counters':counter}),flush=True)
            if args.coordinate_readout:
                from scripts.qualify_coordinate_rollouts import verify
                verify(root/name,saved)
            if args.long_credit:
                for path in sorted((root/name).glob('credit-targets-*.npz')):
                    with np.load(path) as a:
                        expected=np.zeros_like(a['reward'],dtype=np.float64)
                        for world in range(4):
                            carry=float(a['next_value'][-1,world])
                            for index in range(len(expected)-1,-1,-1):
                                if a['ended'][index,world]:
                                    carry=0. if a['terminal'][index,world] else float(a['next_value'][index,world])
                                carry=.02*float(a['reward'][index,world])+.995*carry
                                expected[index,world]=carry
                        np.testing.assert_allclose(a['returns'],expected,rtol=1e-5,atol=1e-5)
                        np.testing.assert_allclose(a['advantages'],expected-a['value'],rtol=1e-5,atol=1e-5)
                        target_checks.append({'path':str(path),'decisions':int(expected.size),
                            'maximum_return_error':float(np.max(np.abs(a['returns']-expected))),
                            'terminals':int(a['terminal'].sum()),
                            'truncations':int(np.sum(a['ended'] & ~a['terminal']))})
        assert {r['initialization_kind'] for r in starts}=={'nominal','planned-recovery-prefix'}
        for r in starts:
            if r['initialization_kind']=='planned-recovery-prefix':
                assert r['source_seed'] in (761,762) and r['policy_start_time']>=2.-1e-8
                assert r['prefix_applied_pulses'] and abs(r['prefix_applied_pulses'][0]['applied_seconds']-.12)<1e-12
        assert json.loads((root/'prefix/engineering-collapse.json').read_text())['injected']
        if args.long_credit:
            assert json.loads((root/'prefix/engineering-truncation.json').read_text())['injected']
            assert sum(r['decisions'] for r in target_checks)==last_steps
            assert sum(r['terminals'] for r in target_checks)>=1 and sum(r['truncations'] for r in target_checks)>=1
        report={'passed':True,'prefix_bank_sha256':sha256(bank/'report.json'),'actual_optimized_decisions':last_steps,
            'exploration_covariance_sha256':'cb688218b04dd8fc2c0248771ff7e8ac1e0d42ad8e7d279b3c9bbcd46cf2a8e8',
            'initialization_transitions_excluded_from_ppo':True,'both_reset_families_exercised':True,
            'planner_calls_refused_during_all_learner_steps':True,'optimizer_rng_and_initialization_count_resume_verified':True,
            'zero_gpu_steps':True,'results':results,
            'scope':'Engineering smoke only; no physical selection. Resume uses fresh physical worlds, not exact simulator trajectory continuation. Selectable learning requires its separate declared endpoint.'}
        if args.long_credit:report.update(gae_lambda=1.,actual_discounted_target_checks=target_checks,
            engineering_truncation_explicitly_labeled=True)
        if args.wide_actor_batch:report.update(actor_batch=512,critic_batch=128,actual_batch_accounting_verified=True)
        if args.coordinate_readout:
            report['coordination_basis_sha256']=report.pop('exploration_covariance_sha256')
            report.update(raw_action_dim=8,physical_commands=138,physical_muscles=700,native_only=True,raw_likelihood_and_transform_verified=True)
        if args.coordinate_temporal:
            report.update(temporal_rho=.9,critic_dim=3647,history_and_bootstrap_inputs_verified=True,
                shuffled_current_and_previous_means_verified=True)
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    except BaseException as error:
        (root/'failure.json').write_text(json.dumps({'error':repr(error),'completed_segments':len(results)},indent=2)+'\n');raise


if __name__=='__main__':main()
