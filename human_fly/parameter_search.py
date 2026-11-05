"""Episodic readout search with physical acceptance gates; no motor bypass."""
from copy import deepcopy
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F


def readout_commands(features, parameters):
    return torch.tanh(F.linear(features,parameters[0],parameters[1]))


def centered_direction(features, direction):
    """Remove the direction's mean preactivation shift on these training states."""
    return [direction[0],-(direction[0]@features.mean(0))]


@torch.no_grad()
def calibrated_delta(features, center, direction, target_rms):
    """Normalize parameter displacement by independent-command drift after tanh."""
    if not np.isfinite(target_rms) or target_rms<=0:
        raise ValueError('Positive finite command radius required')
    reference=readout_commands(features,center)
    tangent=F.linear(features,direction[0],direction[1])*(1-reference.square())
    norm=float(tangent.square().mean().sqrt())
    if norm<1e-12:raise ValueError('Direction has no measurable effect')
    scale=target_rms/norm
    for _ in range(4):
        candidate=readout_commands(features,[a+scale*b for a,b in zip(center,direction)])
        measured=float((candidate-reference).square().mean().sqrt())
        if measured<1e-12:raise ValueError('Direction was lost to rounding')
        scale*=target_rms/measured
    return [scale*x for x in direction]


def summarize(rows):
    result={}
    for scenario in sorted({r['scenario'] for r in rows}):
        selected=[r for r in rows if r['scenario']==scenario]
        result[scenario]={'trials':len(selected),'survived':sum(r['survived'] for r in selected),
            'invalid':sum(r['invalid'] for r in selected),
            'mean_return':float(np.mean([r['return'] for r in selected])),
            'mean_seconds':float(np.mean([r['seconds'] for r in selected])),
            'mean_stable_fraction':float(np.mean([r['stable_fraction'] for r in selected])),
            'mean_forward_speed':float(np.mean([r['mean_forward_speed'] for r in selected]))}
    return result


def training_accepts(candidate, baseline):
    """No loss of any surviving calm start; forced return must improve."""
    old={(r['scenario'],r['seed']):r for r in baseline}
    if set(old)!={(r['scenario'],r['seed']) for r in candidate}:
        raise ValueError('Acceptance requires exactly paired starts and scenarios')
    a,b=summarize(candidate),summarize(baseline)
    calm=all(not old[(r['scenario'],r['seed'])]['survived'] or r['survived']
        for r in candidate if r['scenario']=='calm')
    calm &= a['calm']['mean_return']>=b['calm']['mean_return']-.005*abs(b['calm']['mean_return'])
    no_new_invalid=all(not r['invalid'] or old[(r['scenario'],r['seed'])]['invalid'] for r in candidate)
    motion=all(.75<=a[s]['mean_forward_speed']<=1.25 and
        a[s]['mean_stable_fraction']>=b[s]['mean_stable_fraction']-.02 for s in a)
    forced=[s for s in a if s!='calm']
    before=np.mean([b[s]['mean_return'] for s in forced]);after=np.mean([a[s]['mean_return'] for s in forced])
    improvement=after>=before+.01*max(abs(before),1.)
    return {'accepted':bool(calm and no_new_invalid and motion and improvement),
        'calm_gate':bool(calm),'no_new_invalid':bool(no_new_invalid),'motion_gate':bool(motion),
        'forced_return_gate':bool(improvement),'forced_return_gain':float(after-before),
        'baseline':b,'candidate':a}


def run(args):
    from datetime import datetime
    import shutil
    from human_fly.balance import recovery_summary,stable
    from human_fly.behavior_anchor import load_behavior_anchor
    from human_fly.imitation import Student
    from human_fly.recovery import RecoveryEnv
    from human_fly.runtime import ZONE
    from human_fly.stage0 import sha256,source_manifest
    if os.environ.get('HUMAN_FLY_DEVICE')!='cpu':
        raise RuntimeError('Use the supervised CPU entry point for this bounded search')
    deadline=float(os.environ['HUMAN_FLY_JOB_DEADLINE_EPOCH'])
    def time_guard():
        if time.time()>deadline-30:raise TimeoutError('Saving before supervisor deadline')
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);generator=torch.Generator().manual_seed(args.seed)
    retained=json.loads(Path('configs/retained-controller.json').read_text())
    checkpoint=Path(retained['checkpoint']);assert sha256(checkpoint)==retained['checkpoint_sha256']
    anchor_path=Path(retained['behavior_anchor']['path'])
    assert sha256(anchor_path)==retained['behavior_anchor']['sha256']
    student=Student(checkpoint,backend='compiled');policy=student.policy
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    frozen={k:v.clone() for k,v in policy.state_dict().items() if not k.startswith('decoder.')}
    observations,anchor_actions,_=load_behavior_anchor(anchor_path,policy.config['observation_dim'],700)
    features=[]
    hook=policy.decoder.register_forward_pre_hook(lambda module,inputs:features.append(inputs[0].detach().clone()))
    with torch.no_grad():
        for batch in observations.split(128):policy.latent_actions(batch)
    hook.remove();features=torch.cat(features)
    parent=[policy.decoder.weight.detach().clone(),policy.decoder.bias.detach().clone()]
    parent_commands=readout_commands(features,parent);accepted_center=parent
    anchor_error=float((policy.expand_actions(parent_commands)-anchor_actions).abs().max())
    if anchor_error>1e-5:raise AssertionError('Cached graph features do not reproduce parent actions')
    def params():return [policy.decoder.weight.detach().clone(),policy.decoder.bias.detach().clone()]
    def install(values):
        with torch.no_grad():
            policy.decoder.weight.copy_(values[0]);policy.decoder.bias.copy_(values[1])
    small=json.loads(Path('configs/fullbody-curriculum-small.json').read_text())
    gentle=deepcopy(small)
    for profile in gentle['push_sequence']['profiles']:profile['force_newtons']=[v*10 for v in profile['force_newtons']]
    gentle['wind']['max_newtons']*=10
    scenarios={'calm':{},'sequence-0.1':small,'sequence-1.0':gentle}
    manifest=source_manifest('full')
    manifest.update(created_at=datetime.now(ZONE).isoformat(),parent=retained,
        arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        method='Antithetic full-episode readout search; physical return plus existing soft pose reward, anchor-calibrated parameter directions; deterministic within each episode.',
        direction_distribution='Mean-centred preactivation direction on cached parent states' if args.center_directions else 'Isotropic parameter direction before command-radius calibration',
        numerical_failure='Explicit absorbing -20 reward; invalid solver transition excluded and never described as a physical fall.',
        training_seeds=list(range(520,524)),guard_seeds=list(range(524,528)),scenarios=scenarios,
        anchor_scope='Only sets a command-space radius; acceptance also requires fresh physical rollouts.',
        cached_feature_max_action_error=anchor_error,
        source_sha256=sha256(Path(__file__)),final_test='Untouched; legacy 1000-1019 excluded')
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    snapshot=args.output/'source_snapshot';snapshot.mkdir()
    for source in Path('human_fly').glob('*.py'):shutil.copy2(source,snapshot/source.name)
    env=RecoveryEnv({},horizon=16.,invalid_mode='terminal',fault_dir=args.output/'invalid')
    physical_steps=0;history=[];accepted=0;started=time.monotonic()

    def evaluate(label,seeds):
        nonlocal physical_steps
        folder=args.output/'trials'/label;folder.mkdir(parents=True,exist_ok=False);rows=[]
        for scenario,config in scenarios.items():
            env.disturbance_config=config
            env.fault_dir=folder/'invalid'/scenario
            for seed in seeds:
                time_guard();observation=env.reset(seed);telemetry=[]
                while True:
                    action,_=student.predict(observation)
                    observation,_,terminated,truncated,info=env.step(action)
                    if not info.get('invalid_transition'):
                        telemetry.append({'time':info['time'],'balance':info['balance']})
                        physical_steps+=1
                    if terminated or truncated:break
                row={'scenario':scenario,'seed':seed,'return':info['episode_return'],
                    'initial_reference_time_seconds':float(env.base.init_time),
                    'valid_control_steps':int(info['steps']),
                    'seconds':info['time'],'survived':bool(truncated and not terminated),
                    'invalid':bool(info.get('invalid_transition')),'physical_fall':info.get('physical_fall'),
                    'invalid_transition':({'time':info['time'],**info['invalid_transition']} if info.get('invalid_transition') else None),
                    'stable_fraction':float(np.mean([stable(r['balance']) for r in telemetry])) if telemetry else 0.,
                    'mean_forward_speed':float(np.mean([r['balance']['com_velocity_world'][0] for r in telemetry])) if telemetry else 0.,
                    'disturbances':info['disturbances'],'applied_pulses':info['applied_pulses']}
                row['recovery']=recovery_summary(telemetry,row) if telemetry else {'classification':'no_valid_physics'}
                (folder/f'{scenario}-{seed}.json').write_text(json.dumps({'metrics':row,'telemetry':telemetry},indent=2)+'\n')
                rows.append(row)
                (folder/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(json.dumps({'stage':label,'summary':summarize(rows),'physical_steps':physical_steps}),flush=True)
        return rows

    def save(name):
        data={'kind':saved['kind'],'config':policy.config,'state_dict':policy.state_dict(),
            'graph_sha256':saved['graph_sha256'],'algorithm':'episodic_readout_search',
            'step':physical_steps,'imitation_parent_step':saved['step'],
            'parent_checkpoint':str(checkpoint),'parent_sha256':sha256(checkpoint),
            'centered_directions':args.center_directions,
            'search_rng':generator.get_state(),'accepted_updates':accepted}
        path=args.output/name;temporary=path.with_suffix('.partial');torch.save(data,temporary);temporary.replace(path)
        return path

    try:
        cached=args.reuse_baseline
        if cached:
            previous=json.loads((cached/'manifest.json').read_text())
            for field in ('msgym_commit','body_commit','versions','files','dependency_lock_sha256','scenarios','training_seeds','guard_seeds'):
                assert previous[field]==manifest[field],('Cached baseline mismatch',field)
            assert previous['parent']['checkpoint_sha256']==retained['checkpoint_sha256']
            assert previous['parent']['behavior_anchor']['sha256']==retained['behavior_anchor']['sha256']
            assert previous['experiment_source_sha256'].keys()==manifest['experiment_source_sha256'].keys()
            for filename,expected in previous['experiment_source_sha256'].items():
                source=Path(filename)
                if source.name!=Path(__file__).name:
                    assert sha256(source)==expected==sha256(cached/'source_snapshot'/source.name),('Changed cached physics/controller source',filename)
            baseline=json.loads((cached/'trials/initial-training/results.json').read_text())
            guard=json.loads((cached/'trials/initial-guard/results.json').read_text())
            for rows,seeds in ((baseline,range(520,524)),(guard,range(524,528))):
                assert len(rows)==12 and {(r['scenario'],r['seed']) for r in rows}=={(s,n) for s in scenarios for n in seeds}
        else:baseline=evaluate('initial-training',range(520,524))
        repeated=evaluate('deterministic-reset-check',[520])
        def verify_repeat(repeated,original_rows):
            for row in repeated:
                original=next(r for r in original_rows if r['scenario']==row['scenario'] and r['seed']==row['seed'])
                for field in ('return','seconds','survived','invalid','stable_fraction','mean_forward_speed','applied_pulses','valid_control_steps','initial_reference_time_seconds'):
                    assert row[field]==original[field],('reset repeat mismatch',row['scenario'],field)
        verify_repeat(repeated,baseline)
        if cached:
            guard_repeated=evaluate('guard-reset-check',[524]);verify_repeat(guard_repeated,guard)
            for old,new,seed in (('initial-training','deterministic-reset-check',520),('initial-guard','guard-reset-check',524)):
                for scenario in scenarios:
                    filename=f'{scenario}-{seed}.json'
                    before=json.loads((cached/'trials'/old/filename).read_text())['telemetry']
                    after=json.loads((args.output/'trials'/new/filename).read_text())['telemetry']
                    assert before==after,('Cached telemetry changed',scenario,seed)
            paths=[cached/'manifest.json',cached/'trials/initial-training/results.json',cached/'trials/initial-guard/results.json']
            (args.output/'reused-baselines.json').write_text(json.dumps({'source':str(cached),
                'files':{str(p):sha256(p) for p in paths},'training':summarize(baseline),'guard':summarize(guard),
                'physical_steps_reused':sum(r['valid_control_steps'] for r in baseline+guard),
                'repeated_seeds':[520,524],'complete_balance_telemetry_bit_identical':True,
                'scope':'Cached parent measurements excluded from new physical-step count; both partitions have exact repeated physical checks.'},indent=2)+'\n')
        (args.output/'reset-check.json').write_text(json.dumps({'passed':True,'seed':520,
            'additional_guard_seed':524 if cached else None,
            'scenarios':list(scenarios),'scope':'Repeated deterministic full episodes; identical returns, duration, motion metrics and applied pulses. Cache reuse additionally checks complete balance telemetry.'},indent=2)+'\n')
        if not cached:guard=evaluate('initial-guard',range(524,528))
        for iteration in range(args.iterations):
            center=params();directions=[];scores=[];best_sample=None;accepted_before=accepted
            for index in range(args.directions):
                time_guard()
                raw=[torch.randn(x.shape,generator=generator) for x in center]
                if args.center_directions:raw=centered_direction(features,raw)
                delta=calibrated_delta(features,center,raw,args.radius)
                torch.save({'center':center,'delta':delta},args.output/f'i{iteration}-direction-{index}.pt')
                pair=[]
                for sign in (1,-1):
                    install([a+sign*b for a,b in zip(center,delta)])
                    rows=evaluate(f'i{iteration}-d{index}-s{sign}',range(520,524))
                    score=float(np.mean([r['return'] for r in rows]));pair.append(score)
                    gate=training_accepts(rows,baseline)
                    if gate['accepted'] and (best_sample is None or score>best_sample['score']):
                        best_sample={'index':index,'sign':sign,'score':score,'parameters':params(),'rows':rows,'gate':gate}
                directions.append(delta);scores.append(pair);install(center)
            differences=np.asarray([a-b for a,b in scores]);norm=float(np.linalg.norm(differences))
            if norm<1e-9:
                history.append({'iteration':iteration,'decision':'no_return_signal'});break
            direction=[sum(float(weight/norm)*delta[k] for weight,delta in zip(differences,directions)) for k in range(2)]
            outcome={'iteration':iteration,'pair_scores':scores,'proposals':[]}
            # Radius ladder declared before any development evaluation.
            for fraction in (.5,1.,2.):
                delta=calibrated_delta(features,center,direction,args.radius*fraction)
                proposed=[a+b for a,b in zip(center,delta)]
                drift=readout_commands(features,proposed)-parent_commands
                drift_report={'rms':float(drift.square().mean().sqrt()),'max':float(drift.abs().max())}
                if drift_report['rms']>.005 or drift_report['max']>.05:
                    outcome['proposals'].append({'fraction':fraction,'anchor_drift':drift_report,'decision':'outside_parent_radius'});continue
                install(proposed)
                candidate=evaluate(f'i{iteration}-proposal-{fraction:g}',range(520,524))
                gate=training_accepts(candidate,baseline)
                decision={'fraction':fraction,'anchor_drift':drift_report,'training_gate':gate,
                    'proposal_checkpoint':str(save(f'i{iteration}-proposal-{fraction:g}.pt'))}
                if gate['accepted']:
                    candidate_guard=evaluate(f'i{iteration}-guard-{fraction:g}',range(524,528))
                    guard_gate=training_accepts(candidate_guard,guard);decision['guard_gate']=guard_gate
                    if guard_gate['accepted']:
                        accepted+=1;baseline=candidate;guard=candidate_guard;accepted_center=params()
                        decision['checkpoint']=str(save(f'accepted-{accepted:02}.pt'))
                        outcome['proposals'].append(decision);break
                install(center);outcome['proposals'].append(decision)
            # One fallback uses an already tested feasible direction; the
            # separate guard is still required before accepting it.
            if accepted==accepted_before and best_sample is not None:
                proposed=best_sample['parameters']
                drift=readout_commands(features,proposed)-parent_commands
                if float(drift.square().mean().sqrt())<=.005 and float(drift.abs().max())<=.05:
                    install(proposed)
                    candidate_guard=evaluate(f'i{iteration}-best-direction-guard',range(524,528))
                    gate=training_accepts(candidate_guard,guard)
                    outcome['best_direction']={'index':best_sample['index'],'sign':best_sample['sign'],
                        'training_gate':best_sample['gate'],'guard_gate':gate,
                        'proposal_checkpoint':str(save(f'i{iteration}-best-direction.pt'))}
                    if gate['accepted']:
                        accepted+=1;baseline=best_sample['rows'];guard=candidate_guard;accepted_center=params()
                        outcome['best_direction']['checkpoint']=str(save(f'accepted-{accepted:02}.pt'))
                    else:install(center)
            history.append(outcome)
            (args.output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        (args.output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        final=save('final.pt')
        assert all(torch.equal(value,policy.state_dict()[name]) for name,value in frozen.items())
        equal_parent=all(torch.equal(value,policy.state_dict()[name]) for name,value in saved['state_dict'].items())
        if accepted==0:assert equal_parent
        report={'accepted_updates':accepted,'physical_steps':physical_steps,'checkpoint':str(final),
            'checkpoint_sha256':sha256(final),'elapsed_seconds':time.monotonic()-started,
            'training':summarize(baseline),'guard':summarize(guard),'non_readout_parameters_unchanged':True,
            'actor_weights_equal_parent':equal_parent,
            'status':'Requires development gates; never promote from training scores alone.'}
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    except BaseException:
        install(accepted_center);save('interrupted-center.pt');raise
    finally:env.close()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--iterations',type=int,default=2);p.add_argument('--directions',type=int,default=6)
    p.add_argument('--radius',type=float,default=.001);p.add_argument('--seed',type=int,default=41)
    p.add_argument('--center-directions',action='store_true')
    p.add_argument('--reuse-baseline',type=Path,help='Completed compatible search training root; verified before reusing parent measurements')
    run(p.parse_args())
