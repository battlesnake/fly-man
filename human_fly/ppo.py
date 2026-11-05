"""Bounded PPO refinement of a full-body graph actor; physical recovery task.

Raw Gaussian samples are logged for likelihoods; clipping and the upstream
sigmoid are deterministic action transforms. A small offline imitation term
anchors calm behaviour without a strict upper-body pose target during recovery.
"""
import argparse
from collections import defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import time

import numpy as np
import torch
from torch import nn

from human_fly.imitation import checkpoint_policy, load_datasets, losses
from human_fly.behavior_anchor import load_behavior_anchor, behavior_kl, actor_parameters
from human_fly.recovery import RecoveryEnv, NumericalDynamicsError
from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import sha256, source_manifest


def advantages(rewards, values, next_values, terminated, ended, gamma=.99, lam=.95):
    """Bootstrap truncations, but never propagate GAE across any episode reset."""
    result = np.zeros_like(rewards,dtype=np.float32)
    carry = 0.
    for i in range(len(rewards)-1,-1,-1):
        delta = rewards[i]+gamma*next_values[i]*(1.-terminated[i])-values[i]
        carry = delta+gamma*lam*(1.-ended[i])*carry
        result[i] = carry
    return result, result+values


def gaussian_log_prob(raw, mean, std):
    return torch.distributions.Normal(mean,std).log_prob(raw).sum(-1)


def clipped_objective(log_prob, old_log_prob, advantage, clip=.2):
    difference = log_prob-old_log_prob
    ratio = torch.exp(difference)
    loss = -torch.minimum(ratio*advantage,ratio.clamp(1.-clip,1.+clip)*advantage).mean()
    kl = ((ratio-1.)-difference).mean()
    return loss,kl


def atomic_save(data,path):
    temporary = path.with_suffix('.pt.partial')
    torch.save(data,temporary)
    temporary.replace(path)


def command_anchor_targets(targets,groups):
    for members in groups:
        if not torch.equal(targets[:,members],targets[:,members[0],None].expand(-1,len(members))):
            raise ValueError('Command-space anchor requires identical teacher commands within each group')
    return targets[:,[members[0] for members in groups]]


def train(args):
    if min(args.steps,args.rollout,args.batch,args.epochs) < 1 or not 0 < args.std <= .2 or args.max_invalid_episodes < 0:
        raise ValueError('Invalid PPO experiment size or action noise')
    if not 0<args.gamma<=1 or not 0<=args.gae_lambda<=1 or args.critic_warmup_updates<0:
        raise ValueError('Invalid advantage or warmup configuration')
    if not np.isfinite(args.reward_scale) or args.reward_scale<=0:
        raise ValueError('Critic reward scale must be positive and finite')
    if not np.isfinite([args.anchor_weight,args.behavior_weight,args.behavior_std]).all() or min(args.anchor_weight,args.behavior_weight)<0 or args.behavior_std<=0:
        raise ValueError('Invalid anchor weights or behavior scale')
    if args.behavior_weight and args.behavior_data is None:
        raise ValueError('Behavior regularization requires a provenance-checked dataset')
    device = args.device
    from human_fly.pacing import CudaPacer
    pacer = CudaPacer(torch, device)
    allocator = None
    if device == 'cuda:0':
        from human_fly.cuda import configure_allocator
        allocator = configure_allocator(torch,2_000_000_000)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed+1)
    saved = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    policy = checkpoint_policy(saved,backend='compiled').to(device)
    if policy.config['action_dim'] != 700:
        raise ValueError('Recovery PPO requires the articulated full-body actor')
    latent_actions = getattr(policy,'latent_actions',policy.forward)
    expand_actions = getattr(policy,'expand_actions',lambda action:action)
    from human_fly.biomechanics import FEATURE_SIZE, FEATURE_VERSION, REWARD_VERSION
    biomechanical = getattr(args,'biomechanical',False)
    actor_balance_version = policy.config.get('balance_feature_version')
    from human_fly.sensory import READOUT_VERSIONS
    if actor_balance_version in READOUT_VERSIONS:
        raise ValueError('Readout RL requires its separately qualified vector trainer')
    critic_dimension = policy.config['observation_dim']+(FEATURE_SIZE if biomechanical and not actor_balance_version else 0)
    critic = nn.Sequential(nn.Linear(critic_dimension,128),nn.Tanh(),
                           nn.Linear(128,128),nn.Tanh(),nn.Linear(128,1)).to(device)
    trainable=actor_parameters(policy,args.actor_scope)
    actor_optimizer = torch.optim.Adam(trainable,lr=args.learning_rate)
    value_optimizer = torch.optim.Adam(critic.parameters(),lr=3e-4)
    anchor_x=anchor_y=None;anchor_provenance=[]
    if args.anchor_weight:
        anchor_x,anchor_y,anchor_provenance = load_datasets(args.anchor_data)
        if anchor_x.shape[1] != policy.config['observation_dim'] or anchor_y.shape[1] != 700:
            raise ValueError('Anchor dataset does not match the full body')
    anchor_predict = policy
    if args.anchor_weight and args.anchor_space=='commands' and policy.config.get('muscle_groups'):
        anchor_y=command_anchor_targets(anchor_y,policy.config['muscle_groups'])
        anchor_predict=latent_actions
    behavior_x=behavior_y=None;behavior_provenance=None
    if args.behavior_weight:
        behavior_x,behavior_y,behavior_provenance=load_behavior_anchor(args.behavior_data,policy.config['observation_dim'],700)
        if actor_balance_version:
            expected=(saved.get('behavior_anchor_checkpoint_sha256') if saved.get('algorithm')=='ppo' else sha256(args.checkpoint))
            if behavior_provenance['checkpoint_sha256']!=expected or behavior_provenance.get('balance_feature_version')!=actor_balance_version:
                raise ValueError('Balance actor requires its exact converted-initializer behavior archive and feature version')
        if policy.config.get('muscle_groups'):
            behavior_y=command_anchor_targets(behavior_y,policy.config['muscle_groups'])
    if saved.get('algorithm') == 'ppo':
        if saved.get('biomechanical',False)!=biomechanical:
            raise ValueError('Resume must preserve the critic and physical-objective version')
        if biomechanical and (saved.get('critic_observation_version')!=FEATURE_VERSION or saved.get('reward_version')!=REWARD_VERSION):
            raise ValueError('Biomechanics feature/reward versions differ from checkpoint')
        if saved.get('actor_scope','all')!=args.actor_scope:
            raise ValueError('Resume must preserve actor optimizer parameter scope')
        if saved.get('critic_reward_scale',1.)!=args.reward_scale:
            raise ValueError('Resume must preserve critic reward units')
        critic.load_state_dict(saved['critic'])
        actor_optimizer.load_state_dict(saved['actor_optimizer'])
        value_optimizer.load_state_dict(saved['value_optimizer'])
        # Resume model/optimizers, but explicitly use fresh physical episodes.
        for group in actor_optimizer.param_groups:
            group['lr'] = args.learning_rate
    task_config = json.loads(args.disturbances.read_text()) if args.disturbances else {}
    env = RecoveryEnv(task_config,args.horizon,args.output/'failures',args.invalid_dynamics,args.max_generalized_speed,args.calm_probability,biomechanical,actor_balance_version)
    args.output.mkdir(parents=True,exist_ok=False)
    manifest = source_manifest('full')
    manifest.update(created_at=datetime.now(ZONE).isoformat(), algorithm='ppo', device=device,
                    cuda_dependency_lock_sha256=sha256(ROOT/'requirements-cuda.lock') if device=='cuda:0' else None,
                    allocator=allocator, pacing=pacer.report(), parent={'path':str(args.checkpoint),'sha256':sha256(args.checkpoint)},
                    args={k:str(v) if isinstance(v,Path) else [str(x) for x in v] if isinstance(v,list) else v for k,v in vars(args).items()},
                    policy_config=policy.config, anchor_episodes=anchor_provenance,behavior_anchor=behavior_provenance,
                    critic_observation_version=FEATURE_VERSION if biomechanical else 'actor-observation',
                    actor_balance_feature_version=actor_balance_version,critic_observation_dimension=critic_dimension,
                    reward_version=REWARD_VERSION if biomechanical else 'legacy-physical',
                    task='physical straight-walk recovery; fixed world-X 1 m/s command, external cyclic references retained',
                    action_distribution='Normal in controller command space; fixed std; raw samples scored before fixed muscle expansion, clipping and upstream sigmoid',
                    control_dimensions=getattr(policy,'control_dim',700),physical_muscle_actions=700,
                    actor_scope=args.actor_scope,trainable_actor_parameters=sum(p.numel() for p in trainable),
                    numerical_failure_handling='Abort by default. Opt-in terminal mode rejects the reset/invalid state, returns the last finite observation as an absorbing failure with reward -20 and no bootstrap; counted separately from valid physics and falls.',
                    normalization='frozen released full-body teacher normalizer, CycleFrame(1)',
                    resume_scope='model/optimizers plus new training episodes; no exact simulator continuation')
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for source in (ROOT/'human_fly').glob('*.py'):
        target = args.output/'source_snapshot'/source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(source,target)
    stopped = False
    def stop(signum,frame):
        nonlocal stopped
        stopped = True
    handlers = {s:signal.signal(s,stop) for s in (signal.SIGTERM,signal.SIGINT)}
    started = time.monotonic()
    deadline = min(time.time()+args.seconds,float(os.environ.get('HUMAN_FLY_JOB_DEADLINE_EPOCH','inf'))-5.)
    total = 0
    update = 0
    episode = 0
    invalid_terminals = 0
    invalid_attempts = 0
    episodes = []
    obs = env.reset(args.seed+20000)
    history = []
    def checkpoint():
        data = {'kind':saved['kind'],'config':policy.config,'state_dict':policy.state_dict(),
                'graph_sha256':saved['graph_sha256'],'step':total,'algorithm':'ppo',
                'critic':critic.state_dict(),'actor_optimizer':actor_optimizer.state_dict(),
                'value_optimizer':value_optimizer.state_dict(),'parent_checkpoint':str(args.checkpoint),
                'environment_steps_this_run':total,'updates_this_run':update,
                'valid_physical_steps_this_run':total-invalid_terminals,
                'numerical_failure_terminals_this_run':invalid_terminals,
                'numerical_failure_attempts_this_run':invalid_attempts,
                'distribution_std':args.std,'torch_rng':torch.get_rng_state(),
                'actor_scope':args.actor_scope,
                'behavior_anchor_checkpoint_sha256':behavior_provenance['checkpoint_sha256'] if behavior_provenance else None,
                'biomechanical':biomechanical,
                'critic_observation_version':FEATURE_VERSION if biomechanical else 'actor-observation',
                'reward_version':REWARD_VERSION if biomechanical else 'legacy-physical',
                'critic_reward_scale':args.reward_scale,
                'sampling_rng':generator.get_state(),'numpy_rng':rng.bit_generator.state,
                'cuda_rng':torch.cuda.get_rng_state(0) if device=='cuda:0' else None}
        path = args.output/f'checkpoint-{total:07}.pt'
        atomic_save(data,path)
        return path
    try:
        with (args.output/'history.jsonl').open('x') as log:
            while total < args.steps and not stopped and time.time()<deadline:
                buffer = defaultdict(list)
                policy.eval()
                for _ in range(min(args.rollout,args.steps-total)):
                    if stopped or time.time()>=deadline:
                        break
                    x = torch.as_tensor(obs,device=device)[None]
                    critic_obs = env.critic_observation(obs)
                    cx = torch.as_tensor(critic_obs,device=device)[None]
                    with torch.no_grad(), pacer.block():
                        mean = latent_actions(x)
                        raw = mean+args.std*torch.randn(mean.shape,device=device,generator=generator)
                        lp = gaussian_log_prob(raw,mean,args.std)
                        value = critic(cx).flatten()
                    raw_cpu = raw[0].cpu().numpy()
                    physical_action = expand_actions(raw)[0].detach().cpu().numpy()
                    next_obs,reward,terminated,truncated,info = env.step(physical_action)
                    if info.get('invalid_transition'):
                        invalid_attempts += 1
                        invalid_terminals += 1
                        if invalid_terminals > args.max_invalid_episodes:
                            # Roll back the count of this unaccepted terminal before
                            # checkpointing; its complete fault snapshot is retained.
                            invalid_terminals -= 1
                            raise RuntimeError('Numerical-failure episode limit exceeded; stopping experiment')
                    with torch.no_grad(), pacer.block():
                        next_value = critic(torch.as_tensor(env.critic_observation(next_obs),device=device)[None]).item()
                    for name,item in (('obs',obs.copy()),('raw',raw_cpu),('mean',mean[0].detach().cpu().numpy()),
                                      ('log_prob',lp.item()),('value',value.item()),('next_value',next_value),
                                      ('reward',reward),('critic_obs',critic_obs.copy()),('terminated',terminated),('ended',terminated or truncated)):
                        buffer[name].append(item)
                    total += 1
                    obs = next_obs
                    if terminated or truncated:
                        episodes.append({**info,'terminated':terminated,'truncated':truncated})
                        with (args.output/'episodes.jsonl').open('a') as stream:
                            stream.write(json.dumps(episodes[-1])+'\n')
                        episode += 1
                        obs = env.reset(args.seed+20000+episode)
                if stopped or time.time()>=deadline or len(buffer['obs']) < 2:
                    break
                b = {k:np.asarray(v) for k,v in buffer.items()}
                # Scale value-learning targets, preserving logged physical rewards.
                # Standardized actor advantages remove a common positive scale;
                # fitting a finite neural critic can nevertheless differ by scale.
                adv,returns = advantages(b['reward']*args.reward_scale,b['value'],b['next_value'],b['terminated'],b['ended'],args.gamma,args.gae_lambda)
                target_variance=float(np.var(returns))
                value_diagnostics={'critic_reward_scale':args.reward_scale,
                    'old_value_mean':float(b['value'].mean()),'gae_target_mean':float(returns.mean()),
                    'gae_target_std':float(returns.std()),
                    'old_value_explained_variance_on_gae_targets':1.-float(np.var(returns-b['value']))/target_variance if target_variance>1e-12 else None}
                adv = (adv-adv.mean())/(adv.std()+1e-8)
                x = torch.as_tensor(b['obs'],device=device)
                cx = torch.as_tensor(b['critic_obs'],device=device)
                raw = torch.as_tensor(b['raw'],device=device)
                old_lp = torch.as_tensor(b['log_prob'],device=device,dtype=torch.float32)
                old_mean = torch.as_tensor(b['mean'],device=device)
                advantage = torch.as_tensor(adv,device=device)
                target = torch.as_tensor(returns,device=device,dtype=torch.float32)
                stats = defaultdict(list)
                early_stop = False
                value_updates = 0
                # Fit the critic independently: actor trust-region stopping must
                # not leave the value estimator trained on only a few batches.
                for epoch in range(args.epochs):
                    order = rng.permutation(len(x))
                    for start in range(0,len(x),args.batch):
                        if stopped or time.time()>=deadline:
                            break
                        indices = torch.as_tensor(order[start:start+args.batch],device=device)
                        with pacer.block():
                            value_loss = .5*(critic(cx[indices]).flatten()-target[indices]).square().mean()
                            if not torch.isfinite(value_loss):
                                raise RuntimeError('Non-finite critic objective')
                            value_optimizer.zero_grad(set_to_none=True)
                            value_loss.backward()
                            value_norm = torch.nn.utils.clip_grad_norm_(critic.parameters(),1.)
                            if not torch.isfinite(value_norm):
                                raise RuntimeError('Non-finite critic gradient')
                            value_optimizer.step()
                            stats['value_loss'].append(float(value_loss.detach()))
                            value_updates += 1
                for epoch in range(args.epochs if update>=args.critic_warmup_updates else 0):
                    for start in range(0,len(x),args.batch):
                        # An independently shuffled permutation for each epoch.
                        if start == 0:
                            order = rng.permutation(len(x))
                        indices = torch.as_tensor(order[start:start+args.batch],device=device)
                        if stopped or time.time()>=deadline:
                            early_stop = True
                            break
                        with pacer.block():
                            prediction = latent_actions(x[indices])
                            lp = gaussian_log_prob(raw[indices],prediction,args.std)
                            actor_loss,approx_kl = clipped_objective(lp,old_lp[indices],advantage[indices])
                            exact_kl = .5*((prediction-old_mean[indices])/args.std).square().sum(-1).mean()
                            if float(exact_kl.detach()) > args.target_kl:
                                early_stop = True
                                break
                            anchor_loss=torch.zeros((),device=device)
                            if args.anchor_weight:
                                anchor_indices = torch.as_tensor(rng.integers(len(anchor_x),size=len(indices)))
                                anchor_prediction = anchor_predict(anchor_x[anchor_indices].to(device))
                                a,e = losses(anchor_prediction,anchor_y[anchor_indices].to(device))
                                anchor_loss=a+e
                            preservation=torch.zeros((),device=device)
                            if args.behavior_weight:
                                bi=torch.as_tensor(rng.integers(len(behavior_x),size=len(indices)))
                                preservation=behavior_kl(latent_actions(behavior_x[bi].to(device)),behavior_y[bi].to(device),args.behavior_std)
                            loss = actor_loss+args.anchor_weight*anchor_loss+args.behavior_weight*preservation
                            if not torch.isfinite(loss):
                                raise RuntimeError('Non-finite actor objective')
                            actor_optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            norm = torch.nn.utils.clip_grad_norm_(trainable,.5)
                            if not torch.isfinite(norm):
                                raise RuntimeError('Non-finite actor gradient')
                            actor_optimizer.step()
                            for key,value in (('actor_loss',actor_loss),
                                              ('anchor_loss',anchor_loss),('behavior_kl',preservation),('exact_kl',exact_kl),('approx_kl',approx_kl)):
                                stats[key].append(float(value.detach()))
                    if early_stop:
                        break
                update += 1
                entry = {'steps':total,'update':update,'elapsed_seconds':time.monotonic()-started,
                         'mean_rollout_reward':float(b['reward'].mean()),'episodes':episode,
                         'recent_mean_duration_seconds':float(np.mean([r['time'] for r in episodes[-20:]])) if episodes else None,
                         'recent_fall_fraction':float(np.mean([r['physical_fall'] is not None for r in episodes[-20:]])) if episodes else None,
                         'numerical_failure_terminals':invalid_terminals,
                         'pacing':pacer.report(),'early_stop':early_stop,'actor_updates':len(stats['actor_loss']),
                         'value_updates':value_updates,'critic_warmup':update<=args.critic_warmup_updates,
                         **value_diagnostics,
                         **{k:float(np.mean(v)) for k,v in stats.items() if v}}
                history.append(entry)
                log.write(json.dumps(entry)+'\n'); log.flush()
                print(json.dumps(entry),flush=True)
                if update%args.save_every==0:
                    checkpoint()
                del x,cx,raw,old_lp,old_mean,advantage,target
            final = checkpoint()
            report = {'steps':total,'updates':update,'episodes':episode,'checkpoint':str(final),
                      'valid_physical_steps':total-invalid_terminals,'numerical_failure_terminals':invalid_terminals,
                      'pacing':pacer.report(),'wall_seconds':time.monotonic()-started,'stopped_early':total<args.steps,
                      'scope':'Training results, not held-out recovery evaluation'}
            (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    except BaseException as error:
        if isinstance(error,NumericalDynamicsError):
            invalid_attempts += 1
        emergency = checkpoint()
        failure = {'error_type':type(error).__name__,'error':str(error),
                   'steps':total,'updates':update,'episodes':episode,
                   'checkpoint':str(emergency),'elapsed_seconds':time.monotonic()-started,
                   'valid_physical_steps':total-invalid_terminals,
                   'numerical_failure_terminals':invalid_terminals,'numerical_failure_attempts':invalid_attempts,
                   'scope':'Interrupted experiment; requested training budget was not completed'}
        (args.output/'failure.json').write_text(json.dumps(failure,indent=2)+'\n')
        raise
    finally:
        env.close()
        for signum,handler in handlers.items():
            signal.signal(signum,handler)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--anchor-data',type=Path,nargs='+',default=[ROOT/'artifacts/imitation/fullbody-teacher-train'])
    p.add_argument('--disturbances',type=Path,default=ROOT/'configs/fullbody-training.json')
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    p.add_argument('--steps',type=int,default=20000)
    p.add_argument('--rollout',type=int,default=512)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--learning-rate',type=float,default=1e-5)
    p.add_argument('--actor-scope',choices=('all','decoder','balance_encoder'),default='all',help='Train all actor parameters, only readout, or only the added balance sensory projection; no graph bypass')
    p.add_argument('--biomechanical',action='store_true',help='Opt-in aligned centroidal critic and versioned recovery reward; actor interface unchanged')
    p.add_argument('--anchor-weight',type=float,default=.1)
    p.add_argument('--behavior-data',type=Path,help='Initializer actions on its own physically visited training states')
    p.add_argument('--behavior-weight',type=float,default=0.)
    p.add_argument('--behavior-std',type=float,default=.01,help='Fixed scale of independent-command Gaussian preservation KL')
    p.add_argument('--calm-probability',type=float,default=0.,help='Seeded fraction of training episodes without disturbances')
    p.add_argument('--critic-warmup-updates',type=int,default=0,help='Initial rollout updates fit only the critic')
    p.add_argument('--gamma',type=float,default=.99)
    p.add_argument('--reward-scale',type=float,default=1.,help='Positive scale for critic/GAE rewards; raw physical episode rewards remain unchanged')
    p.add_argument('--gae-lambda',type=float,default=.95)
    p.add_argument('--anchor-space',choices=('muscles','commands'),default='muscles',
                   help='Commands weights each muscle group equally; muscles retains the original 700-channel anchor')
    p.add_argument('--std',type=float,default=.025)
    p.add_argument('--target-kl',type=float,default=.1)
    p.add_argument('--horizon',type=float,default=6.)
    p.add_argument('--save-every',type=int,default=5)
    p.add_argument('--seconds',type=float,default=1200)
    p.add_argument('--seed',type=int,default=30)
    p.add_argument('--invalid-dynamics',choices=('abort','terminal'),default='abort')
    p.add_argument('--max-invalid-episodes',type=int,default=3,
                   help='Abort even in terminal mode if more numerical failures occur')
    p.add_argument('--max-generalized-speed',type=float,
                   help='Optional generous numerical envelope in native qvel units; distinct from a physical fall')
    train(p.parse_args())
