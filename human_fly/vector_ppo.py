"""Bounded native/Warp PPO with explicitly versioned action preservation."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import time
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from human_fly.imitation import checkpoint_policy
from human_fly.behavior_anchor import actor_parameters,load_behavior_anchor,behavior_kl,soft_command_prior
from human_fly.ppo import advantages,gaussian_log_prob,clipped_objective,command_anchor_targets,atomic_save
from human_fly.stage0 import sha256,source_manifest
from human_fly.warp_recovery import WarpRecovery,MEASUREMENT_VERSION


@torch.no_grad()
def preservation(policy,x,y):
    values=[]
    for start in range(0,len(x),128):
        delta=(policy.latent_actions(x[start:start+128])-y[start:start+128])/.02
        values.append(.5*delta.square().sum(-1))
    a=torch.cat(values).numpy()
    return {'mean':float(a.mean()),'p95':float(np.percentile(a,95)),'max':float(a.max()),
            'passed':bool(a.mean()<=.1 and np.percentile(a,95)<=.3 and a.max()<=2.)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',type=Path)
    p.add_argument('--bank',type=Path,default=Path('artifacts/verification/warp-vector-bank-20261102'))
    p.add_argument('--worlds',type=int,default=16);p.add_argument('--steps',type=int)
    actors=p.add_mutually_exclusive_group()
    actors.add_argument('--impact',action='store_true',help='Qualified force-cued sensory encoder; original gait weights frozen')
    actors.add_argument('--impact-readout',action='store_true',help='Separately qualified load-gated graph-output adapter')
    actors.add_argument('--stability-readout',action='store_true',help='Native always-active graph correction with weak action prior')
    actors.add_argument('--coordinate-readout',action='store_true',help='Native eight-coordinate graph correction; separately qualified')
    p.add_argument('--coordination-basis',type=Path,help='Qualified eight-column basis source; not a full-rank exploration covariance')
    p.add_argument('--readout-warmstart',action='store_true',help='Initialize from the separately pinned qualified supervised readout fit')
    p.add_argument('--exploration-covariance',type=Path,help='Qualified fixed spatial covariance, with full Gaussian likelihoods')
    p.add_argument('--temporal-rho',type=float,help='Conditional AR(1), qualified native actors only; fresh history at rollout boundaries')
    p.add_argument('--audit-temporal-collection',action='store_true',help='Engineering-only histories; 768 decisions, or declared coordinate 4096 qualification')
    p.add_argument('--invalid-dynamics',choices=('abort','terminal'),default='abort')
    p.add_argument('--early-collapse',action='store_true',help='Versioned training-only low/tilted termination; native gates unchanged')
    p.add_argument('--native-physics',action='store_true',help='Qualified four-world native CPU collector')
    p.add_argument('--native-workers',type=int,choices=(0,2),default=2)
    p.add_argument('--recovery-prefix-bank',type=Path,help='Qualified native recovery initializations with a separately declared fixed endpoint')
    p.add_argument('--long-credit',action='store_true',help='Separately declared prefix experiment with GAE lambda 1')
    p.add_argument('--wide-actor-batch',action='store_true',help='Declared lambda=1 prefix experiment: actor batch 512, critic batch 128')
    p.add_argument('--audit-credit-collection',action='store_true',help='Engineering-only actual lambda=1 targets; at most 768 decisions (4096 for wide actor batches)')
    p.add_argument('--max-invalid-episodes',type=int,default=3)
    p.add_argument('--rollout',type=int,default=256);p.add_argument('--batch',type=int,default=128)
    p.add_argument('--epochs',type=int,default=3);p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--horizon',type=float,default=16.);p.add_argument('--seed',type=int,default=2711)
    p.add_argument('--seconds',type=float,default=1500.)
    args=p.parse_args();continuous=args.stability_readout or args.coordinate_readout
    readout=args.impact_readout or continuous;impact=args.impact or readout
    hard_preservation=not continuous
    temporal=args.temporal_rho is not None
    coordinate_temporal=args.coordinate_readout and temporal
    if args.coordinate_readout and (not args.native_physics or not args.readout_warmstart or not args.long_credit
            or not args.wide_actor_batch or not args.recovery_prefix_bank or not args.coordination_basis
            or args.exploration_covariance):
        p.error('Coordinate actor requires its native wide-batch prefix method and a separate basis, without legacy exploration')
    if coordinate_temporal and args.temporal_rho!=.9:
        p.error('Coordinate temporal method requires its declared rho=.9')
    if args.coordination_basis and not args.coordinate_readout:p.error('Coordination basis requires coordinate actor')
    if args.wide_actor_batch and (not args.long_credit or not args.recovery_prefix_bank or args.batch!=128):
        p.error('Wide actor batches require the declared lambda=1 prefix method and critic batch 128')
    actor_batch=512 if args.wide_actor_batch else args.batch
    wide_engineering=args.wide_actor_batch and args.audit_credit_collection
    if wide_engineering:
        engineering_name=('prefix-coordinate-temporal-ppo-20261104' if coordinate_temporal else
                          'prefix-coordinate-ppo-20261104' if args.coordinate_readout else 'prefix-wide-batch-ppo-20261104')
        if (args.steps not in (3072,4096) or args.rollout!=256 or args.epochs!=3 or args.warmup!=2
                or args.seed!=3511 or args.output.parent!=Path('artifacts/verification')/engineering_name):
            p.error('Wide-batch engineering is restricted to its declared 3072/4096 qualification')
        if coordinate_temporal and not args.audit_temporal_collection:
            p.error('Coordinate temporal engineering requires actual history snapshots')
    if temporal and not coordinate_temporal and (not args.stability_readout or not args.native_physics or not args.exploration_covariance):
        p.error('Temporal exploration requires native stability correction and a qualified covariance')
    if temporal and (not np.isfinite(args.temporal_rho) or not 0<=args.temporal_rho<1):
        p.error('Temporal correlation must be finite and in [0,1)')
    if args.readout_warmstart and not readout:p.error('--readout-warmstart requires a readout actor')
    if continuous and (not args.native_physics or not args.readout_warmstart):
        p.error('Stability correction requires native physics and supervised-readout warmstart')
    if args.recovery_prefix_bank and (not args.native_physics or not continuous or (temporal and not coordinate_temporal) or args.horizon<8.):
        p.error('Recovery prefixes require native continuous readout, horizon >=8, and a declared exploration method')
    if args.long_credit and not args.recovery_prefix_bank:
        p.error('Long credit requires the separately qualified native prefix collector')
    gae_lambda=1. if args.long_credit else .98
    trainer='native-vector-ppo-v1' if args.native_physics else 'warp-vector-ppo-v1'
    if temporal:trainer='native-temporal-ppo-v1'
    if args.recovery_prefix_bank:trainer='native-prefix-ppo-v1'
    if args.long_credit:trainer='native-prefix-long-credit-ppo-v1'
    if args.wide_actor_batch:trainer='native-prefix-wide-batch-ppo-v1'
    if args.coordinate_readout:trainer='native-prefix-coordinate-ppo-v1'
    if coordinate_temporal:trainer='native-prefix-coordinate-temporal-ppo-v1'
    measurement_version='aligned-centroidal-v1' if args.native_physics else MEASUREMENT_VERSION
    if args.native_physics:
        if not readout or args.worlds!=4:p.error('Native collector requires readout actor and four worlds')
        assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu'
        assert json.loads(Path('artifacts/verification/native-collector-20261103/report.json').read_text())['passed']
    if args.early_collapse:
        if not readout:p.error('--early-collapse requires the qualified readout actor')
        assert json.loads(Path('artifacts/verification/training-collapse-v2-20261102/report.json').read_text())['passed']
    args.steps=args.steps or (262144 if readout else 131072 if impact else 65536)
    if args.recovery_prefix_bank:
        assert json.loads((args.recovery_prefix_bank/'report.json').read_text())['passed']
        if args.steps>768 and not wide_engineering:
            prefix_qualification=json.loads(Path('artifacts/verification/prefix-ppo-v2-20261103/report.json').read_text())
            assert prefix_qualification['passed']
            assert args.steps==262144 and args.worlds==4 and args.rollout==1024 and args.batch==128
            assert args.epochs==3 and args.warmup==2 and args.seed==2711 and args.horizon==16.
            assert args.early_collapse and args.invalid_dynamics=='terminal' and args.max_invalid_episodes==3
            if args.coordinate_readout:
                assert sha256(args.coordination_basis)==prefix_qualification['exploration_covariance_sha256']
            else:
                assert args.exploration_covariance is not None
                assert sha256(args.exploration_covariance)==prefix_qualification['exploration_covariance_sha256']
            if args.long_credit:
                assert json.loads(Path('artifacts/verification/prefix-long-credit-ppo-20261103/report.json').read_text())['passed']
            expected_root='prefix-long-credit-20261103' if args.long_credit else 'prefix-stability-20261103'
            if args.wide_actor_batch:
                assert json.loads(Path('artifacts/verification/prefix-wide-batch-ppo-20261104/report.json').read_text())['passed']
                expected_root='prefix-wide-batch-20261104'
            if args.coordinate_readout:
                assert json.loads(Path('artifacts/verification/prefix-coordinate-ppo-20261104/report.json').read_text())['passed']
                expected_root='prefix-coordinate-20261104'
            if coordinate_temporal:
                assert json.loads(Path('artifacts/verification/prefix-coordinate-temporal-ppo-20261104/report.json').read_text())['passed']
                expected_root='prefix-coordinate-temporal-20261104'
            assert args.output.parent==Path('artifacts/recovery')/expected_root
            if args.resume and (args.resume.parent/'failure.json').exists():p.error('Cannot resume a failed recovery-prefix run')
    if args.audit_credit_collection and (not args.long_credit or args.steps>(4096 if wide_engineering else 768)):
        p.error('Credit target snapshots are restricted to engineering qualification')
    if args.audit_temporal_collection and (not temporal or args.steps>(4096 if coordinate_temporal and wide_engineering else 768)):
        p.error('Temporal collection snapshots are restricted to engineering qualification')
    if args.stability_readout and args.steps>768:
        assert json.loads(Path('artifacts/verification/stability-ppo-20261103/report.json').read_text())['passed']
    if coordinate_temporal:
        assert json.loads(Path('artifacts/verification/coordinate-temporal-exploration-20261104/report.json').read_text())['engineering_passed']
    if temporal and not coordinate_temporal and args.steps>768:
        assert json.loads(Path('artifacts/verification/temporal-ppo-20261103/report.json').read_text())['passed']
        assert json.loads(Path('artifacts/verification/temporal-exploration-20261103/review-complete.json').read_text())['completed']
    args.output.mkdir(parents=True,exist_ok=False)
    if not args.coordinate_readout:
        assert json.loads(Path('artifacts/verification/vector-gpu-20261102/report.json').read_text())['passed']
    if args.invalid_dynamics=='terminal':
        assert impact and 1<=args.max_invalid_episodes<=3
        assert json.loads(Path('artifacts/verification/vector-terminals-20261102/report.json').read_text())['passed']
    if args.steps%(args.worlds*args.rollout):raise ValueError('Endpoint must contain complete rollouts')
    torch.set_num_threads(2);torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    generator=torch.Generator().manual_seed(args.seed+1)
    selected=json.loads(Path('configs/retained-controller.json').read_text())
    assert sha256(Path(selected['checkpoint']))==selected['checkpoint_sha256']
    version=None;scope='decoder';std=.01;lr=1e-6;actor_dim=3601;critic_dim=3636
    initializer=Path(selected['checkpoint'])
    if impact:
        from human_fly.sensory import IMPACT_ACTOR_VERSION,IMPACT_READOUT_VERSION,STABILITY_READOUT_VERSION,COORDINATE_READOUT_VERSION,actor_feature_size
        cpu_path='artifacts/verification/impact-readout-actor-20261102/report.json' if readout else 'artifacts/verification/impact-actor-20261102/report.json'
        gpu_path='artifacts/verification/impact-readout-gpu-20261102/report.json' if readout else 'artifacts/verification/impact-gpu-v2-20261102/report.json'
        cpu=json.loads(Path(cpu_path).read_text())
        assert cpu['passed'] and cpu['parent_sha256']==selected['checkpoint_sha256']
        initializer=Path(cpu['initializer']);assert sha256(initializer)==cpu['initializer_sha256']
        if not args.coordinate_readout:
            gpu=json.loads(Path(gpu_path).read_text());assert gpu['passed'] and gpu['initializer_sha256']==sha256(initializer)
        version=IMPACT_READOUT_VERSION if readout else IMPACT_ACTOR_VERSION
        scope='impact_decoder' if readout else 'balance_encoder'
        std=.02;lr=3e-6 if readout else 3e-5;actor_dim=3601+actor_feature_size(version);critic_dim=3637
        if readout and not args.coordinate_readout:assert gpu['actor_version']==version
        if args.readout_warmstart:
            candidate=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
            assert candidate['parent_checkpoint_sha256']==selected['checkpoint_sha256'] and candidate['actor_version']==version
            assert json.loads(Path(candidate['decision_evidence']).read_text())['qualified']
            initializer=Path(candidate['checkpoint']);assert sha256(initializer)==candidate['checkpoint_sha256']
        if args.stability_readout:
            qualification=json.loads(Path('artifacts/verification/stability-actor-20261103/report.json').read_text())
            assert qualification['passed'] and qualification['parent_sha256']==sha256(initializer)
            initializer=Path(qualification['initializer']);assert sha256(initializer)==qualification['initializer_sha256']
            version=STABILITY_READOUT_VERSION;scope='stability_decoder'
        if args.coordinate_readout:
            qualification=json.loads(Path('artifacts/verification/coordinate-actor-20261104/report.json').read_text())
            assert qualification['passed'] and qualification['native_only'] and qualification['parent_sha256']==sha256(initializer)
            assert qualification['basis_source_sha256']==sha256(args.coordination_basis)
            initializer=Path(qualification['initializer']);assert sha256(initializer)==qualification['initializer_sha256']
            version=COORDINATE_READOUT_VERSION;scope='coordinate_decoder'
    saved=torch.load(args.resume or initializer,map_location='cpu',weights_only=True)
    policy=checkpoint_policy(saved,backend='compiled')
    assert policy.config['observation_dim']==actor_dim and policy.config.get('balance_feature_version')==version
    gaussian=None;covariance_provenance=None;basis_provenance=None
    distribution_dim=8 if args.coordinate_readout else policy.control_dim
    if args.coordinate_readout:
        assert sha256(args.coordination_basis)=='cb688218b04dd8fc2c0248771ff7e8ac1e0d42ad8e7d279b3c9bbcd46cf2a8e8'
        packed=torch.load(args.coordination_basis,map_location='cpu',weights_only=True)
        assert packed['parent_sha256']==selected['checkpoint_sha256']
        torch.testing.assert_close(policy.coordination_basis,packed['basis'][:,:8],rtol=0,atol=0)
        basis_provenance={'path':str(args.coordination_basis),'sha256':sha256(args.coordination_basis),
            'columns':8,'renormalized':False,'scope':'Fixed physical action transform; raw exploration is 8-D Gaussian, temporal history specified separately.'}
    if args.exploration_covariance:
        if not impact:raise ValueError('Coordinated exploration requires a qualified force-cued actor')
        from human_fly.exploration import CommandGaussian
        path=args.exploration_covariance
        prepared=json.loads(path.with_name('report.json').read_text())
        assert prepared['passed'] and prepared['parent_sha256']==selected['checkpoint_sha256']
        assert prepared['covariance_sha256']==sha256(path) and prepared['marginal_std']==std
        packed=torch.load(path,map_location='cpu',weights_only=True)
        assert packed['parent_sha256']==selected['checkpoint_sha256']
        assert packed['dataset_sha256']==prepared['source_sha256']
        covariance=packed['covariance'];assert covariance.shape==(policy.control_dim,policy.control_dim)
        torch.testing.assert_close(covariance.diag(),torch.full((policy.control_dim,),std**2),rtol=1e-6,atol=1e-10)
        gaussian=CommandGaussian(covariance)
        covariance_provenance={'path':str(path),'sha256':sha256(path),'preparation_sha256':sha256(path.with_name('report.json')),
            'scope':'Fixed spatial full Gaussian, independent between timesteps; unchanged marginal variance.'}
    ar=None;command_history=None
    if temporal:
        from human_fly.autoregressive_exploration import AutoregressiveCommandGaussian
        from human_fly.temporal_context import CommandHistory
        ar=AutoregressiveCommandGaussian(torch.eye(distribution_dim)*std**2 if coordinate_temporal else gaussian.covariance,args.temporal_rho)
        command_history=CommandHistory(args.worlds,actor_dim,distribution_dim,std)
        critic_dim+=distribution_dim+2
    trainable=actor_parameters(policy,scope);adaptive=getattr(policy,scope)
    frozen={k:v.clone() for k,v in policy.state_dict().items() if not k.startswith(scope+'.')}
    critic=nn.Sequential(nn.Linear(critic_dim,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,1))
    actor_optimizer=torch.optim.Adam(trainable,lr=lr);value_optimizer=torch.optim.Adam(critic.parameters(),lr=3e-4)
    bx,by,provenance=load_behavior_anchor(Path(selected['behavior_anchor']['path']),3601,700)
    by=command_anchor_targets(by,policy.config['muscle_groups'])
    if impact:bx=torch.cat([bx,torch.zeros(len(bx),actor_dim-3601)],dim=1)
    total=updates=segment=0;collector_resume=None
    configuration={'worlds':args.worlds,'rollout':args.rollout,'batch':args.batch,'epochs':args.epochs,'warmup':args.warmup,
        'horizon':args.horizon,'seed':args.seed,'std':std,'learning_rate':lr,'gamma':.995,'lambda':gae_lambda,'reward_scale':.02}
    if args.wide_actor_batch:configuration.update(actor_batch=actor_batch)
    if impact:configuration.update(actor_balance_version=version,actor_scope=scope,critic_dim=critic_dim)
    if args.readout_warmstart:configuration.update(supervised_readout_initializer_sha256=sha256(initializer))
    if args.invalid_dynamics=='terminal':configuration.update(invalid_dynamics='terminal',max_invalid_episodes=args.max_invalid_episodes)
    if args.early_collapse:
        from human_fly.training_collapse import TRAINING_COLLAPSE_VERSION
        configuration.update(training_collapse_version=TRAINING_COLLAPSE_VERSION)
    if gaussian:configuration.update(exploration_covariance_sha256=covariance_provenance['sha256'])
    if args.coordinate_readout:configuration.update(coordination_basis_sha256=basis_provenance['sha256'],
        raw_action_dim=8,exploration_distribution='conditional-eight-coordinate-gaussian-v1' if coordinate_temporal else 'independent-eight-coordinate-gaussian-v1',
        physical_action_transform='clip-coeff-.08,basis-eight,clip-offset-.1,post-tanh-add-clip-v1')
    if args.native_physics:configuration.update(physics_backend='native-float64-cpu-v1',native_workers=args.native_workers)
    if continuous:configuration.update(action_prior='soft-per-command-v1',hard_archive_rollback=False)
    if args.recovery_prefix_bank:configuration.update(recovery_prefix_bank_sha256=sha256(args.recovery_prefix_bank/'report.json'),
        initialization_distribution='half-nominal-half-qualified-recovery-prefix-v1')
    if temporal:configuration.update(temporal_rho=args.temporal_rho,
        exploration_history_rule='fresh-stationary-at-episode-and-rollout-boundaries-v1',
        temporal_critic_auxiliary='previous-raw-minus-mean-over-std,fresh-flag,rollout-remaining-fraction-v1')
    if args.resume:
        assert saved['trainer']==trainer and saved['training_configuration']==configuration
        assert saved['retained_parent_sha256']==selected['checkpoint_sha256']
        assert saved['bank_sha256']==sha256(args.bank/'reset-bank.npz')
        critic.load_state_dict(saved['critic']);actor_optimizer.load_state_dict(saved['actor_optimizer']);value_optimizer.load_state_dict(saved['value_optimizer'])
        generator.set_state(saved['sampling_rng']);rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng'])
        total=saved['step'];updates=saved['updates'];segment=saved['segment']+1;collector_resume=saved['collector_resume']
        # Verify the actual restored optimizer and random streams before collecting.
        for actual,expected in ((actor_optimizer.state_dict(),saved['actor_optimizer']),
                                (value_optimizer.state_dict(),saved['value_optimizer'])):
            assert actual['param_groups']==expected['param_groups']
            assert actual['state'].keys()==expected['state'].keys()
            for key,row in expected['state'].items():
                for name,value in row.items():
                    if torch.is_tensor(value):assert torch.equal(actual['state'][key][name],value)
                    else:assert actual['state'][key][name]==value
        assert torch.equal(generator.get_state(),saved['sampling_rng'])
        assert torch.equal(torch.get_rng_state(),saved['torch_rng'])
        assert rng.bit_generator.state==saved['numpy_rng']
    guard=preservation(policy,bx,by)
    if hard_preservation:assert guard['passed'],guard
    adaptive_start={k:v.clone() for k,v in adaptive.state_dict().items()}
    manifest={**source_manifest('full'),'trainer':trainer,'configuration':configuration,
        'parent':selected,'resume':str(args.resume) if args.resume else None,'endpoint':args.steps,'device':'CPU Torch / native float64 MuJoCo' if args.native_physics else 'CPU Torch / cuda:0 Warp',
        'bank_sha256':sha256(args.bank/'reset-bank.npz'),'behavior_archive':provenance,
        'measurement_version':measurement_version,'actor_scope':scope,'trainable_parameters':sum(p.numel() for p in trainable),
        'initializer_checkpoint':str(initializer),'initializer_sha256':sha256(initializer),
        'exploration_covariance':covariance_provenance,
        **({'coordination_basis':basis_provenance} if args.coordinate_readout else {}),
        'hard_archive_preservation_enforced':hard_preservation,
        'resume_scope':'Optimizer/RNG at completed updates; fresh physical episodes, not exact simulator continuation.'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    snapshot=args.output/'source';snapshot.mkdir()
    spec='ops/readout-reinforcement-20261102.md' if args.impact_readout else 'ops/impact-recovery-20261102.md' if impact else 'ops/vector-recovery-20261102.md'
    if args.early_collapse:spec='ops/training-collapse-20261102.md'
    if args.native_physics:spec='ops/native-collector-20261103.md'
    if args.stability_readout:spec='ops/native-stability-learning-20261103.md'
    if temporal:spec='ops/temporal-stability-learning-20261103.md'
    if args.recovery_prefix_bank:spec='ops/recovery-prefix-curriculum-20261103.md'
    if args.recovery_prefix_bank and args.steps>768:spec='ops/recovery-prefix-learning-20261103.md'
    if args.long_credit:spec='ops/prefix-long-credit-learning-20261103.md'
    if args.wide_actor_batch:spec='ops/wide-actor-batch-learning-20261104.md'
    if args.coordinate_readout:spec='ops/coordinate-recovery-learning-20261104.md'
    if coordinate_temporal:spec='ops/coordinate-temporal-learning-20261104.md'
    for path in [*Path('human_fly').glob('*.py'),Path(spec)]:shutil.copy2(path,snapshot/path.name)
    if args.invalid_dynamics=='terminal':shutil.copy2('ops/vector-invalid-terminals-20261102.md',snapshot/'numerical-terminals-spec.md')
    if gaussian:
        shutil.copy2('ops/coordinated-exploration-20261102.md',snapshot/'coordinated-exploration-spec.md')
        shutil.copy2(args.exploration_covariance,args.output/'exploration-covariance.pt')
    if args.coordinate_readout:shutil.copy2(args.coordination_basis,args.output/'coordination-basis-source.pt')
    stopped=False
    def stop(signum,frame):
        nonlocal stopped
        stopped=True
    old={s:signal.signal(s,stop) for s in (signal.SIGTERM,signal.SIGINT)}
    started=time.monotonic();deadline=min(time.time()+args.seconds,float(os.environ.get('HUMAN_FLY_JOB_DEADLINE_EPOCH','inf'))-12.)
    env=None;collected=0;last_checkpoint=None
    def checkpoint():
        nonlocal last_checkpoint
        for name,value in frozen.items():assert torch.equal(policy.state_dict()[name],value),name
        value={'kind':saved['kind'],'config':policy.config,'state_dict':policy.state_dict(),'graph_sha256':saved['graph_sha256'],
            'step':total,'algorithm':'ppo','trainer':trainer,'updates':updates,'segment':segment,
            'retained_parent_sha256':selected['checkpoint_sha256'],'parent_checkpoint':selected['checkpoint'],
            'initializer_checkpoint':str(initializer),'initializer_sha256':sha256(initializer),
            'critic':critic.state_dict(),'actor_optimizer':actor_optimizer.state_dict(),'value_optimizer':value_optimizer.state_dict(),
            'sampling_rng':generator.get_state(),'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),
            'training_configuration':configuration,'bank_sha256':manifest['bank_sha256'],
            'actor_scope':scope,'biomechanical':True,'reward_version':'centroidal-recovery-v1',
            'measurement_version':measurement_version,'preservation':preservation(policy,bx,by),
            'collector_resume':env.resume_state() if env else collector_resume}
        last_checkpoint=args.output/f'checkpoint-{total:07}.pt';atomic_save(value,last_checkpoint)
        return last_checkpoint
    try:
        collector=WarpRecovery;extra={}
        if args.native_physics:
            from human_fly.native_recovery import NativeRecovery
            collector=NativeRecovery;extra={'workers':args.native_workers,'actor_version':version}
            if args.recovery_prefix_bank:
                from human_fly.prefix_recovery import PrefixRecovery
                collector=PrefixRecovery;extra['prefix_bank']=args.recovery_prefix_bank
        env=collector(args.bank,args.worlds,args.horizon,args.seed,args.output/'faults',resume=collector_resume,
            invalid_dynamics=args.invalid_dynamics,max_invalid_episodes=args.max_invalid_episodes,early_collapse=args.early_collapse,**extra)
        initial_pacing=env.pacer.report();history=[]
        with (args.output/'history.jsonl').open('x') as log,(args.output/'episodes.jsonl').open('x') as episodes:
            while total<args.steps and not stopped and time.time()<deadline:
                buffer=defaultdict(list);policy.eval();begin=time.monotonic()
                if temporal:command_history.reset()
                if args.audit_temporal_collection or (args.coordinate_readout and args.audit_credit_collection):
                    atomic_save({'kind':saved['kind'],'config':policy.config,'state_dict':policy.state_dict(),
                        'graph_sha256':saved['graph_sha256'],'step':total,'algorithm':'engineering_behavior_snapshot',
                        'critic':critic.state_dict(),'critic_dim':critic_dim},
                        args.output/f'behavior-{total:07}.pt')
                for rollout_index in range(args.rollout):
                    if stopped or time.time()>deadline:break
                    actor_obs=env.actor_observations(version);critic_obs=env.critic_input(version)
                    x=torch.from_numpy(actor_obs);cx=torch.from_numpy(critic_obs)
                    command_context=command_history.snapshot() if temporal else None
                    if temporal:cx=torch.cat((cx,command_history.critic_auxiliary(1.-rollout_index/args.rollout)),dim=1)
                    with torch.no_grad():
                        if args.coordinate_readout:
                            features=policy.graph_features(x);base_commands=policy.base_commands(x,features)
                            mean=policy.coordinate_decoder(features)
                        else:mean=policy.latent_actions(x)
                        if temporal:
                            raw=ar.sample(mean,command_context['raw'],command_context['mean'],command_context['fresh'],generator)
                            lp=ar.log_prob(raw,mean,command_context['raw'],command_context['mean'],command_context['fresh'])
                        else:
                            raw=gaussian.sample(mean,generator) if gaussian else mean+std*torch.randn(mean.shape,generator=generator)
                            lp=gaussian.log_prob(raw,mean) if gaussian else gaussian_log_prob(raw,mean,std)
                        commands=policy.apply_coordinates(base_commands,raw) if args.coordinate_readout else raw
                        value=critic(cx).flatten();physical=policy.expand_actions(commands).numpy()
                        if args.coordinate_readout:
                            buffer['coefficient_clipped'].append((raw.abs()>.08).numpy())
                            buffer['command_offset'].append((commands-base_commands).numpy())
                            if args.audit_credit_collection:
                                buffer['base_commands'].append(base_commands.numpy().copy())
                                buffer['physical_commands'].append(commands.numpy().copy())
                                buffer['physical_actions'].append(physical.copy())
                    before_x=actor_obs.copy();before_cx=cx.numpy().copy()
                    _,reward,terminal,truncated,info=env.step(physical);collected+=args.worlds
                    next_cx=torch.from_numpy(env.critic_input(version))
                    if temporal:
                        command_history.advance(x,raw,mean)
                        boundary=rollout_index+1==args.rollout
                        if boundary:command_history.reset()
                        remaining=1. if boundary else 1.-(rollout_index+1)/args.rollout
                        next_cx=torch.cat((next_cx,command_history.critic_auxiliary(remaining)),dim=1)
                        for key in ('observation','raw','mean','fresh'):
                            buffer['previous_'+key].append(command_context[key].numpy().copy())
                    with torch.no_grad():next_value=critic(next_cx).flatten().numpy()
                    if args.audit_temporal_collection:buffer['next_critic_observation'].append(next_cx.numpy().copy())
                    for k,v in (('obs',before_x),('critic_obs',before_cx),('raw',raw.numpy()),('mean',mean.numpy()),
                        ('lp',lp.numpy()),('value',value.numpy()),('next_value',next_value),('reward',reward),('terminal',terminal),('ended',terminal|truncated)):
                        buffer[k].append(v.copy())
                    for i in np.flatnonzero(terminal|truncated):episodes.write(json.dumps(info[i])+'\n')
                    episodes.flush();env.reset_done()
                    if temporal:command_history.reset(torch.from_numpy(terminal|truncated))
                if len(buffer['reward'])!=args.rollout or stopped or time.time()>deadline-60.:break
                collection_seconds=time.monotonic()-begin
                arrays={k:np.asarray(v) for k,v in buffer.items()};del buffer
                if args.audit_temporal_collection or (args.coordinate_readout and args.audit_credit_collection):
                    np.savez_compressed(args.output/f'rollout-{total:07}.npz',**arrays)
                adv,returns=advantages(arrays['reward']*.02,arrays['value'],arrays['next_value'],arrays['terminal'],arrays['ended'],.995,gae_lambda)
                if args.audit_credit_collection:
                    np.savez_compressed(args.output/f'credit-targets-{total:07}.npz',
                        **{key:arrays[key] for key in ('reward','value','next_value','terminal','ended')},
                        advantages=adv,returns=returns)
                variance=float(np.var(returns));explained=1.-float(np.var(returns-arrays['value']))/variance if variance>1e-12 else None
                adv=(adv-adv.mean())/(adv.std()+1e-8)
                x=torch.from_numpy(arrays['obs'].reshape(-1,actor_dim));cx=torch.from_numpy(arrays['critic_obs'].reshape(-1,critic_dim))
                raw=torch.from_numpy(arrays['raw'].reshape(-1,distribution_dim));old_mean=torch.from_numpy(arrays['mean'].reshape(-1,distribution_dim))
                lp_old=torch.from_numpy(arrays['lp'].reshape(-1));ad=torch.from_numpy(adv.reshape(-1));target=torch.from_numpy(returns.reshape(-1))
                if temporal:
                    previous_x=torch.from_numpy(arrays['previous_observation'].reshape(-1,actor_dim))
                    previous_raw=torch.from_numpy(arrays['previous_raw'].reshape(-1,distribution_dim))
                    previous_mean=torch.from_numpy(arrays['previous_mean'].reshape(-1,distribution_dim))
                    fresh=torch.from_numpy(arrays['previous_fresh'].reshape(-1))
                stats=defaultdict(list);n=len(x)
                critic_started=time.monotonic()
                for epoch in range(args.epochs):
                    for inds in np.array_split(rng.permutation(n),max(1,n//args.batch)):
                        value_loss=.5*(critic(cx[inds]).flatten()-target[inds]).square().mean()
                        value_optimizer.zero_grad(set_to_none=True);value_loss.backward()
                        norm=torch.nn.utils.clip_grad_norm_(critic.parameters(),1.)
                        if not torch.isfinite(norm):raise RuntimeError('Nonfinite critic gradient')
                        value_optimizer.step();stats['value_loss'].append(float(value_loss.detach()))
                critic_seconds=time.monotonic()-critic_started;actor_started=time.monotonic()
                before=copy.deepcopy(adaptive.state_dict());before_optimizer=copy.deepcopy(actor_optimizer.state_dict())
                early=False
                for epoch in range(args.epochs if updates>=args.warmup else 0):
                    for inds in np.array_split(rng.permutation(n),max(1,n//actor_batch)):
                        prediction=policy.coordinate_mean(x[inds]) if args.coordinate_readout else policy.latent_actions(x[inds])
                        if temporal:
                            previous_prediction=policy.coordinate_mean(previous_x[inds]) if args.coordinate_readout else policy.latent_actions(previous_x[inds])
                            lp=ar.log_prob(raw[inds],prediction,previous_raw[inds],previous_prediction,fresh[inds])
                        else:lp=gaussian.log_prob(raw[inds],prediction) if gaussian else gaussian_log_prob(raw[inds],prediction,std)
                        loss,approx=clipped_objective(lp,lp_old[inds],ad[inds])
                        if temporal:
                            kl=ar.mean_shift_kl(prediction,old_mean[inds],previous_raw[inds],previous_prediction,previous_mean[inds],fresh[inds]).mean()
                        else:kl=gaussian.mean_shift_kl(prediction,old_mean[inds]).mean() if gaussian else .5*((prediction-old_mean[inds])/std).square().sum(-1).mean()
                        if float(kl.detach())>.03:early=True;break
                        anchors=rng.integers(len(bx),size=len(inds))
                        anchor_prediction=policy.latent_actions(bx[anchors])
                        anchor=behavior_kl(anchor_prediction,by[anchors],.01) if hard_preservation else soft_command_prior(anchor_prediction,by[anchors])
                        combined=loss+anchor;actor_optimizer.zero_grad(set_to_none=True);combined.backward()
                        norm=torch.nn.utils.clip_grad_norm_(trainable,.5)
                        if not torch.isfinite(norm):raise RuntimeError('Nonfinite actor gradient')
                        actor_optimizer.step();stats['actor_loss'].append(float(loss.detach()));stats['anchor'].append(float(anchor.detach()))
                        if args.wide_actor_batch:stats['actor_batch_rows'].append(len(inds))
                    if early:break
                proposed=preservation(policy,bx,by)
                rejected=hard_preservation and not proposed['passed']
                if rejected:
                    adaptive.load_state_dict(before);actor_optimizer.load_state_dict(before_optimizer)
                guard=preservation(policy,bx,by)
                if hard_preservation:assert guard['passed']
                actor_seconds=time.monotonic()-actor_started
                total+=args.rollout*args.worlds;updates+=1
                entry={'steps':total,'update':updates,'mean_reward':float(arrays['reward'].mean()),'episodes':len(env.completed),
                    'collector_counters':env.counters(),
                    'force_cue_fraction':float(np.any(arrays['obs'][...,3601:]!=0,axis=-1).mean()) if impact else None,
                    'mean_completed_seconds':float(np.mean([r['time'] for r in env.completed])) if env.completed else None,
                    'critic_explained_variance':explained,'critic_target_mean':float(returns.mean()),'critic_target_std':float(returns.std()),
                    'actor_minibatches':len(stats['actor_loss']),'actor_update_rejected':rejected,'proposed_preservation':proposed,
                    'preservation':guard,'actor_early_stop':early,'rollout_update_seconds':time.monotonic()-begin,
                    'collection_seconds':collection_seconds,'critic_update_seconds':critic_seconds,
                    'actor_update_and_preservation_seconds':actor_seconds,
                    'elapsed_seconds':time.monotonic()-started,'pacing':env.pacer.report(),
                    **{k:float(np.mean(v)) for k,v in stats.items() if v}}
                if args.wide_actor_batch:
                    entry.update(actor_sample_visits=sum(stats['actor_batch_rows']),
                        actor_batch_sizes=sorted(set(stats['actor_batch_rows'])),
                        critic_minibatches=len(stats['value_loss']),critic_sample_visits=n*args.epochs)
                if args.coordinate_readout:
                    entry.update(coordinate_clipped_fraction=float(arrays['coefficient_clipped'].mean()),
                        physical_offset_rms=float(np.sqrt(np.mean(arrays['command_offset']**2))),
                        physical_offset_abs_max=float(np.max(np.abs(arrays['command_offset']))),raw_action_dim=8)
                if temporal:
                    noise=arrays['raw']-arrays['mean'];continuing=~arrays['previous_fresh'][1:]
                    a=noise[1:][continuing];b=noise[:-1][continuing]
                    entry.update(temporal_rho=args.temporal_rho,command_noise_rms=float(np.sqrt(np.mean(noise**2))),
                        command_noise_lag_one_cosine=float(np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b))) if len(a) else None,
                        history_fresh_fraction=float(arrays['previous_fresh'].mean()))
                log.write(json.dumps(entry)+'\n');log.flush();history.append(entry);print(json.dumps(entry),flush=True)
                checkpoint();del x,cx,raw,old_mean,lp_old,ad,target,arrays
                if temporal:del previous_x,previous_raw,previous_mean,fresh
        final=checkpoint()
        # Reload evidence covers CPU actor/optimizer serialization at the endpoint.
        restored=torch.load(final,map_location='cpu',weights_only=True)
        clone=checkpoint_policy(restored,backend='compiled')
        for key,value in policy.state_dict().items():assert torch.equal(value,clone.state_dict()[key]),key
        with torch.no_grad():
            torch.testing.assert_close(clone(bx[:16]),policy(bx[:16]),rtol=0,atol=0)
            if impact:
                # Zero-cue anchor parity alone would not exercise the learned adapter.
                probe=torch.from_numpy(env.actor_observations(version)).clone()
                if readout:probe[:,-1]=1.
                else:probe[:,3601:]=torch.from_numpy(env.critic_input(version)[:,3601:3636])
                assert torch.count_nonzero(probe[:,3601:])>0
                torch.testing.assert_close(clone(probe),policy(probe),rtol=0,atol=0)
        report={'steps':total,'updates':updates,'completed_endpoint':total==args.steps,'checkpoint':str(final),
            'collector_counters':env.counters(),
            'checkpoint_sha256':sha256(final),'physical_decisions_this_segment':collected,'segments':segment+1,
            'episodes_this_segment':len(env.completed),'checkpoint_reload_actions_exact':True,'frozen_parameters_exact':True,
            'checkpoint_reload_active_balance_actions_exact':True if impact else None,
            'old_non_decoder_weights_exact':True if scope=='decoder' else None,'actor_scope':scope,
            'adaptive_parameter_max_change_this_segment':max(float((v-adaptive_start[k]).abs().max()) for k,v in adaptive.state_dict().items()),
            'resume_optimizer_and_rng_exact':True if args.resume else None,
            'initial_pacing':initial_pacing,'pacing':env.pacer.report(),'gpu_step_ms_max':None if args.native_physics else max(env.timing['milliseconds'],default=0.),
            'timed_gpu_physics_steps':len(env.timing['milliseconds']),
            'summed_gpu_physics_seconds':sum(env.timing['milliseconds'])/1000.,
            'native_step_wall_seconds':env.step_wall_seconds if args.native_physics else None,
            'elapsed_seconds':time.monotonic()-started,'scope':'Training only; native development gates still required.'}
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    except BaseException as error:
        path=checkpoint()
        (args.output/'failure.json').write_text(json.dumps({'error':repr(error),'steps':total,'checkpoint':str(path),
            'collector_counters':env.counters() if env else None,
            'physical_decisions_this_segment':collected,'scope':'Incomplete endpoint, not a selected candidate.'},indent=2)+'\n')
        raise
    finally:
        if env:env.close()
        for s,h in old.items():signal.signal(s,h)


if __name__=='__main__':main()
