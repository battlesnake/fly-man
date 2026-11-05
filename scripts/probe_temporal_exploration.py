"""Frozen native comparison of independent versus temporally coherent command noise."""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from human_fly.autoregressive_exploration import AutoregressiveCommandGaussian
from human_fly.balance import stable
from human_fly.imitation import Student
from human_fly.stage0 import load_components,record_episode,source_manifest,sha256


class FrozenTemporalStudent:
    def __init__(self,student,covariance,rho,seed,clip_commands=False):
        self.student=student;self.rho=rho
        self.clip_commands=clip_commands
        self.balance_feature_version=student.balance_feature_version
        self.training_steps=student.training_steps;self.algorithm=student.algorithm
        self.controller_type='graph' if rho is None else 'graph_noise_probe'
        self.noise=None if rho is None else AutoregressiveCommandGaussian(covariance,rho)
        self.generator=torch.Generator().manual_seed(seed)
        self.previous_raw=self.previous_mean=None;self.rows=[]

    @torch.no_grad()
    def predict(self,observation,deterministic=True):
        if deterministic!=(self.rho is None):raise ValueError('Incorrect frozen probe sampling metadata')
        mean=self.student.policy.latent_actions(torch.as_tensor(observation,dtype=torch.float32)[None])
        fresh=torch.tensor([self.previous_raw is None])
        prior_raw=torch.zeros_like(mean) if fresh[0] else self.previous_raw
        prior_mean=torch.zeros_like(mean) if fresh[0] else self.previous_mean
        raw=mean if self.noise is None else self.noise.sample(mean,prior_raw,prior_mean,fresh,self.generator)
        lp=None if self.noise is None else float(self.noise.log_prob(raw,mean,prior_raw,prior_mean,fresh)[0])
        if lp is not None:assert np.isfinite(lp)
        self.rows.append({'mean':mean[0].numpy().copy(),'raw':raw[0].numpy().copy(),'log_prob':lp})
        self.previous_raw=raw.clone();self.previous_mean=mean.clone()
        physical=raw.clamp(-1.,1.) if self.clip_commands else raw
        return self.student.policy.expand_actions(physical)[0].numpy(),None


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--clip-commands',action='store_true',help='Match RecoveryEnv command clipping before the upstream sigmoid')
    args=p.parse_args();root=args.output;root.mkdir(parents=True,exist_ok=False)
    if args.clip_commands:
        from human_fly.runtime import seconds_available,ZONE
        assert torch.version.cuda is None and not torch.cuda.is_available()
        assert seconds_available(datetime.now(ZONE),900.)>=890.,'Insufficient overnight shutdown margin'
    torch.set_num_threads(2);started=time.monotonic()
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    checkpoint=Path(pin['checkpoint']);assert sha256(checkpoint)==pin['checkpoint_sha256']
    covariance_path=Path('artifacts/verification/command-exploration-20261102/covariance.pt')
    assert sha256(covariance_path)=='cb688218b04dd8fc2c0248771ff7e8ac1e0d42ad8e7d279b3c9bbcd46cf2a8e8'
    payload=torch.load(covariance_path,map_location='cpu',weights_only=True)
    covariance=payload['covariance']
    student=Student(checkpoint,backend='compiled');before={k:v.clone() for k,v in student.policy.state_dict().items()}
    env,norm,_,config=load_components('zero',False,30,'full')
    scenarios={'calm':{},'lateral-jab':{'push':{'location':'right_upper_arm','force_world_newtons':[0.,-50.,0.],
        'start_seconds':1.4,'duration_seconds':.12}}}
    manifest={**source_manifest('full'),'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
        'covariance_sha256':sha256(covariance_path),'config':config,'scenarios':scenarios,'seeds':list(range(760,764)),
        'branches':{'deterministic':None,'independent':0.,'temporal':.9},
        'physical_command_clipping':[-1.,1.] if args.clip_commands else None,
        'scope':'Frozen training-start exploration diagnostic, not learning or development selection.'}
    snapshot=root/'source_snapshot';snapshot.mkdir()
    for source in [Path(__file__),Path('human_fly/autoregressive_exploration.py'),Path('human_fly/exploration.py')]:
        shutil.copy2(source,snapshot/source.name)
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[];matched={}
    try:
        for label,rho in manifest['branches'].items():
            for scenario,disturbance in scenarios.items():
                folder=root/label/scenario;folder.mkdir(parents=True)
                (folder/'manifest.json').write_text(json.dumps({**manifest,'disturbances':disturbance,'rho':rho},indent=2)+'\n')
                for seed in manifest['seeds']:
                    controller=FrozenTemporalStudent(student,covariance,rho,200000+seed,args.clip_commands)
                    out=folder/f'seed-{seed}'
                    metrics=record_episode(env,norm,controller,'student',seed,out,800,0,rho is not None,
                        cycle_frame=1,disturbance_config=disturbance,continue_after_failure=True,aligned_balance=True)
                    metrics.update(scenario=scenario,exploration_std=0. if rho is None else .02,
                        exploration_temporal_rho=rho,exploration_covariance_sha256=sha256(covariance_path),
                        exploration_command_clip=manifest['physical_command_clipping'],
                        exploration_scope=manifest['scope'])
                    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
                    count=metrics['steps'];commands=controller.rows[:count]
                    arrays={k:np.asarray([r[k] for r in commands]) for k in ('mean','raw')}
                    np.savez_compressed(out/'exploration.npz',**arrays)
                    noise=arrays['raw']-arrays['mean']
                    with np.load(out/'traces.npz') as trace:
                        initial={key:trace[key][0].copy() for key in ('qpos','qvel','act')}
                        if label=='deterministic':matched[scenario,seed]=initial
                        else:
                            for key in initial:np.testing.assert_array_equal(initial[key],matched[scenario,seed][key])
                        # Reproduce every saved expanded command, and each random draw
                        # with the original per-decision shape and reset RNG.
                        clone=FrozenTemporalStudent(student,covariance,rho,200000+seed,args.clip_commands)
                        for observation,expected in zip(trace['policy_observation'],trace['policy_action']):
                            actual,_=clone.predict(observation,deterministic=rho is None)
                            np.testing.assert_array_equal(actual,expected)
                        controls=trace['act'][:count+1]
                    telemetry=json.loads((out/'telemetry.json').read_text())
                    cutoff=metrics['physical_fall']['time'] if metrics['physical_fall'] else metrics['simulation_seconds']
                    valid=[r['aligned_balance'] for r in telemetry if r['time']<=cutoff+1e-9]
                    def norm_values(key):return np.linalg.norm([r[key] for r in valid],axis=-1)
                    row={'branch':label,'rho':rho,'scenario':scenario,'seed':seed,'steps':count,
                        'prefall_seconds':cutoff,'physical_fall':metrics['physical_fall'],'invalid':metrics['invalid_transition'],
                        'survived':metrics['physical_fall'] is None and metrics['invalid_transition'] is None and cutoff>=16.-1e-8,
                        'stable_fraction':float(np.mean([stable(r) for r in valid])),
                        'noise_rms':float(np.sqrt(np.mean(noise**2))),
                        'outside_raw_command_scalars':int(np.sum(np.abs(arrays['raw'])>1.)),
                        'noise_step_difference_rms':float(np.sqrt(np.mean(np.diff(noise,axis=0)**2))),
                        'noise_lag_one_correlation':float(np.corrcoef(noise[:-1].ravel(),noise[1:].ravel())[0,1]) if rho is not None else None,
                        'activation_step_difference_rms':float(np.sqrt(np.mean(np.diff(controls,axis=0)**2))),
                        'mean_velocity_error_mps':float(np.mean(np.linalg.norm(np.asarray([r['com_velocity_world'][:2] for r in valid])-[1.,0.],axis=1))),
                        'mean_net_angular_momentum_magnitude':float(np.mean(norm_values('whole_body_angular_momentum'))),
                        'mean_individual_arm_angular_momentum_magnitude':float(np.mean([
                            sum(np.linalg.norm(r['angular_by_region_kg_m2_s'][s]) for s in ('right-arm','left-arm')) for r in valid])),
                        'commands_reproduced_exactly':True,'path':str(out)}
                    rows.append(row);(out/'exploration-report.json').write_text(json.dumps(row,indent=2)+'\n')
                    print(json.dumps(row),flush=True)
    finally:norm.close()
    assert all(torch.equal(v,before[k]) for k,v in student.policy.state_dict().items())
    summaries=defaultdict(dict)
    for branch in manifest['branches']:
        for scenario in scenarios:
            group=[r for r in rows if r['branch']==branch and r['scenario']==scenario]
            summaries[branch][scenario]={'trials':len(group),'survivors':sum(r['survived'] for r in group),
                'invalid':sum(r['invalid'] is not None for r in group),
                **{key:float(np.mean([r[key] for r in group])) for key in ('prefall_seconds','stable_fraction',
                    'noise_rms','noise_step_difference_rms','activation_step_difference_rms','mean_velocity_error_mps',
                    'mean_net_angular_momentum_magnitude','mean_individual_arm_angular_momentum_magnitude')}}
    report={'rows':rows,'summary':dict(summaries),'frozen_weights_exact':True,'elapsed_seconds':time.monotonic()-started,
        'scope':manifest['scope']+' Noise/activation statistics include recorded aftermath; motion summaries stop at first fall.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)


if __name__=='__main__':main()
