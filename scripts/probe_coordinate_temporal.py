"""Eight frozen training-start comparisons of coordinate exploration; no optimizer."""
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


class FrozenCoordinateStudent:
    def __init__(self,student,rho,seed):
        self.student=student;self.rho=rho
        self.balance_feature_version=student.balance_feature_version
        self.training_steps=student.training_steps;self.algorithm='frozen_coordinate_exploration'
        self.controller_type='graph_noise_probe'
        self.noise=AutoregressiveCommandGaussian(torch.eye(8)*.02**2,rho)
        self.generator=torch.Generator().manual_seed(seed)
        self.previous_raw=self.previous_mean=None;self.rows=[]

    @torch.no_grad()
    def predict(self,observation,deterministic=True):
        if deterministic:raise ValueError('Frozen exploration must be labeled stochastic')
        x=torch.as_tensor(observation,dtype=torch.float32)[None];p=self.student.policy
        h=p.graph_features(x);mean=p.coordinate_decoder(h);base=p.base_commands(x,h)
        fresh=torch.tensor([self.previous_raw is None])
        previous_raw=torch.zeros_like(mean) if fresh[0] else self.previous_raw
        previous_mean=torch.zeros_like(mean) if fresh[0] else self.previous_mean
        raw=self.noise.sample(mean,previous_raw,previous_mean,fresh,self.generator)
        lp=self.noise.log_prob(raw,mean,previous_raw,previous_mean,fresh)
        commands=p.apply_coordinates(base,raw);assert torch.isfinite(lp).all()
        self.rows.append({'mean':mean[0].numpy().copy(),'raw':raw[0].numpy().copy(),
            'offset':(commands-base)[0].numpy().copy(),'log_prob':float(lp[0])})
        self.previous_raw=raw.clone();self.previous_mean=mean.clone()
        return p.expand_actions(commands)[0].numpy(),None


def main():
    root=Path('artifacts/verification/coordinate-temporal-exploration-20261104');root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);started=time.monotonic()
    qualification=json.loads(Path('artifacts/verification/coordinate-actor-20261104/report.json').read_text())
    checkpoint=Path(qualification['initializer']);assert sha256(checkpoint)==qualification['initializer_sha256']
    assert json.loads(Path('artifacts/recovery/prefix-coordinate-20261104/pipeline-complete.json').read_text())['completed']
    student=Student(checkpoint,backend='compiled');before={k:v.clone() for k,v in student.policy.state_dict().items()}
    assert torch.count_nonzero(student.policy.coordinate_decoder.weight)==0
    env,norm,_,config=load_components('zero',False,30,'full')
    scenarios={'calm':{},'lateral-jab':{'push':{'location':'right_upper_arm','force_world_newtons':[0.,-50.,0.],
        'start_seconds':1.4,'duration_seconds':.12}}}
    manifest={**source_manifest('full'),'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'config':config,
        'seeds':[761,762],'scenarios':scenarios,'branches':{'independent':0.,'temporal':.9},
        'coordinate_transform':'clip8-.08,fixed-basis,clip138-offset-.1,post-tanh-add-clip,expand700',
        'scope':'Frozen training-start exploration diagnostic only; no learning or model selection.'}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');shutil.copy2(__file__,root/'source.py')
    shutil.copy2('ops/coordinate-temporal-learning-20261104.md',root/'spec.md')
    rows=[];matched={}
    try:
        for label,rho in manifest['branches'].items():
            for scenario,forces in scenarios.items():
                folder=root/label/scenario;folder.mkdir(parents=True)
                (folder/'manifest.json').write_text(json.dumps({**manifest,'disturbances':forces,'rho':rho},indent=2)+'\n')
                for seed in manifest['seeds']:
                    controller=FrozenCoordinateStudent(student,rho,200000+seed);out=folder/f'seed-{seed}'
                    m=record_episode(env,norm,controller,'student',seed,out,800,0,True,cycle_frame=1,
                        disturbance_config=forces,continue_after_failure=True,aligned_balance=True)
                    assert m['invalid_transition'] is None,m['invalid_transition']
                    m.update(scenario=scenario,exploration_scope=manifest['scope'],exploration_temporal_rho=rho,raw_coordinate_std=.02)
                    (out/'metrics.json').write_text(json.dumps(m,indent=2)+'\n')
                    arrays={k:np.asarray([r[k] for r in controller.rows[:m['steps']]]) for k in ('mean','raw','offset','log_prob')}
                    np.savez_compressed(out/'exploration.npz',**arrays)
                    assert np.count_nonzero(arrays['mean'])==0
                    with np.load(out/'traces.npz') as trace:
                        initial={k:trace[k][0].copy() for k in ('qpos','qvel','act')}
                        if label=='independent':matched[scenario,seed]=initial
                        else:
                            for k in initial:np.testing.assert_array_equal(initial[k],matched[scenario,seed][k])
                        clone=FrozenCoordinateStudent(student,rho,200000+seed)
                        for observation,expected in zip(trace['policy_observation'],trace['policy_action']):
                            actual,_=clone.predict(observation,deterministic=False);np.testing.assert_array_equal(actual,expected)
                        for k in arrays:np.testing.assert_array_equal(np.asarray([r[k] for r in clone.rows]),arrays[k])
                        activation_change=float(np.sqrt(np.mean(np.diff(trace['act'],axis=0)**2)))
                    telemetry=json.loads((out/'telemetry.json').read_text())
                    cutoff=m['physical_fall']['time'] if m['physical_fall'] else m['simulation_seconds']
                    valid=[r['aligned_balance'] for r in telemetry if r['time']<=cutoff+1e-9]
                    noise=arrays['raw']-arrays['mean']
                    row={'branch':label,'rho':rho,'scenario':scenario,'seed':seed,'path':str(out),'steps':m['steps'],
                        'physical_fall':m['physical_fall'],'invalid':m['invalid_transition'],'prefall_seconds':cutoff,
                        'survived':m['physical_fall'] is None and cutoff>=16.-1e-8,
                        'stable_fraction':float(np.mean([stable(s) for s in valid])),
                        'noise_rms':float(np.sqrt(np.mean(noise**2))),
                        'noise_lag_one_correlation':float(np.corrcoef(noise[:-1].ravel(),noise[1:].ravel())[0,1]),
                        'noise_step_difference_rms':float(np.sqrt(np.mean(np.diff(noise,axis=0)**2))),
                        'command_offset_rms':float(np.sqrt(np.mean(arrays['offset']**2))),
                        'activation_step_difference_rms':activation_change,
                        'mean_velocity_error_mps':float(np.mean(np.linalg.norm(np.asarray([s['com_velocity_world'][:2] for s in valid])-[1.,0.],axis=1))),
                        'mean_net_angular_momentum_magnitude':float(np.mean(np.linalg.norm([s['whole_body_angular_momentum'] for s in valid],axis=1))),
                        'draws_and_commands_reproduced_exactly':True}
                    rows.append(row);(out/'exploration-report.json').write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True)
        assert all(torch.equal(v,student.policy.state_dict()[k]) for k,v in before.items())
        summary={}
        for label in manifest['branches']:
            group=[r for r in rows if r['branch']==label]
            summary[label]={k:float(np.mean([r[k] for r in group])) for k in ('noise_rms','noise_lag_one_correlation','noise_step_difference_rms','command_offset_rms','activation_step_difference_rms','stable_fraction')}
            summary[label]['survivors_by_scenario']={s:sum(r['survived'] for r in group if r['scenario']==s) for s in scenarios}
        report={'engineering_passed':True,'rows':rows,'summary':summary,'frozen_weights_exact':True,
            'elapsed_seconds':time.monotonic()-started,'scope':manifest['scope']+' Motion summaries stop at fall; noise/activation statistics include available aftermath.'}
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary),flush=True)
    except BaseException as e:
        (root/'failure.json').write_text(json.dumps({'error':repr(e),'completed_recordings':len(rows)},indent=2)+'\n');raise
    finally:norm.close()


if __name__=='__main__':main()
