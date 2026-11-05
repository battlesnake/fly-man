"""Fixed noisy-teacher physical control; only successful pure branches are labels."""
from datetime import datetime
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from human_fly.feedback_fit import INITIAL,INITIAL_SHA,ROOT as BANK
from human_fly.feedback_rollout import rollout
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256
from human_fly.teacher_distillation import TeacherWorld
from scripts.collect_feedback_corrections import save_packet
from scripts.train_feedback_fit import verify_qualification

OUTPUT=Path('artifacts/verification/noisy-teacher-control-20261105')
SEEDS=tuple(range(20,36,2))
TIMES=(.4,.8,1.2,1.6,2.,2.4,2.8,3.2)


class GroupNoise:
    def __init__(self,groups,seed,strength=.04):
        assert len(groups)==138 and sorted(i for group in groups for i in group)==list(range(700))
        self.mapping=np.empty(700,dtype=int)
        for i,group in enumerate(groups):self.mapping[group]=i
        self.representatives=np.array([g[0] for g in groups])
        self.rng=np.random.default_rng(54000+seed);self.eta=np.zeros(138);self.strength=strength

    def apply(self,nominal):
        nominal=np.asarray(nominal)
        assert nominal.shape==(700,) and nominal.dtype==np.float32 and np.isfinite(nominal).all()
        np.testing.assert_array_equal(nominal,nominal[self.representatives][self.mapping])
        self.eta=np.clip(.8*self.eta+self.strength*np.sqrt(1-.8**2)*self.rng.standard_normal(138),-.12,.12)
        raw=nominal+self.eta[self.mapping].astype(np.float32)
        executed=np.clip(raw,-1.,1.)
        return executed,dict(eta=self.eta.copy(),clipped=(raw!=executed))


def qualify_noise(groups):
    nominal=np.linspace(-.9,.9,138,dtype=np.float32)
    a=GroupNoise(groups,20);b=GroupNoise(groups,20);zero=GroupNoise(groups,20,0.)
    nominal=nominal[a.mapping];draws=[]
    for _ in range(100):
        x,meta=a.apply(nominal);y,_=b.apply(nominal);z,_=zero.apply(nominal)
        np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(z,nominal)
        np.testing.assert_array_equal(x,x[a.representatives][a.mapping])
        assert np.abs(x).max()<=1 and np.abs(x-nominal).max()<=.120001
        draws.append(meta['eta'])
    reset=GroupNoise(groups,20);_,meta=reset.apply(nominal)
    np.testing.assert_array_equal(meta['eta'],draws[0])
    assert np.std(draws)>0
    return dict(passed=True,engineering_noise_draws=301,physical_decisions=0,
                seed_and_reset_exact=True,zero_noise_identity=True,group_and_action_bounds=True)


class NoisyTeacher:
    def __init__(self,world,groups,seed):
        self.world=world;self.noise=GroupNoise(groups,seed);self.rows=[]

    def __call__(self,x):
        nominal=self.world.teacher_action()
        executed,meta=self.noise.apply(nominal)
        self.rows.append(dict(index=round((self.world.data.time-self.world.rollout_start)/.02),
                              nominal=nominal.copy(),executed=executed.copy(),**meta))
        return executed

    def save_and_check(self,folder):
        with np.load(folder/'traces.npz') as a:
            actual=a['y'].copy();controls=a['controls'].copy();held=a['tail_held'].copy()
        expected=1/(1+np.exp(-5*(actual-.5)))
        np.testing.assert_allclose(controls,expected,rtol=1e-6,atol=1e-8)
        used=[]
        for row in self.rows:
            if row['index']>=len(actual):continue
            np.testing.assert_array_equal(actual[row['index']],row['executed']);used.append(row)
        assert len({row['index'] for row in used})==len(used)
        assert len(used)+int(held.sum())==len(actual)
        arrays={k:np.asarray([r[k] for r in used]) for k in ('index','nominal','executed','eta','clipped')}
        np.savez_compressed(folder/'nominal-intentions-unadmitted.npz',**arrays)
        return dict(verified_completed_commands=len(used),held_tail_commands=int(held.sum()),
                    eta_rms=float(np.sqrt(np.mean(arrays['eta']**2))) if used else None,
                    raw_action_clip_fraction=float(arrays['clipped'].mean()) if used else None,
                    noisy_intentions_admitted=False)


def main():
    torch.set_num_threads(1);base=verify_qualification();assert sha256(INITIAL)==INITIAL_SHA
    groups=torch.load(INITIAL,map_location='cpu',weights_only=True)['config']['muscle_groups'];gc.collect()
    noise_check=qualify_noise(groups)
    # The source-state adapter, packet/cache and native recorder were already qualified.
    packet_check=json.loads((BANK/'corrections/restore-qualification/report.json').read_text())
    assert packet_check['passed'] and packet_check['serialized_packet_and_cache_exact']
    bank=json.loads((BANK/'teacher-bank.json').read_text())
    assert all(next(c for c in bank['cases'] if c['seed']==seed)['admitted'] for seed in SEEDS)
    OUTPUT.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report=dict(completed=False,admission_passed=False,created_at=datetime.now(ZONE).isoformat(),
                noise_qualification=noise_check,base_qualification_sha256=base,
                packet_qualification_sha256=sha256(BANK/'corrections/restore-qualification/report.json'),
                teacher_bank_sha256=sha256(BANK/'teacher-bank.json'),noisy_trials=[],branches=[],
                physical_decisions=0,actor_calls=0,optimizer_updates=0,
                noise=dict(rho=.8,innovation_scale=.04*np.sqrt(1-.8**2),bound=.12,seed_base=54000,groups=138),
                source_sha256={p:sha256(Path(p)) for p in (__file__,'human_fly/feedback_rollout.py','human_fly/teacher_distillation.py','scripts/collect_feedback_corrections.py')})
    world=None;xs=[];ys=[]
    try:
        world=TeacherWorld()
        for seed in SEEDS:
            world.reset(seed);policy=NoisyTeacher(world,groups,seed);folder=OUTPUT/f'noisy-seed-{seed}'
            trial,packets=rollout(world,policy,4.,folder,snapshot_times=TIMES)
            trial['noise_diagnostics']=policy.save_and_check(folder);report['noisy_trials'].append(trial)
            if trial['invalid'] and trial['invalid']['reason']=='native_numerical_guard':raise ValueError('Noisy teacher numerical failure')
            assert len(packets)<=8
            for elapsed,packet in packets:
                key=f'branch-{seed}-{round(elapsed*100):03}'
                packet=save_packet(OUTPUT/(key+'-start'),packet);world.restore(packet)
                item,_=rollout(world,lambda x:world.teacher_action(),1.5,OUTPUT/key,minimum_progress=.9,lateral_limit=.5)
                item['source_noisy_seconds']=elapsed;item['source_packet']=str(OUTPUT/(key+'-start'))
                report['branches'].append(item)
                if item['invalid'] and item['invalid']['reason']=='native_numerical_guard':raise ValueError('Pure continuation numerical failure')
                if item['passed']:
                    path=OUTPUT/key/'traces.npz'
                    with np.load(path) as a:
                        assert len(a['x'])==75 and not a['tail_held'].any()
                        xs.append(a['x'].copy());ys.append(a['y'].copy())
                    item['labels_sha256']=sha256(path)
                assert world.decisions<=12000
            print(json.dumps(dict(seed=seed,noisy_passed=trial['passed'],branches=len(packets),
                                  admitted=sum(x['passed'] for x in report['branches'] if x['seed']==seed),
                                  physical_decisions=world.decisions)),flush=True)
            (OUTPUT/'progress.json').write_text(json.dumps(report,indent=2)+'\n')
        noisy=sum(x['passed'] for x in report['noisy_trials']);admitted=sum(x['passed'] for x in report['branches'])
        covered=sorted({x['seed'] for x in report['branches'] if x['passed']})
        invalid=sum(x['invalid'] is not None for x in report['noisy_trials']+report['branches'])
        if xs:
            np.savez_compressed(OUTPUT/'admitted.npz',x=np.concatenate(xs),y=np.concatenate(ys))
            report['data_sha256']=sha256(OUTPUT/'admitted.npz')
        assert world.decisions==sum(x['decisions'] for x in report['noisy_trials']+report['branches'])<=12000
        report.update(completed=True,admission_passed=noisy>=6 and admitted>=32 and len(covered)>=6 and invalid==0,
                      noisy_passes=noisy,admitted_branches=admitted,admitted_rows=sum(len(x) for x in xs),
                      covered_seeds=covered,invalid_trials=invalid,physical_decisions=world.decisions,
                      teacher_calls=world.teacher_calls,elapsed_seconds=time.monotonic()-start,
                      scope='Privileged noisy-teacher coverage control; only successful pure continuation rows archived as labels. Not learned control.')
    except BaseException as exc:
        report['error']=repr(exc)
        if world is not None:report['physical_decisions']=world.decisions
        (OUTPUT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:
        (OUTPUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if world is not None:world.close()


if __name__=='__main__':main()
