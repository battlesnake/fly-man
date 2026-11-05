"""Bounded offline search for teaching trajectories, not controller learning."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from human_fly.balance import stable
from human_fly.imitation import Student
from human_fly.local_plan import BoundedCEM,PlannedStudent
from human_fly.recovery import RecoveryEnv
from human_fly.stage0 import sha256,source_manifest


def inputs():
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    checkpoint=Path(pin['checkpoint']);assert sha256(checkpoint)==pin['checkpoint_sha256']=='80bfffd9b69023f1169a429ea2a0fc16479a027704fd51be7cc359a5fa675b18'
    path=Path('artifacts/verification/command-exploration-20261102/covariance.pt')
    assert sha256(path)=='cb688218b04dd8fc2c0248771ff7e8ac1e0d42ad8e7d279b3c9bbcd46cf2a8e8'
    student=Student(checkpoint,backend='compiled')
    basis=torch.load(path,map_location='cpu',weights_only=True)['basis'][:,:8].numpy().copy()
    return student,basis,pin


def disturbance(sign):
    return {'push':{'location':'right_upper_arm','force_world_newtons':[0.,50.*sign,0.],
                    'start_seconds':1.4,'duration_seconds':.12}}


class SearchBatch:
    def __init__(self,student,basis,root):
        self.student=student;self.basis=basis;self.envs=[];self.pool=None
        try:
            for i in range(4):
                self.envs.append(RecoveryEnv({},horizon=16.,fault_dir=root/f'world-{i}',invalid_mode='terminal',
                    speed_limit=1000.,biomechanical=True,actor_balance_version=student.balance_feature_version))
            self.pool=ThreadPoolExecutor(max_workers=2)
        except BaseException:self.close();raise

    def evaluate(self,plans,seed,sign,capture=False):
        if not 1<=len(plans)<=4:raise ValueError('One to four local plans required')
        n=len(plans);observations=[];controllers=[];logs=[];records=[]
        for i,plan in enumerate(plans):
            env=self.envs[i];env.disturbance_config=disturbance(sign)
            observations.append(env.reset(seed));controllers.append(PlannedStudent(self.student,plan,self.basis))
            logs.append([])
            records.append({k:[getattr(env.base.data,k).copy()] for k in ('qpos','qvel','act')})
            records[-1].update(policy_observation=[],policy_action=[],external_wrench=[])
        active=list(range(n));started=time.monotonic()
        while active:
            actions={i:controllers[i].predict(observations[i])[0] for i in active}
            if capture:
                for i in active:
                    records[i]['policy_observation'].append(observations[i].copy())
                    records[i]['policy_action'].append(actions[i].copy())
            futures={i:self.pool.submit(self.envs[i].step,actions[i]) for i in active}
            done=[]
            for i in active:
                obs,reward,terminal,truncated,info=futures[i].result();env=self.envs[i]
                observations[i]=obs;state=env.last_aligned_balance
                logs[i].append({'time':info['time'],'stable':stable(state),'invalid':info['invalid_transition'],
                    'fall':info['physical_fall'],'return':env.episode_return,'pulses':info['applied_pulses'],
                    'velocity_error':float(np.linalg.norm(np.asarray(state['com_velocity_world'])[:2]-[1.,0.])),
                    'net_angular_momentum':float(np.linalg.norm(state['whole_body_angular_momentum']))})
                if capture:
                    for key in ('qpos','qvel','act'):records[i][key].append(getattr(env.base.data,key).copy())
                    records[i]['external_wrench'].append(env.base.data.xfrc_applied.copy())
                if terminal or truncated:done.append(i)
            active=[i for i in active if i not in done]
        results=[]
        for i,rows in enumerate(logs):
            last=rows[-1];tail=0
            for row in reversed(rows):
                if not row['stable'] or row['invalid'] or row['fall']:break
                tail+=1
            survived=not last['invalid'] and not last['fall'] and last['time']>=16.-1e-8
            offsets=np.asarray([r['offset'] for r in controllers[i].rows])
            result={'seed':seed,'sign':sign,'steps':len(rows),'time':last['time'],'fall':last['fall'],
                'invalid':last['invalid'],'score':last['return'] if not last['invalid'] else -1e9,
                'survived':bool(survived),'stable_tail_seconds':tail*.02,
                'useful_recovery_example':bool(survived and tail>=100),
                'stable_fraction':float(np.mean([r['stable'] for r in rows])),
                'mean_velocity_error_mps':float(np.mean([r['velocity_error'] for r in rows])),
                'mean_net_angular_momentum':float(np.mean([r['net_angular_momentum'] for r in rows])),
                'offset_rms':float(np.sqrt(np.mean(offsets**2))),'offset_max':float(np.max(np.abs(offsets))),
                'post_plan_offsets_exactly_zero':bool(np.all(offsets[180:]==0.)),
                'applied_pulses':last['pulses'],'batch_wall_seconds':time.monotonic()-started}
            if capture:result['trace']={k:np.asarray(v) for k,v in records[i].items()}
            results.append(result)
        return results

    def close(self):
        if self.pool:self.pool.shutdown(wait=True)
        for env in self.envs:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=args.output
    qualification=json.loads(Path('artifacts/verification/local-recovery-search-20261103/report.json').read_text())
    assert qualification['passed']
    completed=Path('artifacts/recovery/temporal-stability-20261103/pipeline-complete.json')
    assert json.loads(completed.read_text())['completed']
    root.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);started=time.monotonic()
    student,basis,pin=inputs();before={k:v.clone() for k,v in student.policy.state_dict().items()}
    manifest={**source_manifest('full'),'checkpoint':pin,'cases':[(seed,sign) for seed in (761,762) for sign in (-1,1)],
        'generations':4,'proposals':24,'scope':'Offline planner-assisted teaching search, not learned control.',
        'spec':'ops/local-recovery-search-20261103.md','spec_sha256':sha256(Path('ops/local-recovery-search-20261103.md'))}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    source=root/'source';source.mkdir()
    for path in (Path(__file__),Path('human_fly/local_plan.py'),Path(manifest['spec'])):shutil.copy2(path,source/path.name)
    batch=SearchBatch(student,basis,root/'faults');results=[];decisions=0
    try:
        with (root/'candidates.jsonl').open('x') as log:
            for case,(seed,sign) in enumerate(manifest['cases']):
                cem=BoundedCEM(271103+case);case_results=[]
                for generation in range(4):
                    plans=cem.propose();scores=[]
                    for begin in range(0,24,4):
                        rows=batch.evaluate(plans[begin:begin+4],seed,sign)
                        for index,row in enumerate(rows,begin):
                            decisions+=row['steps'];row.update(case=case,generation=generation,index=index,plan=plans[index].tolist())
                            scores.append(row['score']);case_results.append(row);log.write(json.dumps(row)+'\n')
                        log.flush()
                    cem.update(plans,scores)
                    assert scores[0]==case_results[0]['score'],'Repeated unchanged control diverged'
                    (root/f'case-{case}-generation-{generation}.json').write_text(json.dumps(cem.state(),indent=2)+'\n')
                    print(json.dumps({'case':case,'generation':generation,'best_score':cem.best_score,'decisions':decisions,'elapsed_seconds':time.monotonic()-started}),flush=True)
                best=max(case_results,key=lambda r:r['score'])
                results.append({'case':case,'seed':seed,'sign':sign,'best':best,'unchanged':case_results[0]})
                (root/f'case-{case}-result.json').write_text(json.dumps(results[-1],indent=2)+'\n')
    finally:batch.close()
    assert all(torch.equal(v,before[k]) for k,v in student.policy.state_dict().items())
    report={'completed':True,'results':results,'physical_decisions':decisions,'frozen_weights_exact':True,
        'elapsed_seconds':time.monotonic()-started,'scope':manifest['scope']+' Independent recording/replay qualification still required.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
