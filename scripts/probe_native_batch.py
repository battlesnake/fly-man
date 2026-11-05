"""Native four-world CPU throughput and serial/threaded parity, not learning."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from human_fly.imitation import checkpoint_policy
from human_fly.recovery import RecoveryEnv
from human_fly.sensory import IMPACT_READOUT_VERSION
from human_fly.stage0 import sha256


def main():
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu'
    root=Path('artifacts/verification/native-batch-20261102');root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    assert sha256(Path(pin['checkpoint']))==pin['checkpoint_sha256']
    actor=checkpoint_policy(torch.load(pin['checkpoint'],map_location='cpu',weights_only=True),backend='compiled')
    scenarios=[{},
        {'push':{'location':'upper_back','start_seconds':1.,'duration_seconds':.5,'force_world_newtons':[20.,0.,0.]}},
        {'push':{'location':'right_upper_arm','start_seconds':1.4,'duration_seconds':.1,'force_world_newtons':[0.,100.,0.]}},
        {'push':{'location':'left_upper_arm','start_seconds':1.4,'duration_seconds':.1,'force_world_newtons':[0.,-100.,0.]}}]
    results=[];histories=[]
    for workers in (0,2):
        envs=[RecoveryEnv(s,horizon=4.,fault_dir=root/f'faults-{workers}-{i}',speed_limit=1000.,
                         biomechanical=True,actor_balance_version=IMPACT_READOUT_VERSION) for i,s in enumerate(scenarios)]
        pool=ThreadPoolExecutor(max_workers=workers) if workers else None
        try:
            obs=np.stack([env.reset(seed=700+i) for i,env in enumerate(envs)])
            history=[[] for _ in envs];done=np.zeros(4,dtype=bool);last=[None]*4
            decisions=0;policy_time=simulation_time=0.;started=time.perf_counter()
            while not done.all():
                t=time.perf_counter()
                with torch.no_grad():actions=actor(torch.from_numpy(obs)).numpy()
                policy_time+=time.perf_counter()-t;t=time.perf_counter()
                ids=np.flatnonzero(~done).tolist()
                if pool:
                    jobs={i:pool.submit(envs[i].step,actions[i]) for i in ids}
                    values={i:job.result() for i,job in jobs.items()}
                else:values={i:envs[i].step(actions[i]) for i in ids}
                simulation_time+=time.perf_counter()-t
                for i,(x,reward,terminal,truncated,info) in values.items():
                    obs[i]=x;done[i]=terminal or truncated;last[i]=info;decisions+=1
                    d=envs[i].base.data
                    history[i].append(np.concatenate([d.qpos.copy(),d.qvel.copy(),d.act.copy(),actions[i]]))
            elapsed=time.perf_counter()-started
            arrays={f'world-{i}':np.asarray(h) for i,h in enumerate(history)}
            np.savez_compressed(root/f'trajectories-{workers}.npz',**arrays)
            histories.append(arrays)
            results.append({'workers':workers,'decisions':decisions,'elapsed_seconds':elapsed,
                'decisions_per_second':decisions/elapsed,'policy_seconds':policy_time,'simulation_seconds':simulation_time,
                'worlds':[{'seed':700+i,'seconds':r['time'],'fall':r['physical_fall'],
                    'invalid':r['invalid_transition'],'applied_pulses':r['applied_pulses']} for i,r in enumerate(last)]})
        finally:
            if pool:pool.shutdown(wait=True)
            for env in envs:env.close()
    for key in histories[0]:np.testing.assert_array_equal(histories[0][key],histories[1][key])
    report={'passed':True,'checkpoint_sha256':pin['checkpoint_sha256'],'serial_threaded_trajectories_exact':True,
        'results':results,'gpu_required':False,
        'scope':'Short four-world native CPU feasibility probe on training phases, not RL or a recovery acceptance result. Includes normal observation/reward work and batched graph inference; excludes initialization and final compression.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
