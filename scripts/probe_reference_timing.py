"""Native fixed-controller timing feasibility, with matched physical controls."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
from human_fly.imitation import Student
from human_fly.reference_timing import ReferenceTiming
from human_fly.stage0 import load_components,record_episode,sha256,source_manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('artifacts/biomechanics/reference-timing-20261102'))
    p.add_argument('--seconds',type=float,default=1200.)
    args=p.parse_args();root=args.output;root.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    with (root/'tests.log').open('x') as log:
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
    selected=json.loads(Path('configs/retained-controller.json').read_text())
    assert sha256(Path(selected['checkpoint']))==selected['checkpoint_sha256']
    torch.set_num_threads(2);student=Student(selected['checkpoint'],backend='compiled')
    env,norm,_,config=load_components('zero',False,20,'full')
    cases={'calm':{},'right-jab-10Ns':{'push':{'location':'right_upper_arm','start_seconds':1.4,
           'duration_seconds':.1,'force_world_newtons':[0.,100.,0.]}},
           'back-sustained-10Ns':{'push':{'location':'upper_back','start_seconds':1.4,
           'duration_seconds':.5,'force_world_newtons':[20.,0.,0.]}}}
    manifest={**source_manifest('full'),'checkpoint':selected['checkpoint'],
        'checkpoint_sha256':selected['checkpoint_sha256'],'config':config,'seeds':[780,781],
        'reference_intervention':{'rates':[1.,.75,1.25],'start_seconds':1.4,'duration_seconds':.4},
        'scope':'Scripted reference conditioning with retained graph muscle controller; not learned adaptation. Fixed-clock reward target is separate from recorded conditioning_reference_target.'}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    source=root/'source';source.mkdir()
    for path in (Path(__file__),Path('human_fly/reference_timing.py'),Path('human_fly/observations.py'),
                 Path('human_fly/stage0.py'),Path('ops/reference-timing-probe-20261102.md')):shutil.copy2(path,source/path.name)
    records=[]
    def record(branch,scenario,seed,adapter):
        if time.monotonic()-started>args.seconds-120:raise TimeoutError('Timing diagnostic budget reached')
        folder=root/branch/scenario;folder.mkdir(parents=True,exist_ok=True)
        meta={**manifest,'disturbances':cases[scenario],'reference_rate':adapter.rate if adapter else None}
        (folder/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
        path=folder/f'seed-{seed}'
        m=record_episode(env,norm,student,'student',seed,path,800,0,False,cycle_frame=1,
            disturbance_config=cases[scenario],continue_after_failure=True,aligned_balance=True,observation_adapter=adapter)
        row={'branch':branch,'scenario':scenario,'seed':seed,'path':str(path),
             'fall':m['physical_fall'],'invalid':m['invalid_transition'],'seconds':m['simulation_seconds'],
             'recovery':m['recovery']['classification'],'trace_sha256':sha256(path/'traces.npz')}
        records.append(row);(root/'runs.json').write_text(json.dumps(records,indent=2)+'\n');print(json.dumps(row),flush=True)
        return path
    try:
        for seed in (780,781):record('unmodified','calm',seed,None)
        for rate in (1.,.75,1.25):
            branch=f'rate-{rate:g}'
            for scenario in cases:
                for seed in (780,781):
                    path=record(branch,scenario,seed,ReferenceTiming(rate))
                    if rate==1. and scenario=='calm':
                        with np.load(root/'unmodified'/'calm'/f'seed-{seed}'/'traces.npz') as a,np.load(path/'traces.npz') as b:
                            for key in a.files:np.testing.assert_array_equal(a[key],b[key],err_msg=key)
                    comparisons=[]
                    if scenario!='calm':comparisons.append(root/branch/'calm'/f'seed-{seed}')
                    if rate!=1.:comparisons.append(root/'rate-1'/scenario/f'seed-{seed}')
                    for other in comparisons:
                        with np.load(other/'traces.npz') as a,np.load(path/'traces.npz') as b:
                            for key in ('qpos','qvel','act'):np.testing.assert_array_equal(a[key][:71],b[key][:71])
                            for key in ('policy_observation','policy_action','external_wrench'):
                                np.testing.assert_array_equal(a[key][:70],b[key][:70])
    finally:norm.close()
    reports=[]
    for row in records:
        if row['scenario']=='calm':continue
        calm=root/row['branch']/'calm'/f'seed-{row["seed"]}'
        target=root/'contacts'/f'{row["branch"]}-{row["scenario"]}-{row["seed"]}.json'
        with (root/f'contacts-{target.stem}.log').open('x') as log:
            subprocess.run([sys.executable,'-B','-m','scripts.inspect_recovery_steps','--calm',str(calm),
                '--pushed',row['path'],'--output',str(target),'--zoom','1.1','4.0'],stdout=log,stderr=subprocess.STDOUT,check=True)
        reports.append(str(target))
    report={'passed_engineering_checks':True,'runs':records,'contact_reports':reports,
        'rate_one_native_identity_exact':True,'all_common_prefixes_through_1p4_exact':True,
        'elapsed_seconds':time.monotonic()-started,'scope':manifest['scope']}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
