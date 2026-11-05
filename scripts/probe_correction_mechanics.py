"""Matched calm controls and strict contact evidence for selected teacher rescues."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
from human_fly.correction import TimedTeacherCorrection
from human_fly.imitation import Student
from human_fly.stage0 import load_components, record_episode, sha256, source_manifest


def branch_manifests(root, source, manifest):
    """Give each episode parent its asset/controller provenance for export."""
    for branch, schedule in manifest['branches'].items():
        parent = root/'calm'/branch
        parent.mkdir(parents=True, exist_ok=True)
        metadata = {**manifest, 'source_manifest': str(source/'manifest.json'),
            'source_manifest_sha256': sha256(source/'manifest.json'),
            'disturbances': {}, 'scheduled_takeover_seconds': schedule,
            'scope': 'Matched calm teacher-intervention control; not a learned fly recovery.'}
        with (parent/'manifest.json').open('x') as output:
            output.write(json.dumps(metadata, indent=2)+'\n')


def main():
    started=time.monotonic()
    root=Path('artifacts/biomechanics/correction-mechanics-20261102')
    source=Path('artifacts/fullbody/early-correction-20261102')
    checkpoint=Path('artifacts/verification/balance-actor-20261102/native/initializer.pt')
    manifest=json.loads((source/'manifest.json').read_text())
    assert sha256(checkpoint)==manifest['checkpoint_sha256']
    cases=[('right-jab-10Ns',640),('back-sustained-10Ns',643)]
    root.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,root/Path(__file__).name)
    shutil.copy2('ops/correction-mechanics-20261102.md',root/'specification.md')
    torch.set_num_threads(2)
    student=Student(checkpoint,backend='compiled')
    env,norm,teacher,config=load_components('teacher',False,20,'full')
    native=source_manifest('full')
    assert native['files']==manifest['files'] and config==manifest['config']
    branch_manifests(root, source, manifest)
    records=[]
    try:
        for scenario,seed in cases:
            for branch,schedule in manifest['branches'].items():
                if time.monotonic()-started>900:raise TimeoutError('Correction-mechanics budget reached')
                folder=root/'calm'/branch/f'seed-{seed}'
                pushed=source/branch/scenario/f'seed-{seed}'
                controller=TimedTeacherCorrection(env.unwrapped,student,teacher,schedule)
                metrics=record_episode(env,norm,controller,'student',seed,folder,800,0,False,
                    cycle_frame=1,disturbance_config={},continue_after_failure=True,aligned_balance=True)
                metrics['correction']={'scheduled_takeover_seconds':schedule,
                    'takeover_time':controller.takeover_time,'takeover_step':controller.takeover_step,
                    'scope':'Matched calm teacher-intervention control; not a learned fly recovery.'}
                (folder/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
                with np.load(folder/'traces.npz') as a,np.load(pushed/'traces.npz') as b:
                    count=int(round(1.4/metrics['control_dt']))
                    for key in ('qpos','qvel','act'):
                        np.testing.assert_array_equal(a[key][:count+1],b[key][:count+1])
                    for key in ('policy_action','policy_observation','external_wrench'):
                        np.testing.assert_array_equal(a[key][:count],b[key][:count])
                row={'scenario':scenario,'seed':seed,'branch':branch,'calm':str(folder),'pushed':str(pushed),
                    'calm_trace_sha256':sha256(folder/'traces.npz'),'pushed_trace_sha256':sha256(pushed/'traces.npz'),
                    'prefix_steps_bit_identical':count,'calm_fall':metrics['physical_fall'],'calm_invalid':metrics['invalid_transition']}
                records.append(row)
                (root/'controls.json').write_text(json.dumps(records,indent=2)+'\n')
                print(json.dumps(row),flush=True)
    finally:norm.close()
    for row in records:
        target=root/'contacts'/f'{row["scenario"]}-{row["seed"]}-{row["branch"]}.json'
        with (root/f'contacts-{row["scenario"]}-{row["branch"]}.log').open('x') as log:
            subprocess.run([sys.executable,'-u','-B','-m','scripts.inspect_recovery_steps','--calm',row['calm'],
                '--pushed',row['pushed'],'--output',str(target),'--zoom','1.1','4.0'],stdout=log,stderr=subprocess.STDOUT,check=True)
        report=json.loads(target.read_text())
        row['contacts_report']=str(target)
        row['qualified_post_push_alignment']=[r for r in report['qualified_alignment'] if r['actual']['time']>=1.4-1e-9]
    (root/'report.json').write_text(json.dumps({'cases':records,'elapsed_seconds':time.monotonic()-started,
        'scope':'Selected training-only teacher interventions with matched calm controls. No fitting data added and no pure-fly robustness or adaptive-extra-step claim.'},indent=2)+'\n')
    subprocess.run([sys.executable,'-u','-B','-m','scripts.plot_correction_mechanics'],check=True)
    print(json.dumps({'completed':str(root),'seconds':time.monotonic()-started}),flush=True)


if __name__=='__main__':main()
