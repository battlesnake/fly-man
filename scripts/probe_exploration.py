"""Paired frozen-policy noise study on training starts, with complete recorded falls."""
from copy import deepcopy
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from human_fly.balance import stable
from human_fly.exploration import FrozenNoisyStudent
from human_fly.imitation import Student
from human_fly.recovery import physical_reward
from human_fly.runtime import ZONE
from human_fly.stage0 import load_components,record_episode,source_manifest,sha256


parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--resume',action='store_true')
args=parser.parse_args()
root=Path('artifacts/fullbody/exploration-probe-20261101');root.mkdir(parents=True,exist_ok=args.resume)
retained=json.loads(Path('configs/retained-controller.json').read_text())
checkpoint=Path(retained['checkpoint']);assert sha256(checkpoint)==retained['checkpoint_sha256']
small=json.loads(Path('configs/fullbody-curriculum-small.json').read_text())
gentle=deepcopy(small)
for profile in gentle['push_sequence']['profiles']:
    profile['force_newtons']=[v*10 for v in profile['force_newtons']]
gentle['wind']['max_newtons']*=10
scenarios=[{'name':'calm','config':{}},{'name':'sequence-0.1','config':small},{'name':'sequence-1.0','config':gentle}]
if args.resume:assert json.loads((root/'scenarios.json').read_text())==scenarios
else:(root/'scenarios.json').write_text(json.dumps(scenarios,indent=2)+'\n')
torch.set_num_threads(2)
student=Student(checkpoint,backend='compiled')
before={k:v.clone() for k,v in student.policy.state_dict().items()}
env,norm,_,config=load_components('zero',False,30,'full')
manifest=source_manifest('full');manifest.update(created_at=datetime.now(ZONE).isoformat(),
    checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),config=config,
    seeds=list(range(500,508)),scales=[0.,.001,.005,.02],script_sha256=sha256(Path(__file__)),
    noise='Independent CPU standard-normal draws in 138 command dimensions; seed=100000+physical seed, shared across scale/scenario; expansion/clipping/sigmoid as PPO. CPU and CUDA RNG streams are not asserted identical.',
    scope='Training-only diagnostic. Frozen actor, no optimizer and no new learned policy.')
snapshot=root/'source_snapshot'
if args.resume:
    original=json.loads((root/'manifest.json').read_text())
    for key in ('checkpoint_sha256','config','seeds','scales','noise','scope',
                'msgym_commit','body_commit','files','versions','dependency_lock_sha256','body_variant'):
        assert manifest[key]==original[key],key
    for source in snapshot.glob('*.py'):
        if source.name!=Path(__file__).name:
            assert sha256(Path('human_fly')/source.name)==sha256(source),source.name
    stamp=datetime.now(ZONE).strftime('%Y%m%dT%H%M%S')
    (root/f'resume-{stamp}.json').write_text(json.dumps({'started_at':manifest['created_at'],
        'script_sha256':manifest['script_sha256'],'core_sources_unchanged':True},indent=2)+'\n')
    shutil.copy2(__file__,root/f'resume-{stamp}.py');manifest=original
else:
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');snapshot.mkdir()
    for source in [*Path('human_fly').glob('*.py'),Path(__file__)]:shutil.copy2(source,snapshot/source.name)
all_results=[]
try:
    for sigma in manifest['scales']:
        branch=root/f'std-{sigma:g}';branch.mkdir(exist_ok=args.resume);results=[]
        for scenario in scenarios:
            folder=branch/scenario['name'];folder.mkdir(exist_ok=args.resume)
            if not (folder/'manifest.json').exists():
                (folder/'manifest.json').write_text(json.dumps({**manifest,'std':sigma,'disturbances':scenario['config']},indent=2)+'\n')
            for seed in manifest['seeds']:
                out=folder/f'seed-{seed}'
                complete=out/'metrics.json'
                if complete.exists():
                    m=json.loads(complete.read_text())
                    assert args.resume and m['seed']==seed
                    if 'exploration_std' in m:
                        assert m['exploration_std']==sigma
                        results.append(m);all_results.append(m)
                        (branch/'results.json').write_text(json.dumps(results,indent=2)+'\n')
                        continue
                else:
                    if out.exists():
                        incomplete=root/'incomplete'/f'{branch.name}-{scenario["name"]}-seed-{seed}-{stamp}'
                        incomplete.parent.mkdir(exist_ok=True);out.rename(incomplete)
                    controller=FrozenNoisyStudent(student,sigma,100000+seed)
                    m=record_episode(env,norm,controller,'student',seed,out,800,0,sigma>0,
                        cycle_frame=1,disturbance_config=scenario['config'],continue_after_failure=True)
                rows=json.loads((out/'telemetry.json').read_text())
                fall=m['physical_fall']['time'] if m['physical_fall'] else m['simulation_seconds']
                valid=[r for r in rows[1:] if r['time']<=fall+1e-9]
                total=0.
                with np.load(out/'traces.npz') as data:
                    controls=data['ctrl']
                    for i,row in enumerate(valid):
                        reward,_=physical_reward(row['balance'],controls[i+1],controls[i],row['pose_mae'],
                            m['physical_fall'] is not None and row['time']>=fall-1e-9)
                        total+=reward
                m.update(scenario=scenario['name'],exploration_std=sigma,
                    physical_task_return_before_fall=total,
                    physical_task_mean_reward=total/len(valid) if valid else None,
                    prefall_seconds=fall,stable_fraction=float(np.mean([stable(r['balance']) for r in valid])) if valid else 0.,
                    exploration_scope=manifest['scope'])
                (out/'metrics.json').write_text(json.dumps(m,indent=2)+'\n')
                results.append(m);all_results.append(m)
                (branch/'results.json').write_text(json.dumps(results,indent=2)+'\n')
                print(json.dumps({k:m[k] for k in ('scenario','seed','exploration_std','prefall_seconds','physical_fall','invalid_transition','physical_task_return_before_fall')}),flush=True)
finally:norm.close()
assert all(torch.equal(value,before[name]) for name,value in student.policy.state_dict().items())
assert sha256(checkpoint)==retained['checkpoint_sha256']
summary={}
for sigma in manifest['scales']:
    summary[str(sigma)]={}
    for scenario in scenarios:
        rows=[r for r in all_results if r['exploration_std']==sigma and r['scenario']==scenario['name']]
        summary[str(sigma)][scenario['name']]={'trials':len(rows),
            'no_fall':sum(r['physical_fall'] is None and r['invalid_transition'] is None for r in rows),
            'invalid':sum(r['invalid_transition'] is not None for r in rows),
            'mean_prefall_seconds':float(np.mean([r['prefall_seconds'] for r in rows])),
            'mean_physical_return':float(np.mean([r['physical_task_return_before_fall'] for r in rows])),
            'mean_stable_fraction':float(np.mean([r['stable_fraction'] for r in rows]))}
report={'summary':summary,'actor_state_bit_identical':True,'checkpoint_sha256':sha256(checkpoint),
    'weight_assertion_scope':'Current worker start/end. A prior timeout may precede its final assertion; check action-validation.json for all recorded commands across workers.',
    'scope':manifest['scope'],'reward_scope':'Physical task reward through first fall or horizon, excluding fall aftermath. A numerical stop is reported separately without inventing a physical transition.'}
(root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
