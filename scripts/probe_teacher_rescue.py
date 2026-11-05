"""Matched training-state rescue probes and provenance-checked teacher targets."""
import copy
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

# Avoid holding model memory alongside the unit-test process.
subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],check=True)
import numpy as np
import torch
from human_fly.balance import stable
from human_fly.imitation import Student
from human_fly.ppo import command_anchor_targets
from human_fly.runtime import ZONE
from human_fly.stage0 import load_components,record_episode,sha256,source_manifest
from human_fly.teacher_rescue import TeacherRescue

root=Path('artifacts/fullbody/teacher-rescue-20261031');root.mkdir(parents=True,exist_ok=False)
checkpoint=Path('artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt')
torch.set_num_threads(2)
student=Student(checkpoint,backend='compiled')
env,norm,teacher,config=load_components('teacher',False,20,'full')
small=json.loads(Path('configs/fullbody-curriculum-small.json').read_text())
gentle=copy.deepcopy(small)
for profile in gentle['push_sequence']['profiles']: profile['force_newtons']=[v*10 for v in profile['force_newtons']]
gentle['wind']['max_newtons']*=10
scenarios=[{'name':'calm','config':{}},{'name':'sequence-0.1','config':small},{'name':'sequence-1.0','config':gentle}]
(root/'scenarios.json').write_text(json.dumps(scenarios,indent=2)+'\n')
manifest=source_manifest('full')
manifest.update(created_at=datetime.now(ZONE).isoformat(),config=config,checkpoint=str(checkpoint),
    checkpoint_sha256=sha256(checkpoint),seeds=list(range(400,408)),script_sha256=sha256(Path(__file__)),
    scope='Training-only teacher-rescue feasibility; no new fly learning or held-out evaluation',
    trigger={'earliest_seconds':.6,'consecutive_unstable_seconds':.12,'criteria':'human_fly.balance.stable'})
for branch in ('baseline','rescue'):
    for scenario in scenarios:
        out=root/branch/scenario['name'];out.mkdir(parents=True)
        (out/'manifest.json').write_text(json.dumps({**manifest,'branch':branch,'disturbances':scenario['config']},indent=2)+'\n')
comparisons=[]

def tail_dwell(rows):
    start=rows[-1]['time']
    for row in reversed(rows):
        if not stable(row['balance']): break
        start=row['time']
    return rows[-1]['time']-start

try:
    for scenario in scenarios:
        for seed in range(400,408):
            pair={}
            for branch in ('baseline','rescue'):
                path=root/branch/scenario['name']/f'seed-{seed}'
                controller=TeacherRescue(env.unwrapped,student,teacher,branch=='rescue')
                m=record_episode(env,norm,controller,'student',seed,path,800,0,False,
                    cycle_frame=1,disturbance_config=scenario['config'],continue_after_failure=True)
                rows=json.loads((path/'telemetry.json').read_text())
                m['rescue']={'takeover_time':controller.trigger.time,'takeover_step':controller.takeover_step,
                    'final_stable_dwell_seconds':tail_dwell(rows),
                    'scope':'Teacher takes all 700 actions after a causal trigger; not learned fly recovery' if branch=='rescue' else 'Pure retained fly controller; teacher queries do not affect actions'}
                (path/'metrics.json').write_text(json.dumps(m,indent=2)+'\n')
                pair[branch]=m
                if branch=='baseline': continue
                original=root/'baseline'/scenario['name']/f'seed-{seed}/traces.npz'
                with np.load(original) as baseline,np.load(path/'traces.npz') as changed:
                    count=controller.takeover_step if controller.takeover_step is not None else min(len(baseline['policy_action']),len(changed['policy_action']))
                    assert count<=len(baseline['policy_action'])
                    for key in ('qpos','qvel','act'):
                        np.testing.assert_array_equal(baseline[key][:count+1],changed[key][:count+1])
                    np.testing.assert_array_equal(baseline['policy_action'][:count],changed['policy_action'][:count])
                    m['rescue']['common_prefix_steps_bit_identical']=count
                    baseline_failed=pair['baseline']['physical_fall'] is not None or pair['baseline']['invalid_transition'] is not None or pair['baseline']['rescue']['final_stable_dwell_seconds']<1.-1e-9
                    qualified=bool(controller.takeover_step is not None and baseline_failed and
                                   not m['physical_fall'] and not m['invalid_transition'] and
                                   m['rescue']['final_stable_dwell_seconds']>=1.-1e-9)
                    m['rescue']['qualified_training_demonstration']=qualified
                    if qualified:
                        target=np.asarray(controller.targets[:m['steps']],dtype=np.float32)
                        command_anchor_targets(torch.from_numpy(target),student.policy.config['muscle_groups'])
                        output=root/'training-targets'/scenario['name']/f'seed-{seed}';output.mkdir(parents=True)
                        np.savez_compressed(output/'traces.npz',policy_observation=changed['policy_observation'],expert_action=target,
                                            teacher_selected=np.asarray(controller.teacher_selected[:m['steps']]))
                        metadata={'mode':'teacher_query','label_controller':'teacher','kinematic_play':False,'seed':seed,'steps':m['steps'],
                            'source_episode':str(path),'source_trace_sha256':sha256(path/'traces.npz'),
                            'baseline_trace_sha256':sha256(original),'rescue':m['rescue'],
                            'scope':'Whole-body teacher targets on student prefix and physically successful teacher takeover; not pure-fly success'}
                        (output/'metrics.json').write_text(json.dumps(metadata,indent=2)+'\n')
                (path/'metrics.json').write_text(json.dumps(m,indent=2)+'\n')
            row={'scenario':scenario['name'],'seed':seed,'baseline_fall':pair['baseline']['physical_fall'],
                 'rescue_fall':pair['rescue']['physical_fall'],'baseline_invalid':pair['baseline']['invalid_transition'],
                 'rescue_invalid':pair['rescue']['invalid_transition'],'rescue':pair['rescue']['rescue']}
            comparisons.append(row);(root/'comparisons.json').write_text(json.dumps(comparisons,indent=2)+'\n')
            print(json.dumps(row),flush=True)
finally: norm.close()
for branch in ('baseline','rescue'):
    for module in ('scripts.validate_balance','scripts.analyze_push_sequence'):
        subprocess.run([sys.executable,'-B','-m',module,str(root/branch)],check=True)
summary={s['name']:{'pairs':8,'qualified_rescues':sum(r['rescue']['qualified_training_demonstration'] for r in comparisons if r['scenario']==s['name']),
                  'baseline_falls':sum(r['baseline_fall'] is not None for r in comparisons if r['scenario']==s['name']),
                  'rescue_falls':sum(r['rescue_fall'] is not None for r in comparisons if r['scenario']==s['name'])} for s in scenarios}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)
