"""Measure the matched teacher ceiling and collect qualified long demonstrations."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch
from human_fly.balance import stable
from human_fly.ppo import command_anchor_targets
from human_fly.runtime import ZONE
from human_fly.stage0 import load_components,record_episode,sha256,source_manifest


root=Path('artifacts/fullbody/teacher-rescue-20261031')
assert (root/'summary.json').exists()
output=root/'teacher';output.mkdir(exist_ok=False)
qualified=root/'qualified';qualified.mkdir(exist_ok=False)
torch.set_num_threads(2)
scenarios=json.loads((root/'scenarios.json').read_text())
groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
env,norm,teacher,config=load_components('teacher',False,20,'full')
manifest=source_manifest('full')
manifest.update(created_at=datetime.now(ZONE).isoformat(),config=config,seeds=list(range(400,408)),
                script_sha256=sha256(Path(__file__)),scope='Matched full-teacher training-state ceiling; not fly evaluation')
snapshot=root/'source_snapshot';snapshot.mkdir(exist_ok=False)
for source in [*Path('human_fly').glob('*.py'),Path(__file__),Path('scripts/probe_teacher_rescue.py')]:
    shutil.copy2(source,snapshot/source.name)
entries=[];results=[]

def tail_dwell(rows):
    start=rows[-1]['time']
    for row in reversed(rows):
        if not stable(row['balance']): break
        start=row['time']
    return rows[-1]['time']-start

def retain(source, scenario, kind, metadata):
    destination=qualified/f'seed-{metadata["seed"]}-{scenario}-{kind}';destination.mkdir()
    target_key='expert_action' if metadata['mode']=='teacher_query' else 'policy_action'
    with np.load(source/'traces.npz') as data:
        x=data['policy_observation'].astype(np.float32);y=data[target_key].astype(np.float32)
        assert len(x)==len(y)==metadata['steps'] and np.isfinite(x).all() and np.isfinite(y).all()
        command_anchor_targets(torch.from_numpy(y),groups)
        np.savez_compressed(destination/'traces.npz',policy_observation=x,**{target_key:y})
    metadata={**metadata,'sample_kind':kind,'source_episode':str(source),'source_trace_sha256':sha256(source/'traces.npz'),
              'selection':'No fall/invalid transition and final physical stability dwell >=1 s; mixed rescues additionally require a failed/unstable matched baseline.'}
    (destination/'metrics.json').write_text(json.dumps(metadata,indent=2)+'\n')
    entries.append({'path':str(destination),'seed':metadata['seed'],'scenario':scenario,'kind':kind,'rows':metadata['steps'],
                    'sha256':sha256(destination/'traces.npz')})

try:
    for scenario in scenarios:
        folder=output/scenario['name'];folder.mkdir()
        (folder/'manifest.json').write_text(json.dumps({**manifest,'disturbances':scenario['config']},indent=2)+'\n')
        for seed in range(400,408):
            path=folder/f'seed-{seed}'
            m=record_episode(env,norm,teacher,'teacher',seed,path,800,0,False,cycle_frame=1,
                             disturbance_config=scenario['config'],continue_after_failure=True)
            rows=json.loads((path/'telemetry.json').read_text())
            m['final_stable_dwell_seconds']=tail_dwell(rows)
            with np.load(root/'baseline'/scenario['name']/f'seed-{seed}/traces.npz') as baseline,np.load(path/'traces.npz') as actual:
                for key in ('qpos','qvel','act'): np.testing.assert_array_equal(baseline[key][0],actual[key][0])
            m['initial_state_matches_fly']=True
            m['qualified_demonstration']=not m['physical_fall'] and not m['invalid_transition'] and m['final_stable_dwell_seconds']>=1.-1e-9
            (path/'metrics.json').write_text(json.dumps(m,indent=2)+'\n')
            if m['qualified_demonstration']: retain(path,scenario['name'],'teacher',m)
            results.append({'scenario':scenario['name'],'seed':seed,'fall':m['physical_fall'],'invalid':m['invalid_transition'],
                            'final_stable_dwell_seconds':m['final_stable_dwell_seconds'],'qualified':m['qualified_demonstration']})
            (output/'results.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results[-1]),flush=True)
finally: norm.close()
for folder in (root/'training-targets').glob('*'):
    for file in folder.glob('seed-*/metrics.json'):
        retain(file.parent,folder.name,'takeover',json.loads(file.read_text()))
(qualified/'manifest.json').write_text(json.dumps({'created_at':datetime.now(ZONE).isoformat(),'episodes':entries,
    'total_rows':sum(e['rows'] for e in entries),'scope':'Training-only whole-body teacher targets. No pure-fly success claim.'},indent=2)+'\n')
for module in ('scripts.validate_balance','scripts.analyze_push_sequence'):
    subprocess.run([sys.executable,'-B','-m',module,str(output)],check=True)
summary={s['name']:{'trials':8,'falls':sum(r['fall'] is not None for r in results if r['scenario']==s['name']),
                  'invalid':sum(r['invalid'] is not None for r in results if r['scenario']==s['name']),
                  'qualified_demonstrations':sum(r['qualified'] for r in results if r['scenario']==s['name'])} for s in scenarios}
(output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({'teacher':summary,'demonstration_rows':sum(e['rows'] for e in entries),'demonstration_episodes':len(entries)}),flush=True)
# End this scientific process before loading another model-heavy worker.
# Regional probes and viewer export are separate supervised phases.
