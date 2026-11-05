"""Bounded CPU teacher/fly sequence diagnostics and a compact inspection export."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

from human_fly.imitation import Student
from human_fly.runtime import ZONE
from human_fly.stage0 import load_components,record_episode,source_manifest,sha256

subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],check=True)
torch.set_num_threads(2)
checkpoint=Path('artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt')
scenarios=json.loads(Path('configs/fullbody-sequence-diagnostics.json').read_text())
selected=[]
for mode in ('teacher','student'):
    root=Path(f'artifacts/fullbody/sequences-{mode}-prep-20261030')
    root.mkdir(parents=True,exist_ok=False)
    env,norm,expert,config=load_components('teacher' if mode=='teacher' else 'zero',False,30,'full')
    policy=expert if mode=='teacher' else Student(checkpoint,backend='compiled')
    manifest=source_manifest('full')
    manifest.update(created_at=datetime.now(ZONE).isoformat(),mode=mode,config=config,
                    checkpoint=str(checkpoint) if mode=='student' else None,
                    checkpoint_sha256=sha256(checkpoint) if mode=='student' else None,
                    scope='Two development starts; sequence pipeline preparation, not trained multi-push recovery')
    results=[]
    try:
        for scenario in scenarios:
            out=root/scenario['name'];out.mkdir()
            (out/'manifest.json').write_text(json.dumps({**manifest,'disturbances':scenario['config']},indent=2)+'\n')
            for seed in (100,103):
                episode=out/f'seed-{seed}'
                result=record_episode(env,norm,policy,mode,seed,episode,1500,0,False,cycle_frame=1,
                                      disturbance_config=scenario['config'],continue_after_failure=True)
                result['scenario']=scenario['name'];results.append(result)
                (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')
                print(json.dumps({'mode':mode,'scenario':scenario['name'],'seed':seed,
                                  'duration':result['simulation_seconds'],'fall':result['physical_fall'],
                                  'recovery':result['recovery']['classification']}),flush=True)
                if seed==100 and scenario['name']!='calm':
                    selected.append({'path':str(episode),'label':f'{"Fly 250k" if mode=="student" else "Teacher"} · {scenario["name"]} · {seed}',
                                     'group':'Sequence preparation','reason':'Preselected seed 100 across disturbance tiers; no new recovery learning. Includes the complete recorded fall aftermath when dynamics remain valid.'})
    finally:
        norm.close()
    subprocess.run([sys.executable,'-B','-m','scripts.validate_balance',str(root)],check=True)
    subprocess.run([sys.executable,'-B','-m','scripts.analyze_push_sequence',str(root)],check=True)
    if mode=='student':
        with np.load(root/'calm/seed-100/traces.npz') as actual,np.load('artifacts/fullbody/grouped-round2-250k-endurance-dev/calm/seed-100/traces.npz') as previous:
            for key in ('qpos','qvel','act','policy_action','external_force','external_wrench'):
                np.testing.assert_array_equal(actual[key],previous[key][:len(actual[key])])
        (root/'calm-prefix-check.json').write_text(json.dumps({'passed':True,'scope':'Added telemetry/sequence support preserves the retained calm trajectory bit-for-bit.'})+'\n')
selection=Path('configs/viewer-sequence-preparation.json')
selected.sort(key=lambda row:not row['label'].startswith('Fly'))
selection.write_text(json.dumps(selected,indent=2)+'\n')
subprocess.run(['npm','run','build'],cwd='web/viewer',check=True)
subprocess.run([sys.executable,'-B','-m','human_fly.three_export','--runs',str(selection),
                '--output','artifacts/three-viewer-sequences-prep','--body','full','--hide-tendons'],check=True)
subprocess.run(['node','scripts/check_fullbody_viewer.mjs','artifacts/three-viewer-sequences-prep'],check=True)
