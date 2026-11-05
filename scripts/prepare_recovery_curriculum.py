"""Calibrate repeated loads and collect a separate initializer-behavior anchor."""
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

from human_fly.balance import stable
from human_fly.imitation import Student
from human_fly.runtime import ZONE
from human_fly.stage0 import load_components,record_episode,source_manifest,sha256


root=Path('artifacts/fullbody/curriculum-preparation-20261031')
root.mkdir(parents=True,exist_ok=False)
checkpoint=Path('artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt')
template=json.loads(Path('configs/fullbody-sequence-training.json').read_text())
scenarios=[{'name':'calm','config':{}}]
for scale in (.02,.05,.1,.25):
    config=deepcopy(template)
    for profile in config['push_sequence']['profiles']:
        profile['force_newtons']=[x*scale for x in profile['force_newtons']]
    config['wind']['max_newtons']*=scale
    scenarios.append({'name':f'sequence-{scale:g}','config':config})
scenario_path=Path('configs/fullbody-curriculum-calibration.json')
scenario_path.write_text(json.dumps(scenarios,indent=2)+'\n')
subprocess.run([sys.executable,'-u','-B','-m','scripts.evaluate_fullbody',
    '--checkpoint',str(checkpoint),'--output',str(root/'calibration'),
    '--scenarios',str(scenario_path),'--seeds','100','101','102','103','104','105',
    '--cycles','20','--max-steps','800'],check=True)
subprocess.run([sys.executable,'-B','-m','scripts.validate_balance',str(root/'calibration')],check=True)
subprocess.run([sys.executable,'-B','-m','scripts.analyze_push_sequence',str(root/'calibration')],check=True)

torch.set_num_threads(2)
student=Student(checkpoint,backend='compiled')
env,norm,_,config=load_components('zero',False,20,'full')
anchors=root/'behavior';anchors.mkdir()
manifest=source_manifest('full')
manifest.update(created_at=datetime.now(ZONE).isoformat(),checkpoint=str(checkpoint),
                checkpoint_sha256=sha256(checkpoint),config=config,scope='Training-only initializer behavior; not teacher action labels')
(anchors/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
xs=[];ys=[];provenance=[]
try:
    for seed in range(200,216):
        out=anchors/f'seed-{seed}'
        metrics=record_episode(env,norm,student,'student',seed,out,700,0,False,
            cycle_frame=1,disturbance_config={},continue_after_failure=True)
        rows=json.loads((out/'telemetry.json').read_text())
        fall=metrics['physical_fall']['time'] if metrics['physical_fall'] else float('inf')
        with np.load(out/'traces.npz') as data:
            # Action at t belongs to telemetry at t, not the post-action state.
            indices=[i for i,t in enumerate(data['observation_time'])
                     if i%3==0 and t<fall-.5 and stable(rows[i]['balance'])]
            xs.append(data['policy_observation'][indices].astype(np.float32))
            ys.append(data['policy_action'][indices].astype(np.float32))
        provenance.append({'seed':seed,'rows':len(indices),'trace':str(out/'traces.npz'),
                           'sha256':sha256(out/'traces.npz'),'fall':metrics['physical_fall']})
        print(json.dumps({'anchor_seed':seed,'rows':len(indices),'fall':metrics['physical_fall']}),flush=True)
finally:
    norm.close()
archive=root/'behavior-anchor.npz'
np.savez_compressed(archive,observations=np.concatenate(xs),actions=np.concatenate(ys))
report={'format':'initializer-behavior-v1','created_at':datetime.now(ZONE).isoformat(),
        'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
        'data_sha256':sha256(archive),'rows':sum(p['rows'] for p in provenance),
        'episodes':provenance,'selection':'Every third control frame in the physical stability band, before fall minus 0.5 s; calm training seeds 200–215, separate from development starts.',
        'scope':'Frozen initializer actions on its own visited states, not teacher demonstrations or recovered trajectories.'}
archive.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
