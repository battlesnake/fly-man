"""Record stable, training-only initializer behavior without relabelling it as expert."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch

from human_fly.balance import stable
from human_fly.imitation import Student
from human_fly.runtime import ZONE
from human_fly.stage0 import load_components, record_episode, sha256, source_manifest


p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--seeds', nargs='+', type=int, required=True)
p.add_argument('--max-steps', type=int, default=800)
p.add_argument('--reuse-calm', type=Path, help='Reuse already verified calm episodes from this exact initializer; missing starts are recorded normally')
args=p.parse_args()
if any(not 200<=seed<1000 for seed in args.seeds):
    raise ValueError('Use explicitly allocated training seeds; development and legacy test starts are excluded')
args.output.mkdir(parents=True, exist_ok=False)
torch.set_num_threads(2)
student=Student(args.checkpoint, backend='compiled')
env,norm,_,config=load_components('zero',False,30,'full')
manifest=source_manifest('full')
manifest.update(created_at=datetime.now(ZONE).isoformat(), checkpoint=str(args.checkpoint),
    checkpoint_sha256=sha256(args.checkpoint),config=config,
    script_sha256=sha256(Path(__file__)),scope='Training-only initializer actions; not teacher labels')
episodes=args.output/'calm';episodes.mkdir()
(episodes/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
xs=[];ys=[];provenance=[]
try:
    for seed in args.seeds:
        out=episodes/f'seed-{seed}'
        reused=args.reuse_calm/f'seed-{seed}' if args.reuse_calm else None
        if reused is not None and (reused/'metrics.json').exists():
            old=json.loads((args.reuse_calm/'manifest.json').read_text())
            for key in ('checkpoint_sha256','files','versions','config'):
                assert old[key]==manifest[key], ('Reuse mismatch',key)
            assert old['disturbances']=={} and old['max_steps']==args.max_steps
            out=reused;metrics=json.loads((out/'metrics.json').read_text())
            assert metrics['seed']==seed and metrics.get('actor_balance_feature_version')==student.balance_feature_version
        else:
            metrics=record_episode(env,norm,student,'student',seed,out,args.max_steps,0,False,
                cycle_frame=1,disturbance_config={},continue_after_failure=True)
        rows=json.loads((out/'telemetry.json').read_text())
        fall=metrics['physical_fall']['time'] if metrics['physical_fall'] else float('inf')
        with np.load(out/'traces.npz') as data:
            indices=[i for i,t in enumerate(data['observation_time'])
                     if i%3==0 and t<fall-.5 and stable(rows[i]['balance'])]
            xs.append(data['policy_observation'][indices].astype(np.float32))
            ys.append(data['policy_action'][indices].astype(np.float32))
        provenance.append({'seed':seed,'rows':len(indices),'trace':str(out/'traces.npz'),
            'sha256':sha256(out/'traces.npz'),'fall':metrics['physical_fall'],
            'invalid_transition':metrics['invalid_transition']})
        print(json.dumps(provenance[-1]),flush=True)
finally:
    norm.close()
archive=args.output/'behavior-anchor.npz'
np.savez_compressed(archive,observations=np.concatenate(xs),actions=np.concatenate(ys))
report={'format':'initializer-behavior-v1','created_at':datetime.now(ZONE).isoformat(),
    'balance_feature_version':student.balance_feature_version,
    'checkpoint':str(args.checkpoint),'checkpoint_sha256':sha256(args.checkpoint),
    'data_sha256':sha256(archive),'rows':sum(p['rows'] for p in provenance),
    'episodes':provenance,'selection':'Every third control frame in the physical stability band, before fall minus 0.5 s; calm training seeds only.',
    'scope':'Frozen initializer actions on its own visited states, not teacher demonstrations.'}
archive.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
