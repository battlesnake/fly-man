"""Matched development trials for an articulated fly actor; record fall aftermath."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from human_fly.imitation import Student
from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import load_components, record_episode, sha256, source_manifest


def evaluate(args):
    torch.set_num_threads(2)
    student = Student(args.checkpoint, backend='compiled')
    if student.policy.config['action_dim'] != 700:
        raise ValueError('This evaluation requires the articulated 700-muscle actor')
    scenarios = json.loads(args.scenarios.read_text())
    if args.only:
        known = {s['name'] for s in scenarios}
        if set(args.only)-known:
            raise ValueError('Unknown requested diagnostic')
        scenarios = [s for s in scenarios if s['name'] in args.only]
    resume = getattr(args,'resume',False)
    args.output.mkdir(parents=True, exist_ok=resume)
    env, norm, _, config = load_components('zero', False, args.cycles, 'full')
    manifest = source_manifest('full')
    manifest.update(created_at=datetime.now(ZONE).isoformat(), config=config,
                    torch_threads=2, checkpoint=str(args.checkpoint),
                    script_sha256=sha256(Path(__file__)),seeds=args.seeds,
                    checkpoint_sha256=sha256(args.checkpoint),
                    scope='Development selection only; physical continuation, original tracking score retained')
    stamp=datetime.now(ZONE).strftime('%Y%m%dT%H%M%S')
    shutil.copy2(__file__,args.output/(f'evaluate_fullbody-resume-{stamp}.py' if resume else Path(__file__).name))
    if resume:
        (args.output/f'resume-{stamp}.json').write_text(json.dumps({
            'created_at':manifest['created_at'],'script_sha256':manifest['script_sha256'],
            'experiment_source_sha256':manifest['experiment_source_sha256'],
            'scope':'Preserve completed traces after identity/config checks; archive incomplete directories and rerun only missing episodes.'},indent=2)+'\n')
    results = []
    try:
        for scenario in scenarios:
            out = args.output/scenario['name']
            out.mkdir(exist_ok=resume)
            metadata={**manifest,'disturbances':scenario['config']}
            if (out/'manifest.json').exists():
                old=json.loads((out/'manifest.json').read_text())
                for key in ('msgym_commit','body_commit','files','versions','config','checkpoint_sha256','seeds','disturbances'):
                    assert old[key]==metadata[key],('Resume mismatch',scenario['name'],key)
            else:
                (out/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
            for seed in args.seeds:
                episode=out/f'seed-{seed}'
                if resume and (episode/'metrics.json').exists():
                    row=json.loads((episode/'metrics.json').read_text())
                    assert row['seed']==seed and (episode/'traces.npz').exists() and (episode/'telemetry.json').exists()
                    from human_fly.sensory import validate_recorded_features
                    validate_recorded_features(row,student.policy.config,getattr(args,'aligned_balance',False))
                    row['scenario']=scenario['name'];results.append(row)
                    continue
                if episode.exists():
                    assert resume, 'Existing incomplete episode requires explicit resume'
                    archive=args.output/'incomplete'/f'{scenario["name"]}-seed-{seed}-{stamp}'
                    archive.parent.mkdir(exist_ok=True)
                    episode.rename(archive)
                row = record_episode(env,norm,student,'student',seed,out/f'seed-{seed}',
                                     args.max_steps,0,False,cycle_frame=1,
                                     disturbance_config=scenario['config'],continue_after_failure=True,
                                     aligned_balance=getattr(args,'aligned_balance',False))
                row['scenario'] = scenario['name']
                results.append(row)
                (args.output/'results.json').write_text(json.dumps(results,indent=2)+'\n')
                print(json.dumps({k:row[k] for k in ('scenario','seed','simulation_seconds','first_tracking_failure_seconds','physical_fall','recovery')}),flush=True)
    finally:
        norm.close()
    summary = {}
    for scenario in scenarios:
        rows = [r for r in results if r['scenario']==scenario['name']]
        summary[scenario['name']] = {
            'trials':len(rows), 'falls':sum(r['physical_fall'] is not None for r in rows),
            'invalid':sum(r['invalid_transition'] is not None for r in rows),
            'mean_pre_fall_seconds':float(np.mean([r['physical_fall']['time'] if r['physical_fall'] else r['simulation_seconds'] for r in rows])),
            'recovery_classifications':dict(Counter(r['recovery']['classification'] for r in rows))}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scenarios',type=Path,default=ROOT/'configs/fullbody-diagnostics.json')
    p.add_argument('--only',nargs='+')
    p.add_argument('--seeds',type=int,nargs='+',default=[100,101,102,103])
    p.add_argument('--cycles',type=int,default=10)
    p.add_argument('--max-steps',type=int,default=600)
    p.add_argument('--aligned-balance',action='store_true',help='Additional current-state centroidal diagnostics; legacy gates remain unchanged')
    p.add_argument('--resume',action='store_true',help='Preserve completed traces after checkpoint/assets/config checks; rerun missing episodes only')
    evaluate(p.parse_args())
