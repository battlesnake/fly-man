"""New training-only demonstrations, qualified by sustained physical recovery.

Short strong and long weaker pulses have matched nominal impulses. All physical
failures retain their full aftermath. No evaluation starts or student promotion.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from human_fly.balance import stable
from human_fly.ppo import command_anchor_targets
from human_fly.runtime import ZONE
from human_fly.stage0 import load_components,record_episode,sha256,source_manifest


def tail_dwell(rows,key):
    start=rows[-1]['time']
    for row in reversed(rows):
        if not stable(row[key]):break
        start=row['time']
    return rows[-1]['time']-start


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[440,441,442,443])
    args=p.parse_args()
    if any(not 440<=s<460 for s in args.seeds):raise ValueError('Reserved training starts 440–459 only')
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    env,norm,teacher,config=load_components('teacher',False,30,'full')
    groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
    scenarios=[{'name':'calm','config':{}}]
    for label,location,direction in [('right','right_upper_arm',[0,1,0]),('left','left_upper_arm',[0,-1,0]),
                                     ('back','upper_back',[1,0,0]),('chest','chest',[-1,0,0])]:
        for kind,force,duration in [('jab',100.,.1),('sustained',20.,.5)]:
            scenarios.append({'name':f'{label}-{kind}-10Ns','config':{'push':{
                'location':location,'force_world_newtons':(force*np.asarray(direction)).tolist(),
                'start_seconds':1.4,'duration_seconds':duration}}})
    scenarios.append({'name':'back-sustained-20Ns','config':{'push':{'location':'upper_back',
        'force_world_newtons':[20,0,0],'start_seconds':1.4,'duration_seconds':1.}}})
    (root/'scenarios.json').write_text(json.dumps(scenarios,indent=2)+'\n')
    manifest={**source_manifest('full'),'created_at':datetime.now(ZONE).isoformat(),'config':config,
        'seeds':args.seeds,'script_sha256':sha256(Path(__file__)),
        'qualification':'Full 16 s without physical fall/invalid transition and at least 2 s final continuous stability in BOTH legacy and aligned measurements. All episodes, including rejected ones, are retained.',
        'scope':'Training-only physical human teacher; not fly recovery or a held-out score.'}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    snapshot=root/'source_snapshot';snapshot.mkdir()
    for source in [*Path('human_fly').glob('*.py'),Path(__file__)]:shutil.copy2(source,snapshot/source.name)
    qualified=root/'qualified';qualified.mkdir()
    entries=[];records=[];started=time.perf_counter()
    try:
        for scenario in scenarios:
            folder=root/'episodes'/scenario['name'];folder.mkdir(parents=True)
            (folder/'manifest.json').write_text(json.dumps({**manifest,'disturbances':scenario['config']},indent=2)+'\n')
            for seed in args.seeds:
                episode=folder/f'seed-{seed}'
                metrics=record_episode(env,norm,teacher,'teacher',seed,episode,800,0,False,cycle_frame=1,
                    disturbance_config=scenario['config'],continue_after_failure=True,aligned_balance=True)
                rows=json.loads((episode/'telemetry.json').read_text())
                legacy=tail_dwell(rows,'balance');aligned=tail_dwell(rows,'aligned_balance')
                good=metrics['physical_fall'] is None and metrics['invalid_transition'] is None and metrics['simulation_seconds']>=16.-1e-8 and min(legacy,aligned)>=2.-1e-8
                record={'scenario':scenario['name'],'seed':seed,'qualified':good,'seconds':metrics['simulation_seconds'],
                        'fall':metrics['physical_fall'],'invalid':metrics['invalid_transition'],
                        'final_legacy_stable_dwell_seconds':legacy,'final_aligned_stable_dwell_seconds':aligned}
                metrics['qualification']=record
                (episode/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
                if good:
                    target=qualified/f'seed-{seed}-{scenario["name"]}';target.mkdir()
                    with np.load(episode/'traces.npz') as data:
                        x=data['policy_observation'].astype(np.float32);y=data['policy_action'].astype(np.float32)
                        command_anchor_targets(torch.from_numpy(y),groups)
                        np.savez_compressed(target/'traces.npz',policy_observation=x,policy_action=y)
                    metadata={**metrics,'source_episode':str(episode),'source_sha256':sha256(episode/'traces.npz')}
                    (target/'metrics.json').write_text(json.dumps(metadata,indent=2)+'\n')
                    entries.append({'path':str(target),'seed':seed,'scenario':scenario['name'],'rows':metrics['steps'],'sha256':sha256(target/'traces.npz')})
                records.append(record)
                (root/'results.json').write_text(json.dumps(records,indent=2)+'\n')
                (qualified/'manifest.json').write_text(json.dumps({'episodes':entries,'total_rows':sum(e['rows'] for e in entries),'selection':manifest['qualification']},indent=2)+'\n')
                print(json.dumps(record),flush=True)
        summary={'elapsed_seconds':time.perf_counter()-started,'trials':len(records),'qualified_rows':sum(e['rows'] for e in entries),
                 'by_scenario':{s['name']:sum(r['qualified'] for r in records if r['scenario']==s['name']) for s in scenarios}}
        (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)
    finally:norm.close()


if __name__=='__main__':main()
