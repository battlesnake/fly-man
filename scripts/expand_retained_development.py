"""Evaluate a screened candidate against saved, verified retained-parent trials."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--impact-admission',action='store_true',help='Require the separately declared force-cue admission evidence')
    p.add_argument('--stability-admission',action='store_true',help='Require the separately declared native physical stability admission')
    p.add_argument('--baseline',type=Path,default=Path(
        'artifacts/recovery/qualified-imitation-20261031/300k/expanded-development/candidate'))
    args=p.parse_args()
    if args.impact_admission and args.stability_admission:p.error('Choose one explicitly declared admission')
    def sha256(path):
        with Path(path).open('rb') as source:return hashlib.file_digest(source,'sha256').hexdigest()
    selected=json.loads(Path('configs/retained-controller.json').read_text())
    assert sha256(Path(selected['checkpoint']))==selected['checkpoint_sha256']
    screen=json.loads((args.pilot/'report.json').read_text())
    if args.impact_admission or args.stability_admission:
        admission=json.loads((args.pilot/('stability-admission.json' if args.stability_admission else 'impact-admission.json')).read_text())
        assert admission['admitted'] and all(admission['gates'].values())
        assert admission['checkpoint_sha256']==screen['checkpoint_sha256']
        assert admission['baseline_checkpoint_sha256']==selected['checkpoint_sha256']
    else:assert screen['screening_passed'], 'Candidate must pass the unchanged initial development screen'
    assert screen['parent_checkpoint']==selected['checkpoint'], 'Screen must use the retained parent'
    checkpoint=Path(screen['checkpoint'])
    config=args.baseline.parent/'scenarios.json'
    scenarios=json.loads(config.read_text())
    seeds=list(range(110,120))
    # Refuse an unrelated cached baseline before spending evaluation time.
    for scenario in scenarios:
        m=json.loads((args.baseline/scenario['name']/'manifest.json').read_text())
        assert m['checkpoint_sha256']==selected['checkpoint_sha256']
        assert m['seeds']==seeds and m['disturbances']==scenario['config']
    root=args.pilot/'expanded-development';root.mkdir(exist_ok=args.resume)
    if (root/'scenarios.json').exists():assert json.loads((root/'scenarios.json').read_text())==scenarios
    else:shutil.copy2(config,root/'scenarios.json')
    stamp=datetime.now().strftime('%Y%m%dT%H%M%S')
    shutil.copy2(__file__,root/(f'expand-resume-{stamp}.py' if args.resume else Path(__file__).name))
    output=root/'candidate'
    commands=[
        [sys.executable,'-u','-B','-m','scripts.evaluate_fullbody','--checkpoint',str(checkpoint),
         '--output',str(output),'--scenarios',str(root/'scenarios.json'),
         '--seeds',*map(str,seeds),'--cycles','20','--max-steps','800','--aligned-balance',*(['--resume'] if args.resume else [])],
        *[[sys.executable,'-B','-m',module,str(output)] for module in
          ('scripts.validate_balance','scripts.analyze_push_sequence','scripts.analyze_aligned_balance')],
    ]
    with (root/(f'evaluation-resume-{stamp}.log' if args.resume else 'evaluation.log')).open('x') as log:
        for command in commands:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    import numpy as np
    from human_fly.balance import stable
    def end(row):
        times=[row['simulation_seconds']]
        for key in ('physical_fall','invalid_transition'):
            if row.get(key):times.append(row[key].get('time',row[key].get('last_valid_time',row['simulation_seconds'])))
        return min(times)
    def survivor(row):return row['physical_fall'] is None and row['invalid_transition'] is None
    def motion(path,row):
        data=[r['balance'] for r in json.loads((path/'telemetry.json').read_text()) if r['time']<end(row)]
        return {'mean_forward_speed':float(np.mean([b['com_velocity_world'][0] for b in data])),
                'stable_fraction':float(np.mean([stable(b) for b in data]))}
    comparisons={}
    for scenario in scenarios:
        name=scenario['name'];pairs=[]
        manifests=[json.loads((folder/name/'manifest.json').read_text()) for folder in (args.baseline,output)]
        for field in ('msgym_commit','body_commit','files','versions','config','disturbances','seeds'):
            assert manifests[0][field]==manifests[1][field],field
        assert manifests[1]['checkpoint_sha256']==sha256(checkpoint)
        for seed in seeds:
            paths=[folder/name/f'seed-{seed}' for folder in (args.baseline,output)]
            a,b=[json.loads((path/'metrics.json').read_text()) for path in paths]
            assert a['disturbances']['config']==b['disturbances']['config']
            with np.load(paths[0]/'traces.npz') as old,np.load(paths[1]/'traces.npz') as new:
                for key in ('qpos','qvel','act'):np.testing.assert_array_equal(old[key][0],new[key][0])
            pairs.append({'seed':seed,'baseline_prefall_seconds':end(a),'candidate_prefall_seconds':end(b),
                'baseline_valid_survivor':survivor(a),'candidate_valid_survivor':survivor(b),
                'baseline_invalid':a['invalid_transition'] is not None,
                'candidate_invalid':b['invalid_transition'] is not None,
                'baseline_recovery':a['recovery']['classification'],
                'candidate_recovery':b['recovery']['classification'],
                'baseline_motion':motion(paths[0],a),'candidate_motion':motion(paths[1],b)})
        comparisons[name]={'pairs':pairs,
            'baseline_survivors':sum(r['baseline_valid_survivor'] for r in pairs),
            'candidate_survivors':sum(r['candidate_valid_survivor'] for r in pairs),
            'candidate_invalid':sum(r['candidate_invalid'] for r in pairs),
            'lost_survivor_seeds':[r['seed'] for r in pairs if r['baseline_valid_survivor'] and not r['candidate_valid_survivor']],
            'mean_paired_prefall_gain_seconds':float(np.mean([r['candidate_prefall_seconds']-r['baseline_prefall_seconds'] for r in pairs]))}
    report={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
        'baseline_reused':str(args.baseline),'baseline_checkpoint_sha256':selected['checkpoint_sha256'],
        'development_seeds':seeds,'matched_starts_assets_and_forces_verified':True,'comparisons':comparisons,
        'scope':'Reused development starts; all regressions retained. No final-test opening, automatic promotion or extra-step claim.'}
    (root/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
