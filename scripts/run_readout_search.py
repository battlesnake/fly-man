"""Bounded episodic learning and unchanged development gates against retained 300k."""
from datetime import datetime
import argparse
import json
from pathlib import Path
import subprocess
import sys
import shutil
from human_fly.runtime import ZONE


p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,default=Path('artifacts/recovery/readout-search-20261101'))
p.add_argument('--iterations',type=int,default=2);p.add_argument('--directions',type=int,default=6)
p.add_argument('--center-directions',action='store_true');p.add_argument('--reuse-baseline',type=Path)
args=p.parse_args()
root=args.output;root.mkdir(parents=True,exist_ok=False)
shutil.copy2(__file__,root/Path(__file__).name)
cpu=sys.executable
def run(name,command):
    print(json.dumps({'stage':name,'time':datetime.now(ZONE).isoformat()}),flush=True)
    with (root/f'{name}.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)

run('tests',[cpu,'-B','-m','unittest','discover','-s','tests','-v'])
training=root/'training'
command=[cpu,'-u','-B','-m','human_fly.parameter_search','--output',str(training),
    '--iterations',str(args.iterations),'--directions',str(args.directions),'--radius','.001','--seed','41']
if args.center_directions:command+=['--center-directions']
if args.reuse_baseline:command+=['--reuse-baseline',str(args.reuse_baseline)]
run('training',command)
result=json.loads((training/'report.json').read_text())
if not result['accepted_updates']:
    report={'retained_unchanged':True,'accepted_updates':0,'reason':'No proposal passed both physical training gates.',
            'training_report':str(training/'report.json'),'development_opened':False}
else:
    baseline=Path('artifacts/recovery/qualified-imitation-20261031/300k/development')
    reports=[]
    for checkpoint in sorted(training.glob('accepted-*.pt')):
        output=root/checkpoint.stem;output.mkdir()
        evaluation=output/'development'
        run(f'{checkpoint.stem}-development',[cpu,'-u','-B','-m','scripts.evaluate_fullbody',
            '--checkpoint',str(checkpoint),'--output',str(evaluation),
            '--scenarios','configs/fullbody-curriculum-calibration.json','--only','calm','sequence-0.1',
            '--seeds','100','101','102','103','104','105','--cycles','20','--max-steps','800'])
        for module in ('scripts.validate_balance','scripts.analyze_push_sequence'):
            run(f'{checkpoint.stem}-{module.split(".")[-1]}',[cpu,'-B','-m',module,str(evaluation)])
        # Reusing the saved parent avoids rerunning completed work, but requires
        # identical starts, forcing schedules, assets and pinned parent identity.
        import numpy as np
        selected=json.loads(Path('configs/retained-controller.json').read_text())
        for scenario in ('calm','sequence-0.1'):
            old_manifest=json.loads((baseline/scenario/'manifest.json').read_text())
            new_manifest=json.loads((evaluation/scenario/'manifest.json').read_text())
            assert old_manifest['checkpoint_sha256']==selected['checkpoint_sha256']
            for field in ('msgym_commit','body_commit','versions','config','disturbances'):
                assert old_manifest[field]==new_manifest[field],field
            for seed in range(100,106):
                paths=[folder/scenario/f'seed-{seed}' for folder in (baseline,evaluation)]
                a,b=[json.loads((path/'metrics.json').read_text()) for path in paths]
                assert a['disturbances']['config']==b['disturbances']['config']
                with np.load(paths[0]/'traces.npz') as old,np.load(paths[1]/'traces.npz') as new:
                    for key in ('qpos','qvel','act'):np.testing.assert_array_equal(old[key][0],new[key][0])
        from human_fly.development_screen import screen
        reviewed=screen(evaluation,baseline)
        reviewed.update(checkpoint=str(checkpoint),parent_checkpoint=json.loads(Path('configs/retained-controller.json').read_text())['checkpoint'],
            baseline_reused=str(baseline),matched_parent_starts_verified=True,
            scope='Development screen against retained 300k; no final test or automatic promotion.')
        (output/'report.json').write_text(json.dumps(reviewed,indent=2)+'\n');reports.append(reviewed)
        print(json.dumps(reviewed),flush=True)
    report={'retained_unchanged':True,'accepted_updates':result['accepted_updates'],'development_reports':reports,
        'next':'Only a screened candidate may proceed to expanded matched development. Retained selection requires manual evidence review.'}
(root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
