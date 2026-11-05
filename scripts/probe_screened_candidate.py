"""Stress, upper-feedback interventions and strict contact review after development qualification."""
from datetime import datetime
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from human_fly.runtime import ZONE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();review=json.loads((args.pilot/'review.json').read_text())
    assert review['development_candidate_qualified'], 'Requires the complete expanded engineering review'
    selected=json.loads(Path('configs/retained-controller.json').read_text())
    assert review['baseline_checkpoint_sha256']==selected['checkpoint_sha256']
    checkpoint=Path(review['checkpoint'])
    def sha(path):
        with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    assert sha(checkpoint)==review['checkpoint_sha256']
    baseline=Path('artifacts/fullbody/qualified-diagnostics-20261031/stress')
    scenarios=json.loads(Path('configs/fullbody-sequence-diagnostics.json').read_text())
    for scenario in scenarios:
        m=json.loads((baseline/scenario['name']/'manifest.json').read_text())
        assert m['checkpoint_sha256']==selected['checkpoint_sha256']
        assert m['seeds']==[110,111,112,113] and m['disturbances']==scenario['config']
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,root/Path(__file__).name)
    def run(name,command):
        print(json.dumps({'stage':name,'time':datetime.now(ZONE).isoformat()}),flush=True)
        with (root/f'{name}.log').open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    def validate(name,folder):
        for module in ('scripts.validate_balance','scripts.analyze_push_sequence'):
            run(name+'-'+module.split('.')[-1],[sys.executable,'-B','-m',module,str(folder)])
    stress=root/'stress'
    run('stress',[sys.executable,'-u','-B','-m','scripts.evaluate_fullbody','--checkpoint',str(checkpoint),
        '--output',str(stress),'--scenarios','configs/fullbody-sequence-diagnostics.json',
        '--seeds','110','111','112','113','--cycles','30','--max-steps','1500'])
    validate('stress',stress)
    import numpy as np
    pairs=[]
    for scenario in scenarios:
        name=scenario['name']
        old=json.loads((baseline/name/'manifest.json').read_text())
        new=json.loads((stress/name/'manifest.json').read_text())
        for key in ('msgym_commit','body_commit','files','versions','config','disturbances','seeds'):
            assert old[key]==new[key],key
        for seed in (110,111,112,113):
            paths=[folder/name/f'seed-{seed}' for folder in (baseline,stress)]
            metrics=[json.loads((path/'metrics.json').read_text()) for path in paths]
            assert metrics[0]['disturbances']['config']==metrics[1]['disturbances']['config']
            with np.load(paths[0]/'traces.npz') as a,np.load(paths[1]/'traces.npz') as b:
                for key in ('qpos','qvel','act'):np.testing.assert_array_equal(a[key][0],b[key][0])
            row={'scenario':name,'seed':seed}
            for who,m in zip(('baseline','candidate'),metrics):
                ends=[m['simulation_seconds']]
                for key in ('physical_fall','invalid_transition'):
                    if m.get(key):ends.append(m[key].get('time',m[key].get('last_valid_time',m['simulation_seconds'])))
                row[who]={'prefall_seconds':min(ends),'survived':not m['physical_fall'] and not m['invalid_transition'],
                    'fall':m['physical_fall'],'invalid':m['invalid_transition'],'recovery':m['recovery']}
            pairs.append(row)
    (root/'stress-comparison.json').write_text(json.dumps({'checkpoint':str(checkpoint),
        'checkpoint_sha256':sha(checkpoint),'reused_baseline':str(baseline),
        'matched_states_assets_forces_verified':True,'pairs':pairs,
        'scope':'Twenty paired 30-second development diagnostics, all tiers and regressions; no final test.'},indent=2)+'\n')
    expanded=args.pilot/'expanded-development'
    results=json.loads((expanded/'candidate/results.json').read_text())
    calm={r['seed']:r for r in results if r['scenario']=='calm'}
    chosen=sorted(r['seed'] for r in results if r['scenario']=='sequence-1.0'
        and r['physical_fall'] is None and r['invalid_transition'] is None
        and r['recovery']['classification']=='sequence_stable_through_observation_horizon'
        and calm[r['seed']]['physical_fall'] is None and calm[r['seed']]['invalid_transition'] is None)[:2]
    (root/'selection.json').write_text(json.dumps({'checkpoint':str(checkpoint),
        'stress_seeds':[110,111,112,113],'feedback_and_contact_seeds':chosen,
        'selection':'First two sorted stable four-pulse survivors with full valid calm counterparts. Selected-case intervention, not prevalence.',
        'scope':'No new learning or teacher takeover. Upper/arm replay measures a net closed-loop effect, not an isolated momentum mechanism.'},indent=2)+'\n')
    for region in ('upper','arms'):
        if not chosen:break
        output=root/f'{region}-replay'
        run(region,[sys.executable,'-u','-B','-m','scripts.ablate_upper_feedback','--checkpoint',str(checkpoint),
            '--baseline',str(expanded/'candidate'),'--region',region,'--output',str(output),
            '--scenarios',str(expanded/'scenarios.json'),'--only','calm','sequence-1.0',
            '--seeds',*map(str,chosen),'--cycles','20','--max-steps','800'])
        validate(region,output)
    for seed in chosen:
        run(f'contacts-{seed}',[sys.executable,'-B','-m','scripts.inspect_recovery_steps',
            '--calm',str(expanded/'candidate/calm'/f'seed-{seed}'),
            '--pushed',str(expanded/'candidate/sequence-1.0'/f'seed-{seed}'),
            '--output',str(root/'contacts'/f'seed-{seed}.json'),'--zoom','1','6'])
    print(json.dumps({'completed':str(root),'feedback_seeds':chosen}),flush=True)


if __name__=='__main__':main()
