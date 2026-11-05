"""Unchanged six-start physical gates against the pinned, cached retained parent."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from human_fly.runtime import ZONE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--pilot',type=Path,required=True)
    args=p.parse_args()
    def sha(path):
        with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    selected=json.loads(Path('configs/retained-controller.json').read_text())
    assert sha(selected['checkpoint'])==selected['checkpoint_sha256']
    baseline=Path('artifacts/recovery/qualified-imitation-20261031/300k/development')
    for scenario in ('calm','sequence-0.1'):
        assert json.loads((baseline/scenario/'manifest.json').read_text())['checkpoint_sha256']==selected['checkpoint_sha256']
    args.pilot.mkdir(parents=True,exist_ok=True)
    assert not (args.pilot/'report.json').exists()
    shutil.copy2(__file__,args.pilot/Path(__file__).name)
    output=args.pilot/'development'
    commands=[('evaluation',[sys.executable,'-u','-B','-m','scripts.evaluate_fullbody','--checkpoint',str(args.checkpoint),
        '--output',str(output),'--scenarios','configs/fullbody-curriculum-calibration.json','--only','calm','sequence-0.1',
        '--seeds','100','101','102','103','104','105','--cycles','20','--max-steps','800','--aligned-balance']),
        *[(module.split('.')[-1],[sys.executable,'-B','-m',module,str(output)]) for module in
            ('scripts.validate_balance','scripts.analyze_push_sequence','scripts.analyze_aligned_balance')]]
    for name,command in commands:
        print(json.dumps({'stage':name,'time':datetime.now(ZONE).isoformat()}),flush=True)
        with (args.pilot/f'{name}.log').open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    import numpy as np
    from human_fly.development_screen import screen
    for scenario in ('calm','sequence-0.1'):
        a,b=[json.loads((root/scenario/'manifest.json').read_text()) for root in (baseline,output)]
        assert b['checkpoint_sha256']==sha(args.checkpoint)
        for key in ('msgym_commit','body_commit','files','versions','config','disturbances','seeds'):assert a[key]==b[key],key
        for seed in range(100,106):
            paths=[root/scenario/f'seed-{seed}' for root in (baseline,output)]
            ma,mb=[json.loads((path/'metrics.json').read_text()) for path in paths]
            assert ma['disturbances']['config']==mb['disturbances']['config']
            with np.load(paths[0]/'traces.npz') as ta,np.load(paths[1]/'traces.npz') as tb:
                for key in ('qpos','qvel','act'):np.testing.assert_array_equal(ta[key][0],tb[key][0])
    report=screen(output,baseline)
    report.update(checkpoint=str(args.checkpoint),checkpoint_sha256=sha(args.checkpoint),
        parent_checkpoint=selected['checkpoint'],baseline_checkpoint_sha256=selected['checkpoint_sha256'],
        baseline_reused=str(baseline),matched_starts_assets_forces_verified=True,retained_unchanged=True,
        scope='Fixed endpoint physical development screen. Legacy gates unchanged; extra aligned diagnostics are separately recorded. No final test or automatic promotion.')
    (args.pilot/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
