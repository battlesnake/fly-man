"""Physically review only a completed declared learning endpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,default=Path('artifacts/recovery/vector-preserved-20261102'))
    p.add_argument('--training',type=Path);p.add_argument('--steps',type=int,default=65536)
    p.add_argument('--impact',action='store_true',help='Also apply the separately predeclared strong-recovery admission/review')
    args=p.parse_args();root=args.pilot;training=args.training or root/'training'
    result=json.loads((training/'result.json').read_text())
    assert result['completed_endpoint'] and result['steps']==args.steps
    assert result['checkpoint_reload_actions_exact'] and (result.get('frozen_parameters_exact') or result['old_non_decoder_weights_exact'])
    checkpoint=Path(result['checkpoint'])
    with checkpoint.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==result['checkpoint_sha256']
    selected=json.loads(Path('configs/retained-controller.json').read_text())
    manifest=json.loads((training/'manifest.json').read_text())
    assert manifest['parent']['checkpoint_sha256']==selected['checkpoint_sha256']
    if args.impact:
        from human_fly.sensory import uses_impact_cue
        assert uses_impact_cue(manifest['configuration']['actor_balance_version'])
    shutil.copy2(__file__,root/Path(__file__).name)
    def run(name,command):
        print(name,flush=True)
        with (root/f'{name}.log').open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    run('regression',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'])
    run('endpoint-drift',[sys.executable,'-B','-m','scripts.audit_behavior_drift',selected['checkpoint'],
        selected['behavior_anchor']['path'],str(checkpoint),str(root/'endpoint-drift.json')])
    run('physical-screen',[sys.executable,'-u','-B','-m','scripts.screen_retained_candidate',
        '--checkpoint',str(checkpoint),'--pilot',str(root)])
    report=json.loads((root/'report.json').read_text())
    admitted=report['screening_passed']
    if args.impact:
        from human_fly.impact_review import admission,calm_identity
        evidence,exact=calm_identity(Path(report['baseline_reused']),root/'development',range(100,106))
        decision={**admission(report,exact),'checkpoint_sha256':report['checkpoint_sha256'],
            'baseline_checkpoint_sha256':report['baseline_checkpoint_sha256'],'calm_identity':evidence,
            'scope':'Separate force-cued admission declared before learning; legacy screen remains unchanged.'}
        (root/'impact-admission.json').write_text(json.dumps(decision,indent=2)+'\n');admitted=decision['admitted']
    if admitted:
        run('expanded-development',[sys.executable,'-u','-B','-m','scripts.expand_retained_development','--pilot',str(root),
            *(['--impact-admission'] if args.impact else [])])
        run('expanded-review',[sys.executable,'-u','-B','-m','scripts.review_retained_development',
            '--pilot',str(root),'--label',root.name])
        if args.impact:run('impact-review',[sys.executable,'-u','-B','-m','scripts.review_impact_development','--pilot',str(root)])
    print(json.dumps({'screening_passed':report['screening_passed'],'expanded_review_exists':(root/'review.json').exists(),
        'scope':'Fixed endpoint review; no final tests or automatic promotion.'}),flush=True)


if __name__=='__main__':main()
