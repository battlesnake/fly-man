"""Review one completed native stability endpoint without exact-action gates."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from human_fly.stage0 import sha256
from human_fly.development_screen import screen
from human_fly.stability_review import admission,review
from human_fly.candidate_comparison import compare_candidates


def defer_endurance(decision,slug):
    """A short-horizon pass cannot qualify a prospectively longer-horizon pilot."""
    decision=dict(decision)
    if slug in ('prefix-stability-20261103','prefix-long-credit-20261103','prefix-wide-batch-20261104','prefix-coordinate-20261104','prefix-coordinate-temporal-20261104') and decision['qualified']:
        decision.update(provisional_16s_and_nearby_passed=True,endurance_gate_pending=True,qualified=False,
            reason='Shared physical gates passed; declared 30-second endurance review is still required.')
    return decision


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training',type=Path,required=True)
    p.add_argument('--slug',default='native-stability-20261103');p.add_argument('--label',default='Native stability correction')
    p.add_argument('--expected-steps',type=int,choices=(4096,262144),default=262144)
    args=p.parse_args();root=args.training.parent
    if not args.slug or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in args.slug):p.error('Invalid artifact slug')
    review_path='artifacts/native-stability-review-20261103/index.html' if args.slug=='native-stability-20261103' else f'artifacts/{args.slug}-review/index.html'
    result=json.loads((args.training/'result.json').read_text())
    assert result['completed_endpoint'] and result['steps']==args.expected_steps
    if args.expected_steps==4096:
        assert result['algorithm']=='supervised_planned_stability_readout'
        assert root==Path('artifacts/recovery/planner-stability-supervised-20261103')
    assert result['frozen_parameters_exact'] and result['checkpoint_reload_actions_exact']
    checkpoint=Path(result['checkpoint']);assert sha256(checkpoint)==result['checkpoint_sha256']
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    assert sha256(Path(pin['checkpoint']))==pin['checkpoint_sha256']
    initializer=Path(pin['decision_evidence']).parent
    def run(name,command):
        print(name,flush=True)
        with (root/(name+'.log')).open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    if args.expected_steps==4096:run('teaching-fit-plot',[sys.executable,'-B','-m','scripts.plot_planner_fit',str(root)])
    else:
        run('training-diagnostics',[sys.executable,'-B','-m','scripts.plot_stability_training',str(root)])
        run('training-exposure',[sys.executable,'-B','-m','scripts.analyze_training_exposure',str(root)])
    run('physical-screen',[sys.executable,'-u','-B','-m','scripts.screen_retained_candidate',
        '--checkpoint',str(checkpoint),'--pilot',str(root)])
    legacy=json.loads((root/'report.json').read_text())
    relative=screen(root/'development',initializer/'development')
    # Both were verified against the exact same retained baseline, and their
    # matching scenario manifests are checked again before reusing evidence.
    for scenario in ('calm','sequence-0.1'):
        a,b=[json.loads((folder/'development'/scenario/'manifest.json').read_text()) for folder in (initializer,root)]
        assert a['checkpoint_sha256']==pin['checkpoint_sha256'] and b['checkpoint_sha256']==result['checkpoint_sha256']
        for key in ('msgym_commit','body_commit','files','versions','config','disturbances','seeds'):assert a[key]==b[key],key
    decision={**admission(relative),'checkpoint_sha256':result['checkpoint_sha256'],
        'initializer_checkpoint_sha256':pin['checkpoint_sha256'],
        'baseline_checkpoint_sha256':legacy['baseline_checkpoint_sha256'],
        'legacy_screening_passed':legacy['screening_passed']}
    (root/'stability-admission.json').write_text(json.dumps(decision,indent=2)+'\n')
    if decision['admitted']:
        run('expanded-development',[sys.executable,'-u','-B','-m','scripts.expand_retained_development',
            '--pilot',str(root),'--stability-admission'])
        run('legacy-expanded-review',[sys.executable,'-u','-B','-m','scripts.review_retained_development',
            '--pilot',str(root),'--label',args.label])
        old=json.loads((initializer/'review.json').read_text());new=json.loads((root/'review.json').read_text())
        assert old['checkpoint_sha256']==pin['checkpoint_sha256']
        comparison=compare_candidates(old,new);decision=review(comparison)
        decision.update(initializer_checkpoint=pin['checkpoint'],checkpoint=str(checkpoint))
        # A provisional development pass is not a completed overall qualification.
        decision['expanded_physical_passed']=decision.pop('qualified');decision['qualified']=False
        if decision['expanded_physical_passed']:
            run('nearby-state-diagnostic',[sys.executable,'-u','-B','-m','scripts.check_stability_neighborhood',
                '--checkpoint',str(checkpoint),'--output',str(root/'nearby-states')])
            nearby=json.loads((root/'nearby-states/report.json').read_text())
            decision['nearby_state_diagnostic_pending']=False
            decision['nearby_state_gate']=nearby['passed'];decision['qualified']=nearby['passed']
    else:
        decision={'qualified':False,'available':False,'checkpoint_sha256':result['checkpoint_sha256'],
            'reason':'The declared initial physical stability gate failed; no expanded gain is claimed.'}
    decision=defer_endurance(decision,args.slug)
    (root/'initializer-review.json').write_text(json.dumps(decision,indent=2)+'\n')
    run('viewer-build',['npm','run','build','--prefix','web/viewer'])
    run('selected-replays',[sys.executable,'-u','-B','-m','scripts.build_recovery_review',
        '--pilots',str(root),str(initializer),'--labels',args.label,'Qualified supervised readout',
        '--candidate-first','--initializer-review',str(root/'initializer-review.json'),
        '--output',f'artifacts/three-viewer-{args.slug}','--review',review_path])
    (root/'pipeline-complete.json').write_text(json.dumps({'completed':True,'qualified':decision['qualified'],
        'endurance_gate_pending':decision.get('endurance_gate_pending',False),
        'scope':'Declared endpoint physical review; no final tests or automatic promotion.'},indent=2)+'\n')
    print(json.dumps(decision),flush=True)


if __name__=='__main__':main()
