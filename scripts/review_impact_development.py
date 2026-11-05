"""Review force-cued recovery without rewriting the legacy engineering review."""
import argparse
import json
from pathlib import Path
from human_fly.impact_review import review,calm_identity

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pilot',type=Path,required=True);args=p.parse_args()
root=args.pilot;data=json.loads((root/'expanded-development/comparison.json').read_text())
admission=json.loads((root/'impact-admission.json').read_text());assert admission['admitted']
assert admission['checkpoint_sha256']==data['checkpoint_sha256']
evidence,exact=calm_identity(Path(data['baseline_reused']),root/'expanded-development/candidate',range(110,120))
report={**data,**review(data,exact),'calm_identity':evidence,
    'criteria':'ops/impact-recovery-20261102.md, declared before impact training',
    'scope':'Separate force-cued development review; legacy review preserved, no final tests or automatic promotion.'}
(root/'impact-review.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'gates':report['gates'],'qualified':report['qualified'],'strong_recovery':report['strong_recovery']}),flush=True)
