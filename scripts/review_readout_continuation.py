"""Require an RL gain beyond the qualified supervised initializer's own gain."""
import argparse
import json
from pathlib import Path
from human_fly.candidate_comparison import compare_candidates
from human_fly.impact_review import calm_identity,review
from human_fly.stage0 import sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path,required=True);args=parser.parse_args()
    pinned=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    assert sha256(Path(pinned['checkpoint']))==pinned['checkpoint_sha256']
    initial_root=Path(pinned['decision_evidence']).parent
    paths=[initial_root/'review.json',args.pilot/'review.json']
    initial,candidate=[json.loads(p.read_text()) for p in paths]
    assert initial['checkpoint_sha256']==pinned['checkpoint_sha256']
    assert sha256(Path(candidate['checkpoint']))==candidate['checkpoint_sha256']
    assert candidate['development_seeds']==list(range(110,120))
    configs=[json.loads((root/'expanded-development/scenarios.json').read_text()) for root in (initial_root,args.pilot)]
    assert configs[0]==configs[1]
    comparison=compare_candidates(initial,candidate)
    identity,exact=calm_identity(initial_root/'expanded-development/candidate',
        args.pilot/'expanded-development/candidate',candidate['development_seeds'])
    result={**comparison,**review(comparison,exact),'calm_identity':identity,
        'source_comparisons':{str(p):sha256(p) for p in paths},
        'initializer_checkpoint':pinned['checkpoint'],'checkpoint':candidate['checkpoint'],
        'scope':'Native development relative to the supervised initializer. All original-baseline results remain unchanged. No final test or automatic promotion.'}
    output=args.pilot/'initializer-review.json'
    assert not output.exists();output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('qualified','gates','strong_recovery')}),flush=True)


if __name__=='__main__':main()
