"""Finish the same bounded CEM search from recorded proposals, without reselection."""
import argparse
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from human_fly.local_plan import BoundedCEM
from human_fly.stage0 import sha256
from scripts.local_recovery_search import SearchBatch,inputs


def read_ledger(root):
    ledger={};incomplete=[]
    for path in sorted(root.glob('candidates*.jsonl')):
        lines=path.read_text().splitlines()
        for line_number,line in enumerate(lines):
            try:row=json.loads(line)
            except json.JSONDecodeError:
                if line_number!=len(lines)-1:raise
                incomplete.append({'path':str(path),'line':line_number+1,'text':line});continue
            key=(row['case'],row['generation'],row['index'])
            if key in ledger:raise ValueError(f'Duplicate recorded proposal {key}')
            ledger[key]=row
    return ledger,incomplete


def reconstruct(root,manifest,ledger):
    """Audit all cached plans, complete generations and explicit control scores."""
    complete=0
    for case,(seed,sign) in enumerate(manifest['cases']):
        cem=BoundedCEM(271103+case);control=None
        for generation in range(4):
            plans=cem.propose();rows=[]
            for index,plan in enumerate(plans):
                row=ledger.get((case,generation,index))
                if row is None:continue
                assert row['seed']==seed and row['sign']==sign
                np.testing.assert_array_equal(plan,np.asarray(row['plan']))
                rows.append(row)
            if len(rows)!=24:break
            scores=[ledger[case,generation,index]['score'] for index in range(24)]
            if control is None:control=scores[0]
            assert control==scores[0]
            cem.update(plans,scores)
            path=root/f'case-{case}-generation-{generation}.json'
            if path.exists():assert json.loads(path.read_text())==cem.state()
            complete+=1
    return complete


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--audit-only',action='store_true',help='Reconstruct completed search math without physics or changing artifacts')
    args=p.parse_args();root=args.root;manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['cases']==[[761,-1],[761,1],[762,-1],[762,1]] and manifest['generations']==4 and manifest['proposals']==24
    for path in (Path('scripts/local_recovery_search.py'),Path('human_fly/local_plan.py'),Path(manifest['spec'])):
        assert sha256(path)==sha256(root/'source'/path.name),'Search semantics changed'
    ledger,incomplete=read_ledger(root);complete=reconstruct(root,manifest,ledger)
    if args.audit_only:
        print(json.dumps({'recorded_proposals':len(ledger),'complete_generations_reconstructed_exactly':complete,'incomplete_tail_lines':len(incomplete),'physics_repeated':False}),flush=True);return
    if (root/'report.json').exists():raise ValueError('Search already completed; do not repeat it')
    torch.set_num_threads(2);started=time.monotonic();student,basis,pin=inputs()
    assert pin['checkpoint_sha256']==manifest['checkpoint']['checkpoint_sha256']
    before={k:v.clone() for k,v in student.policy.state_dict().items()}
    segment=1
    while (root/f'candidates-resume-{segment}.jsonl').exists():segment+=1
    (root/f'resume-{segment}-prerequisites.json').write_text(json.dumps({'recorded_proposals':len(ledger),
        'complete_generations_reconstructed_exactly':complete,'incomplete_tail_lines_preserved':incomplete,
        'scope':'Same fixed search; interrupted unrecorded proposal work may need repeating.'},indent=2)+'\n')
    shutil.copy2(__file__,root/f'resume-{segment}-source.py')
    batch=SearchBatch(student,basis,root/f'faults-resume-{segment}');results=[];new_decisions=0
    try:
        with (root/f'candidates-resume-{segment}.jsonl').open('x') as log:
            for case,(seed,sign) in enumerate(manifest['cases']):
                cem=BoundedCEM(271103+case);case_rows=[]
                for generation in range(4):
                    plans=cem.propose()
                    for begin in range(0,24,4):
                        missing=[i for i in range(begin,begin+4) if (case,generation,i) not in ledger]
                        if missing:
                            rows=batch.evaluate(plans[missing],seed,sign)
                            for index,row in zip(missing,rows):
                                new_decisions+=row['steps'];row.update(case=case,generation=generation,index=index,plan=plans[index].tolist())
                                ledger[case,generation,index]=row;log.write(json.dumps(row)+'\n')
                            log.flush()
                    rows=[ledger[case,generation,index] for index in range(24)]
                    case_rows.extend(rows);scores=[r['score'] for r in rows]
                    assert scores[0]==case_rows[0]['score'];cem.update(plans,scores)
                    path=root/f'case-{case}-generation-{generation}.json'
                    if path.exists():assert json.loads(path.read_text())==cem.state()
                    else:path.write_text(json.dumps(cem.state(),indent=2)+'\n')
                    print(json.dumps({'case':case,'generation':generation,'best_score':cem.best_score,
                        'new_recorded_attempted_decisions':new_decisions,'elapsed_seconds_this_segment':time.monotonic()-started}),flush=True)
                result={'case':case,'seed':seed,'sign':sign,'best':max(case_rows,key=lambda r:r['score']),'unchanged':case_rows[0]}
                path=root/f'case-{case}-result.json'
                if path.exists():assert json.loads(path.read_text())==result
                else:path.write_text(json.dumps(result,indent=2)+'\n')
                results.append(result)
    finally:batch.close()
    assert len(ledger)==384 and all(torch.equal(v,before[k]) for k,v in student.policy.state_dict().items())
    attempted=sum(r['steps'] for r in ledger.values());invalid=sum(r['invalid'] is not None for r in ledger.values())
    report={'completed':True,'results':results,'recorded_attempted_decisions':attempted,'recorded_valid_physical_decisions':attempted-invalid,
        'invalid_proposals':invalid,'frozen_weights_exact':True,'elapsed_seconds_this_segment':time.monotonic()-started,
        'completed_in_continuation':segment,'scope':manifest['scope']+' Independent recording/replay qualification still required. Interrupted unrecorded work is excluded from these counters.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
