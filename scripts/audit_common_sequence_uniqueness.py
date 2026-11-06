"""Count byte-distinct fitting inputs/labels in the completed collection prefix."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from human_fly.sequence_bank import STRATA,digest,write_json

BANK=Path('artifacts/teaching/common-sequences-20261106')
OUT=Path('artifacts/verification/common-bank-uniqueness-20261106')


def main():
    OUT.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    receipt=BANK/'segments/collect1.json';segment=json.loads(receipt.read_text())
    assert segment['runtime_finish']['reason']=='completed' and segment['runtime_finish']['returncode']==0
    count=segment['result']['completed_episodes'];assert count==1367
    expected_rows=segment['result']['admitted_rows'];assert expected_rows==332250
    doses={}
    for n in (16000,160000):
        path=Path(f'artifacts/repertoire/common-students-20261106/data/rows-{n}/report.json')
        report=json.loads(path.read_text());assert report['completed']
        doses[n]=dict(episodes={r['episode'] for r in report['source_episodes']},pairs=set(),inputs=set(),rows=0,sha256=digest(path))
    seen_inputs={};seen_pairs=set();sources={s:Counter() for s in STRATA}
    strata={s:dict(rows=0,new_pairs=0,duplicate_pairs=0,admitted_episodes=0) for s in STRATA}
    conflicting_inputs=set();rows=0;skipped=0;duplicates=[]
    report=dict(completed=False,new_physical_decisions=0,optimizer_updates=0,model_inference_calls=0)
    try:
        for episode in range(count):
            folder=BANK/'episodes'/f'{episode:05d}';metrics=json.loads((folder/'metrics.json').read_text())
            assert metrics['completed'] and metrics['episode']==episode
            if not metrics['admitted']:
                skipped+=1;continue
            path=folder/'sequence.npz';assert digest(path)==metrics['sequence_sha256']
            name=metrics['spec']['stratum'];sources[name][(metrics['spec']['source_seed'],metrics['spec']['source_index'])]+=1
            strata[name]['admitted_episodes']+=1;duplicate_count=0
            with np.load(path) as data:
                assert data['fit_mask'].all() and len(data['raw_x'])==250
                raw=data['raw_x'].astype('<f4');target=data['teacher_group'].astype('<f4')
                assert raw.shape==(250,2304) and target.shape==(250,138)
                assert np.isfinite(raw).all() and np.isfinite(target).all()
                for x,y in zip(raw,target):
                    hx=hashlib.sha256(x.tobytes()).digest();hy=hashlib.sha256(y.tobytes()).digest();pair=hx+hy
                    if hx in seen_inputs and seen_inputs[hx]!=hy:conflicting_inputs.add(hx)
                    seen_inputs.setdefault(hx,hy)
                    if pair in seen_pairs:
                        duplicate_count+=1;strata[name]['duplicate_pairs']+=1
                    else:strata[name]['new_pairs']+=1
                    seen_pairs.add(pair);rows+=1;strata[name]['rows']+=1
                    for item in doses.values():
                        if episode in item['episodes']:
                            item['pairs'].add(pair);item['inputs'].add(hx);item['rows']+=1
            if duplicate_count:duplicates.append(dict(episode=episode,stratum=name,duplicate_pairs=duplicate_count))
        assert rows==expected_rows and sum(s['rows'] for s in strata.values())==rows
        assert sum(s['new_pairs'] for s in strata.values())==len(seen_pairs)
        for n,item in doses.items():assert item['rows']==n
        report.update(completed=True,completed_prefix_episodes=count,admitted_rows=rows,
            excluded_episodes=skipped,distinct_raw_inputs=len(seen_inputs),distinct_input_label_pairs=len(seen_pairs),
            duplicate_pairs=rows-len(seen_pairs),identical_input_multiple_label_hashes=len(conflicting_inputs),
            per_stratum_in_episode_order=strata,
            start_coverage={s:dict(distinct_source_pairs=len(c),repeated_source_pairs=sum(v-1 for v in c.values()),
                                  maximum_repeats=max(c.values())) for s,c in sources.items()},
            data_doses={str(n):dict(rows=item['rows'],distinct_pairs=len(item['pairs']),distinct_inputs=len(item['inputs']),
                duplicate_pairs=item['rows']-len(item['pairs']),data_report_sha256=item['sha256']) for n,item in doses.items()},
            duplicate_episode_counts=duplicates,segment_receipt_sha256=digest(receipt),
            source_sha256={__file__:digest(__file__),'human_fly/sequence_bank.py':digest('human_fly/sequence_bank.py')},
            method='SHA256 of canonical float32 raw2304 input and138 teacher-group output; no normalized/approximate matching.',
            limitation='Byte-distinct rows are not independent trajectories, novel maneuvers or DAgger student states. Different disturbed episodes may share a pre-force prefix. No production data changed.')
    except BaseException as exc:report['error']=repr(exc);raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started;write_json(OUT/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='duplicate_episode_counts'}),flush=True)


if __name__=='__main__':main()
