"""Saved-trace temporal targets with exact old-endpoint identity; no physics."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from human_fly.short_predictor import DATA,dataset as original_dataset,digest
from human_fly.direction_predictor import dataset as direction_dataset

ROOT=Path('artifacts/dynamics/sequence-data-20261105')


def targets(heel,qvel,index=0):
    return np.c_[(heel[index+1:index+11]-heel[index]).reshape(10,6),qvel[index+1:index+11,:3]-qvel[index,:3]].astype(np.float32)


def main():
    torch.set_num_threads(1);ROOT.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,new_physical_decisions=0,optimizer_updates=0)
    try:
        original,_,meta=original_dataset();source=json.loads((DATA/'report.json').read_text())
        result={s:np.empty((len(original[s]['x']),10,9),np.float32) for s in original};hashes={}
        for episode,e in enumerate(source['episodes']):
            assert digest(e['archive'])==e['archive_sha256'];hashes[e['archive']]=e['archive_sha256']
            with np.load(e['archive']) as a:
                for i in np.flatnonzero(original[e['split']]['episode']==episode):
                    index=int(original[e['split']]['index'][i]);result[e['split']][i]=targets(a['heel_positions'],a['qvel'],index)
        for split in result:np.testing.assert_array_equal(result[split][:,-1],original[split]['raw_y'])
        del original
        extra=[];reports={}
        for name in ('intervention-data','direction-data'):
            root=Path(f'artifacts/dynamics/{name}-20261105');r=json.loads((root/'report.json').read_text())
            assert r['completed'] and r['admitted'] and r['numerical_invalids']==0
            reports[str(root/'report.json')]=digest(root/'report.json')
            for row in r['rows']:
                p=Path(row['path'])/'traces.npz';assert digest(p)==row['trace_sha256'];hashes[str(p)]=row['trace_sha256']
                with np.load(p) as a:extra.append(targets(a['heel'],a['qvel']))
        result['fit']=np.concatenate([result['fit'],np.asarray(extra)])
        previous,_,metadata=direction_dataset()
        for split in result:
            np.testing.assert_array_equal(result[split][:,-1],previous[split]['raw_y'])
            assert np.isfinite(result[split]).all()
        assert result['fit'].shape==(10317,10,9) and result['validation'].shape==(1791,10,9)
        np.savez_compressed(ROOT/'targets.npz',**result)
        report.update(passed=True,data_sha256=digest(ROOT/'targets.npz'),source_report_sha256=digest(DATA/'report.json'),
            prior_metadata=metadata,source_reports=reports,trace_hashes=hashes,all_endpoint_labels_exact=True,
            rows={s:len(v) for s,v in result.items()},physical_horizons_seconds=[.02*k for k in range(1,11)],
            source_sha256={p:digest(p) for p in ('scripts/prepare_sequence_targets.py','ops/sequence-predictor-20261105.md')},elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(ROOT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:
        (ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='trace_hashes'}),flush=True)


if __name__=='__main__':main()
