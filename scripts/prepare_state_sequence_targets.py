"""Cache new fitting-state traces only; no repeated collection or old targets."""
import json
from pathlib import Path
import time
import numpy as np
from human_fly.short_predictor import digest
from scripts.prepare_sequence_targets import targets

ROOT=Path('artifacts/dynamics/state-sequence-data-20261105')
COLLECTION=Path('artifacts/dynamics/state-data-20261105')
SPEC=Path('ops/state-sequence-predictor-20261105.md')


def main():
    ROOT.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,new_physical_decisions=0,optimizer_updates=0)
    try:
        r=json.loads((COLLECTION/'report.json').read_text())
        assert r['completed'] and r['admitted'] and r['numerical_invalids']==r['physical_falls']==0
        assert r['examples']==1536 and r['starts']==256 and r['physical_decisions']==15360
        assert not (COLLECTION/'failure.json').exists()
        assert digest('scripts/collect_predictor_states.py')==r['source_sha256'] and digest(SPEC)==r['spec_sha256']
        for name,key in [('data.npz','data_sha256'),('plan.json','plan_sha256'),('proposals.npz','proposals_sha256')]:assert digest(COLLECTION/name)==r[key]
        old=Path('artifacts/dynamics/load-sequence-data-20261105/report.json');oldr=json.loads(old.read_text());assert oldr['passed']
        threshold=oldr['threshold_newtons'];physical=[];load=[];hashes={}
        with np.load(COLLECTION/'data.npz') as z:raw={k:z[k].copy() for k in z.files}
        for i,row in enumerate(r['rows']):
            assert row['seed']==raw['seed'][i] and row['seed'] not in (24,25,32)
            path=Path(row['path'])/'traces.npz';assert digest(path)==row['trace_sha256'];hashes[str(path)]=row['trace_sha256']
            with np.load(path) as a:
                y=targets(a['heel'],a['qvel']);np.testing.assert_array_equal(y[-1],raw['y'][i]);physical.append(y)
                np.testing.assert_allclose(a['time'][1:]-a['contact_time'],.002,rtol=0,atol=1e-9)
                np.testing.assert_allclose(a['contact_time']-a['time'][0],np.arange(1,11)*.02-.002,rtol=0,atol=1e-9)
                assert a['foot_load'].shape==(10,2) and np.isfinite(a['foot_load']).all()
                load.append((a['foot_load']>=threshold).astype(np.float32))
        assert len(physical)==1536 and raw['x'].shape==(1536,2369)
        np.savez_compressed(ROOT/'targets.npz',x=raw['x'],y=np.asarray(physical),load=np.asarray(load),seed=raw['seed'])
        report.update(passed=True,data_sha256=digest(ROOT/'targets.npz'),new_rows=1536,threshold_newtons=threshold,
            collection_report_sha256=digest(COLLECTION/'report.json'),trace_hashes=hashes,endpoint_labels_exact=True,
            all_load_timestamps_verified=True,source_reports={str(COLLECTION/'report.json'):digest(COLLECTION/'report.json'),str(old):digest(old)},
            source_sha256={p:digest(p) for p in (str(Path(__file__).relative_to(Path.cwd())),str(SPEC),'scripts/collect_predictor_states.py')},
            elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(ROOT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:
        (ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='trace_hashes'}),flush=True)


if __name__=='__main__':main()
