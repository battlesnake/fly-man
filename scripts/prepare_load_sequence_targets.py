"""Cache only actually recorded solver loads; missing labels remain masked."""
import json
from pathlib import Path
import time
import mujoco
import numpy as np
import hashlib

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

ROOT=Path('artifacts/dynamics/load-sequence-data-20261105')
BODY=Path('artifacts/verification/free-root-20261104/model.mjb')
SPEC=Path('ops/load-sequence-predictor-20261105.md')


def main():
    started=time.monotonic();ROOT.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,new_physical_decisions=0,optimizer_updates=0)
    try:
        source=Path('artifacts/dynamics/sequence-data-20261105');r=json.loads((source/'report.json').read_text())
        assert r['passed'] and r['all_endpoint_labels_exact'] and not (source/'failure.json').exists()
        assert digest(source/'targets.npz')==r['data_sha256']
        for p,h in r['source_sha256'].items():assert digest(p)==h,p
        for p,h in r['source_reports'].items():assert digest(p)==h,p
        meta={**r['prior_metadata'],'sequence_report_sha256':digest(source/'report.json'),'sequence_data_sha256':r['data_sha256'],
              'temporal_targets':10,'architecture':'899-128-128-gru147x128-head9-v1'}
        with np.load(source/'targets.npz') as z:assert z['fit'].shape==(10317,10,9) and z['validation'].shape==(1791,10,9)
        transition=json.loads(Path('artifacts/dynamics/transition-audit-20261105/report.json').read_text());assert digest(BODY)==transition['body_sha256']
        model=mujoco.MjModel.from_binary_path(str(BODY))
        gravity=float(np.linalg.norm(model.opt.gravity));mass=float(model.body_mass.sum());threshold=.1*mass*gravity
        labels=np.full((10317,10,2),np.nan,np.float32);mask=np.zeros_like(labels,dtype=bool)
        original=meta['original_fit_windows'];offset=original;hashes={};sources={};counts={}
        for name in ('intervention-data','direction-data'):
            root=Path(f'artifacts/dynamics/{name}-20261105');r=json.loads((root/'report.json').read_text())
            assert r['completed'] and r['admitted'] and not r['numerical_invalids'];sources[str(root/'report.json')]=digest(root/'report.json')
            for record in r['rows']:
                assert record['seed'] not in (24,25,32)
                p=Path(record['path'])/'traces.npz';assert digest(p)==record['trace_sha256'];hashes[str(p)]=record['trace_sha256']
                with np.load(p) as a:
                    loads=a['foot_load'];times=a['time'];force_time=a['contact_time']
                    assert loads.shape==(10,2) and np.isfinite(loads).all()
                    np.testing.assert_allclose(times[1:]-force_time,.002,rtol=0,atol=1e-9)
                    np.testing.assert_allclose(force_time-times[0],np.arange(1,11)*.02-.002,rtol=0,atol=1e-9)
                    labels[offset]=(loads>=threshold);mask[offset]=True
                offset+=1
            counts[name]=len(r['rows'])
        assert offset==len(labels)==10317 and original==7269
        assert np.isnan(labels[:original]).all() and not mask[:original].any()
        assert np.isfinite(labels[original:]).all() and mask[original:].all()
        np.savez_compressed(ROOT/'labels.npz',labels=labels,mask=mask)
        report.update(passed=True,data_sha256=digest(ROOT/'labels.npz'),prior_metadata=meta,source_reports=sources,trace_hashes=hashes,
            source_sha256={str(p):digest(p) for p in (Path(__file__),SPEC)},body_sha256=digest(BODY),mass_kg=mass,gravity_mps2=gravity,
            threshold_newtons=threshold,missing_original_rows=original,labelled_intervention_rows=offset-original,
            labelled_foot_samples=int(mask.sum()),loaded_fraction=float(labels[mask].mean()),rows_by_source=counts,
            load_horizons_seconds=(np.arange(1,11)*.02-.002).tolist(),physical_horizons_seconds=(np.arange(1,11)*.02).tolist(),
            all_timestamps_verified=True,elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(ROOT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:
        (ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='trace_hashes'}),flush=True)


if __name__=='__main__':main()
