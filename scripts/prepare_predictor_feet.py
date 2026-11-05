"""Derive and qualify cached current-foot features without new physics."""
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from human_fly.short_predictor import DATA,dataset,digest
from human_fly.intervention_predictor import COLLECTION
from human_fly.predictor_feet import PredictorFeet,BODY,FEATURE_VERSION

ROOT=Path('artifacts/dynamics/foot-features-20261105')


def main():
    torch.set_num_threads(1);ROOT.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,new_physical_decisions=0,optimizer_updates=0)
    try:
        rows,_,meta=dataset();source=json.loads((DATA/'report.json').read_text())
        collection=json.loads((COLLECTION/'report.json').read_text())
        assert collection['completed'] and collection['admitted']
        assert digest(COLLECTION/'data.npz')==collection['data_sha256']
        sampler=PredictorFeet();m=sampler.model;d=sampler.data
        extras={s:np.empty((len(rows[s]['x']),28),np.float32) for s in rows}
        jacobian_error=[];translation_error=[];sign_error=[];checks=0
        for episode,e in enumerate(source['episodes']):
            assert digest(e['archive'])==e['archive_sha256']
            with np.load(e['archive']) as z:
                qpos=z['qpos'].copy();qvel=z['qvel'].copy();heels=z['heel_positions'].copy()
            split=e['split'];indices=np.flatnonzero(rows[split]['episode']==episode)
            for index in indices:
                j=int(rows[split]['index'][index]);extra=sampler(qpos[j],qvel[j]);extras[split][index]=extra
                np.testing.assert_allclose(d.xpos[[b[0] for b in sampler.bodies]],heels[j],rtol=0,atol=1e-9)
            # Each episode has one independent finite-difference velocity check.
            j=int(rows[split]['index'][indices[len(indices)//2]])
            original=sampler(qpos[j],qvel[j]).copy()
            shifted=qpos[j].copy();shifted[:2]+=[3.,-2.]
            translated=sampler(shifted,qvel[j]);translation_error.append(float(np.max(abs(original-translated))))
            np.testing.assert_allclose(original,translated,rtol=0,atol=1e-6)
            signed=qpos[j].copy();signed[3:7]*=-1
            sign_error.append(float(np.max(abs(original-sampler(signed,qvel[j])))))
            np.testing.assert_allclose(original,sampler(signed,qvel[j]),rtol=0,atol=1e-6)
            positions=[]
            for sign in (-1,1):
                q=qpos[j].copy();mujoco.mj_integratePos(m,q,qvel[j],sign*1e-6)
                sampler(q,qvel[j]);positions.append(d.xpos[np.asarray(sampler.bodies).ravel()].copy())
            finite=(positions[1]-positions[0])/2e-6
            analytical=np.r_[original[6:12],original[20:26]].reshape(4,3)
            jacobian_error.append(float(np.max(abs(finite-analytical))))
            np.testing.assert_allclose(finite,analytical,rtol=1e-5,atol=2e-6);checks+=1
        new=[];trace_hashes={}
        for row in collection['rows']:
            path=Path(row['path'])/'traces.npz';assert digest(path)==row['trace_sha256']
            trace_hashes[str(path)]=row['trace_sha256']
            with np.load(path) as z:new.append(sampler(z['qpos'][0],z['qvel'][0]))
        extra_new=np.asarray(new);assert extra_new.shape==(762,28)
        arrays=dict(fit=np.concatenate([extras['fit'],extra_new]),validation=extras['validation'])
        assert arrays['fit'].shape==(8031,28) and arrays['validation'].shape==(1791,28)
        np.savez_compressed(ROOT/'features.npz',**arrays)
        report.update(passed=True,feature_version=FEATURE_VERSION,data_sha256=digest(ROOT/'features.npz'),
            source_report_sha256=digest(DATA/'report.json'),collection_report_sha256=digest(COLLECTION/'report.json'),
            collection_data_sha256=collection['data_sha256'],body_sha256=digest(BODY),
            source_sha256={p:digest(p) for p in ('scripts/prepare_predictor_feet.py','human_fly/predictor_feet.py','human_fly/foot_feedback.py','human_fly/steps.py','ops/foot-predictor-20261105.md')},
            rows={k:len(v) for k,v in arrays.items()},training_seeds=meta['fit_seeds'],validation_seeds=meta['validation_seeds'],
            geometry_and_jacobian_checks=checks,maximum_velocity_difference_mps=max(jacobian_error),
            maximum_translation_difference=max(translation_error),maximum_quaternion_sign_difference=max(sign_error),
            trace_sha256=trace_hashes,elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(ROOT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:
        (ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='trace_sha256'}),flush=True)


if __name__=='__main__':main()
