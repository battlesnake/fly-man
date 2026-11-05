"""Align explicit balance observations to already qualified teaching rows."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import mujoco
import numpy as np
from human_fly.free_balance_features import BalanceFeatures,NAMES,VERSION

ROOT=Path('artifacts/verification/free-balance-archive-20261105')
BODY=Path('artifacts/verification/free-root-20261104/model.mjb')


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ROOT.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,new_physical_decisions=0,new_actor_calls=0,new_teacher_calls=0,optimizer_updates=0,
        version=VERSION,features=list(NAMES),sources=[],invariance_checks=0,
        source_sha256={p:digest(p) for p in (__file__,'human_fly/free_balance_features.py','human_fly/steps.py')})
    try:
        assert digest(BODY)=='66068bdc0ef98c2cd774b307ff3c124c78d40ca18b16b5597c5223b568fcb106'
        m=mujoco.MjModel.from_binary_path(str(BODY));d=mujoco.MjData(m);sensor=BalanceFeatures(m)
        assert m.joint('pelvis_free').qposadr[0]==0
        spec=mujoco.mjtState.mjSTATE_INTEGRATION
        def state():
            result=np.empty(mujoco.mj_stateSize(m,spec));mujoco.mj_getState(m,d,result,spec);return result
        old_result=json.loads(Path('artifacts/repertoire/student-coverage-fit-20261105/training-resume-1/result.json').read_text())
        provenance={r['path']:r['sha256'] for r in old_result['teacher_provenance']}
        groups=[('original',Path('artifacts/repertoire/feedback-distillation-20261105'),'teacher-bank.json','cases',4800),
                ('noisy',Path('artifacts/verification/noisy-teacher-control-20261105'),'report.json','branches',4800),
                ('student',Path('artifacts/teaching/current-student-coverage-20261105'),'report.json','branches',6400)]
        saved={};statistics=[]
        for name,folder,filename,field,expected in groups:
            source=json.loads((folder/filename).read_text());assert source['completed'] and source['admission_passed']
            assert not (folder/'failure.json').exists()
            admitted=None
            if name!='original':
                assert json.loads((folder/'pipeline-complete.json').read_text())['completed']
                assert digest(folder/'admitted.npz')==source['data_sha256']
                with np.load(folder/'admitted.npz') as a:admitted=(a['x'].copy(),a['y'].copy())
            values=[];offset=0
            for number,case in enumerate(source[field]):
                assert case.get('admitted',case.get('passed')) and case['first_failure_time'] is None
                path=Path(case['path'])/'traces.npz';checksum=digest(path)
                if name=='original':assert checksum==provenance[str(path)]
                elif name=='student':assert checksum==case['trace_sha256'] and offset==case['admitted_row_start']
                else:assert checksum==case['labels_sha256']
                with np.load(path) as a:trace={k:a[k].copy() for k in ('x','y','integration_state','qpos','qvel','act','tail_held')}
                rows=len(trace['x']);assert len(trace['y'])==rows and len(trace['integration_state'])==rows+1
                assert not trace['tail_held'].any() and trace['x'].shape[1]==2304 and trace['y'].shape[1]==700
                if admitted is not None:
                    np.testing.assert_array_equal(trace['x'],admitted[0][offset:offset+rows])
                    np.testing.assert_array_equal(trace['y'],admitted[1][offset:offset+rows])
                for i in range(rows):
                    mujoco.mj_setState(m,d,trace['integration_state'][i],spec)
                    for key in ('qpos','qvel','act'):np.testing.assert_array_equal(getattr(d,key),trace[key][i])
                    raw=sensor.sample(d);values.append(raw)
                    if number<4 and i==0:
                        np.testing.assert_array_equal(state(),trace['integration_state'][i])
                        np.testing.assert_array_equal(sensor.sample(d),raw)
                        d.qpos[:2]+=[3.,-2.];d.time+=1234.;d.xfrc_applied[:]=17.
                        np.testing.assert_allclose(sensor.sample(d),raw,rtol=0,atol=1e-6)
                        report['invariance_checks']+=1
                report['sources'].append(dict(group=name,path=str(path),sha256=checksum,rows=rows,row_start=offset))
                offset+=rows
            assert offset==expected
            raw=np.asarray(values,dtype=np.float32);assert raw.shape==(expected,16) and np.isfinite(raw).all()
            saved[name]=raw;statistics.append((raw.astype(np.float64).mean(axis=0),raw.astype(np.float64).var(axis=0)))
            report[name+'_report_sha256']=digest(folder/filename)
            print(json.dumps(dict(group=name,rows=offset)),flush=True)
        weights=(.5,.25,.25);mean=sum(w*s[0] for w,s in zip(weights,statistics))
        var=sum(w*(s[1]+(s[0]-mean)**2) for w,s in zip(weights,statistics));std=np.maximum(np.sqrt(var),.01)
        np.savez_compressed(ROOT/'features.npz',**saved,mean=mean.astype(np.float32),std=std.astype(np.float32),names=np.asarray(NAMES))
        assert report['invariance_checks']==12
        report.update(passed=True,total_rows=16000,body_sha256=digest(BODY),archive_sha256=digest(ROOT/'features.npz'),
            created_at=datetime.now(ZoneInfo('Europe/Tallinn')).isoformat(),elapsed_seconds=time.monotonic()-started,
            normalization=dict(weights=list(weights),std_floor=.01,clip=10,mean=mean.tolist(),std=std.tolist()),
            fraction_outside_clip={name:float(np.mean(np.abs((raw-mean)/std)>10)) for name,raw in saved.items()},
            scope='Qualified teaching states only; current-state feature archive, not an online actor or learning qualification.')
        for path,h in report['source_sha256'].items():assert digest(path)==h
    except BaseException as exc:
        report['error']=repr(exc);(ROOT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
