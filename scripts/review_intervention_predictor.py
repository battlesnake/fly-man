"""Re-predict saved validation outcomes; no repeated native physics or controller."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.stats import spearmanr
import torch

from human_fly.intervention_predictor import ROOT,InterventionPredictor,dataset
from human_fly.short_predictor import TARGET,feature,digest
from human_fly.runtime import ZONE
from scripts.train_intervention_predictor import qualification,verify_runtime

NATIVE=Path('artifacts/dynamics/short-predictor-native-20261105')


def accuracy(predicted,actual,strata,baseline=None):
    assert predicted.shape==actual.shape and predicted.shape[-1]==9
    assert np.isfinite(predicted).all() and np.isfinite(actual).all()
    d=predicted-actual;heel=np.linalg.norm(d[...,:6].reshape(*d.shape[:-1],2,3),axis=-1).mean(-1);velocity=np.linalg.norm(d[...,6:],axis=-1)
    result={};passed=True
    for name in sorted(set(strata.tolist())):
        mask=strata==name;h=heel[mask].ravel();v=velocity[mask].ravel();med=np.array([np.median(h),np.median(v)]);p90=np.array([np.quantile(h,.9),np.quantile(v,.9)])
        ok=bool(np.all(med<=[.02,.2]) and np.all(p90<=[.06,.5]))
        row=dict(count=len(h),median_heel_m=float(med[0]),p90_heel_m=float(p90[0]),median_velocity_mps=float(med[1]),p90_velocity_mps=float(p90[1]))
        if baseline is not None:
            b=baseline[mask]-actual[mask];bm=np.array([np.median(np.linalg.norm(b[:,:6].reshape(-1,2,3),axis=-1).mean(-1)),np.median(np.linalg.norm(b[:,6:],axis=-1))])
            ok=ok and bool(np.all(med<=.8*bm));row['baseline_median']=bm.tolist()
        row['passed']=ok;result[name]=row;passed=passed and ok
    return passed,result,heel,velocity


def native_metrics(predicted,actual,initial,strata,falls):
    ok,stats,heel,velocity=accuracy(predicted,actual,strata)
    scale=np.array([.02]*6+[.2]*3);pe=(predicted[:,1:]-predicted[:,:1])/scale;ae=(actual[:,1:]-actual[:,:1])/scale
    strength=np.linalg.norm(ae,axis=2);ratio=np.linalg.norm(pe-ae,axis=2)/np.maximum(strength,1e-8)
    pred_j=np.sum((initial[:,None,:]+predicted[:,:,6:]-[1,0,0])**2,axis=2);actual_j=np.sum((initial[:,None,:]+actual[:,:,6:]-[1,0,0])**2,axis=2)
    pg=(pred_j[:,:1]-pred_j[:,1:]).ravel();ag=(actual_j[:,:1]-actual_j[:,1:]).ravel()
    rho=float(spearmanr(pg,ag).statistic);assert np.isfinite(rho)
    mask=pg>1e-4;count=int(mask.sum());confirmed=int(np.sum(ag[mask]>1e-4));fraction=confirmed/count if count else 0.
    passed=bool(ok and falls==0 and np.median(ratio)<=.8 and rho>=.6 and count>=10 and fraction>=.7)
    return dict(completed=True,passed=passed,accuracy_passed=ok,strata=stats,physical_falls=falls,numerical_invalids=0,
        effect_error_ratio_median=float(np.median(ratio)),effect_error_ratio_p90=float(np.quantile(ratio,.9)),tiny_effect_count=int(np.sum(strength<1e-3)),
        effect_strength_median=float(np.median(strength)),improvement_spearman=rho,predicted_improvers=count,confirmed_improvers=confirmed,confirmed_fraction=fraction),dict(
        prediction=predicted,actual=actual,predicted_gain=pg,actual_gain=ag,effect_error_ratio=ratio,effect_strength=strength,heel_error=heel,velocity_error=velocity,stratum=strata)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    qualified=qualification();r=json.loads((a.training/'result.json').read_text())
    assert r['completed_endpoint'] and r['stop_reason']=='complete' and r['iterations']==TARGET and not (a.training/'failure.json').exists()
    verify_runtime(r,a.training);assert digest(r['checkpoint'])==r['checkpoint_sha256']
    saved=torch.load(r['checkpoint'],map_location='cpu',weights_only=True);assert saved['production'] and saved['qualification_sha256']==qualified
    rows,norms,metadata=dataset();learner=InterventionPredictor(rows,norms,metadata);learner.restore(saved)
    out=ROOT/'review';out.mkdir(exist_ok=False);report=dict(completed=False,new_physical_decisions=0,actor_updates=0)
    try:
        def predict(x):
            members=[]
            with torch.inference_mode():
                for model in learner.models:
                    predictions=[model(torch.from_numpy(x[i:i+128])).numpy() for i in range(0,len(x),128)]
                    members.append(np.concatenate(predictions)*norms['y_std']+norms['y_mean'])
            result=np.asarray(members);assert np.isfinite(result).all();return result
        v=rows['validation'];members=predict(v['x']);prediction=members.mean(0)
        passed,stats,heel,velocity=accuracy(prediction,v['raw_y'],v['stratum'],v['baseline'])
        offline=dict(completed=True,prediction_gate_passed=passed,strata=stats,checkpoint_sha256=r['checkpoint_sha256'],qualification_sha256=qualified,
            per_seed={str(s):dict(windows=int(np.sum(v['seed']==s)),median_heel_m=float(np.median(heel[v['seed']==s])),
                p90_heel_m=float(np.quantile(heel[v['seed']==s],.9)),median_velocity_mps=float(np.median(velocity[v['seed']==s])),
                p90_velocity_mps=float(np.quantile(velocity[v['seed']==s],.9))) for s in sorted(set(v['seed'].tolist()))},
            ensemble_heel_component_spread_rms_m=float(np.sqrt(members[:,:,:6].var(0).mean())),
            ensemble_velocity_component_spread_rms_mps=float(np.sqrt(members[:,:,6:].var(0).mean())),
            new_physical_decisions=0,actor_updates=0)
        np.savez_compressed(out/'predictions.npz',members=members,prediction=prediction,target=v['raw_y'],baseline=v['baseline'],stratum=v['stratum'],seed=v['seed'])
        (out/'report.json').write_text(json.dumps(offline,indent=2)+'\n')
        native=json.loads((NATIVE/'report.json').read_text());assert native['completed'] and native['baseline_parity_passed'] and not native['numerical_invalids']
        assert digest(NATIVE/'frozen-proposals.npz')==native['proposals_sha256']
        with np.load(NATIVE/'frozen-proposals.npz') as a:proposals={k:a[k].copy() for k in a.files}
        body=Path('artifacts/verification/free-root-20261104/model.mjb');assert digest(body)==native['body_sha256']
        model=mujoco.MjModel.from_binary_path(str(body));data=mujoco.MjData(model)
        groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups'];reps=np.array([g[0] for g in groups]);bodies=[model.body(n).id for n in ('humerus_r','humerus_l','thoracic1')]
        x=[]
        for i,case in enumerate(native['cases']):
            assert case['id']==proposals['case_id'][i]
            mujoco.mj_setState(model,data,proposals['initial_state'][i],mujoco.mjtState.mjSTATE_INTEGRATION)
            for controls in proposals['controls'][i]:x.append(feature(data.qpos,data.qvel,data.act,controls,proposals['force'][i],proposals['force_body'][i],reps,bodies))
        x=(np.asarray(x)-norms['x_mean'])/norms['x_std'];members=predict(x).reshape(3,32,4,9);predicted=members.mean(0)
        actual=np.array([[b['target'] for b in c['branches']] for c in native['cases']]);initial=np.array([c['initial_velocity'] for c in native['cases']]);strata=np.array([c['stratum'] for c in native['cases']])
        result,arrays=native_metrics(predicted,actual,initial,strata,native['physical_falls'])
        for i,c in enumerate(native['cases']):c['predictions']=members[:,i].tolist()
        result.update(cases=native['cases'],checkpoint_sha256=r['checkpoint_sha256'],source_native_report_sha256=digest(NATIVE/'report.json'),new_physical_decisions=0,actor_updates=0)
        native_out=ROOT/'native-review';native_out.mkdir(exist_ok=False)
        np.savez_compressed(native_out/'comparison.npz',**arrays,case_id=[c['id'] for c in native['cases']])
        (native_out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
        report.update(completed=True,passed=bool(passed and result['passed']),offline_passed=passed,native_passed=result['passed'],
            checkpoint_sha256=r['checkpoint_sha256'],offline_report_sha256=digest(out/'report.json'),native_report_sha256=digest(native_out/'report.json'),
            created_at=datetime.now(ZONE).isoformat(),scope='Previously opened development forecast/intervention tests only. No unseen confirmation/contact forecast or policy/recovery claim.')
    except BaseException as exc:
        report['error']=repr(exc);(ROOT/'review-failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(ROOT/'review-result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
