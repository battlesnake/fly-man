"""Re-predict saved validation outcomes; no repeated native physics or controller."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.stats import spearmanr
import torch

from human_fly.transition_sequence_predictor import ROOT,TransitionSequencePredictor,dataset
from human_fly.short_predictor import TARGET,digest
from human_fly.transition_sequence_predictor import feature
from human_fly.runtime import ZONE
from scripts.train_transition_sequence_predictor import qualification,verify_runtime

NATIVE=Path('artifacts/dynamics/short-predictor-native-20261105')


from scripts.review_intervention_predictor import accuracy,native_metrics
from human_fly.predictor_load_review import native_load_targets,load_metrics


def native_sequence_targets(cases):
    outcomes=[]
    for case in cases:
        branches=[]
        for branch in case['branches']:
            path=Path(branch['path'])/'traces.npz';assert digest(path)==branch['trace_sha256']
            with np.load(path) as z:
                np.testing.assert_allclose(np.diff(z['time']),.02,rtol=0,atol=1e-9)
                branches.append(np.c_[(z['heel'][1:]-z['heel'][0]).reshape(10,6),z['qvel'][1:,:3]-z['qvel'][0,:3]])
        outcomes.append(branches)
    result=np.asarray(outcomes)
    expected=np.array([[b['target'] for b in c['branches']] for c in cases])
    np.testing.assert_allclose(result[:,:,-1],expected,rtol=0,atol=1e-10)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    qualified=qualification();r=json.loads((a.training/'result.json').read_text())
    assert r['completed_endpoint'] and r['stop_reason']=='complete' and r['iterations']==TARGET and not (a.training/'failure.json').exists()
    verify_runtime(r,a.training);assert digest(r['checkpoint'])==r['checkpoint_sha256']
    saved=torch.load(r['checkpoint'],map_location='cpu',weights_only=True);assert saved['production'] and saved['qualification_sha256']==qualified
    rows,norms,metadata=dataset();learner=TransitionSequencePredictor(rows,norms,metadata);learner.restore(saved)
    out=ROOT/'review';out.mkdir(exist_ok=False);report=dict(completed=False,new_physical_decisions=0,actor_updates=0)
    try:
        def predict(x,full=False):
            members=[]
            with torch.inference_mode():
                for model in learner.models:
                    predictions=[model(torch.from_numpy(x[i:i+128])).numpy() for i in range(0,len(x),128)]
                    members.append(np.concatenate(predictions)*norms['y_std']+norms['y_mean'])
            result=np.asarray(members).reshape(3,len(x),10,9);assert np.isfinite(result).all();return result if full else result[:,:,-1]
        v=rows['validation'];sequence_members=predict(v['x'],full=True);members=sequence_members[:,:,-1];prediction=members.mean(0)
        sequence_targets=v['raw_y'].reshape(-1,10,9)
        passed,stats,heel,velocity=accuracy(prediction,v['raw_y'][:,-9:],v['stratum'],v['baseline'])
        offline=dict(completed=True,prediction_gate_passed=passed,strata=stats,checkpoint_sha256=r['checkpoint_sha256'],qualification_sha256=qualified,
            per_seed={str(s):dict(windows=int(np.sum(v['seed']==s)),median_heel_m=float(np.median(heel[v['seed']==s])),
                p90_heel_m=float(np.quantile(heel[v['seed']==s],.9)),median_velocity_mps=float(np.median(velocity[v['seed']==s])),
                p90_velocity_mps=float(np.quantile(velocity[v['seed']==s],.9))) for s in sorted(set(v['seed'].tolist()))},
            ensemble_heel_component_spread_rms_m=float(np.sqrt(members[:,:,:6].var(0).mean())),
            ensemble_velocity_component_spread_rms_mps=float(np.sqrt(members[:,:,6:].var(0).mean())),
            new_physical_decisions=0,actor_updates=0)
        np.savez_compressed(out/'predictions.npz',members=members,prediction=prediction,target=v['raw_y'][:,-9:],baseline=v['baseline'],stratum=v['stratum'],seed=v['seed'])
        offline['horizons']={str(k+1):accuracy(sequence_members.mean(0)[:,k],sequence_targets[:,k],v['stratum'])[1] for k in (0,4,9)}
        np.savez_compressed(out/'sequence-predictions.npz',members=sequence_members,target=sequence_targets,stratum=v['stratum'])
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
        x=(np.asarray(x)-norms['x_mean'])/norms['x_std'];sequence_members=predict(x,full=True).reshape(3,32,4,10,9);members=sequence_members[:,:,:,-1];predicted=members.mean(0)
        sequence_actual=native_sequence_targets(native['cases'])
        actual=np.array([[b['target'] for b in c['branches']] for c in native['cases']]);initial=np.array([c['initial_velocity'] for c in native['cases']]);strata=np.array([c['stratum'] for c in native['cases']])
        np.testing.assert_allclose(sequence_actual[:,:,-1],actual,rtol=0,atol=1e-10)
        with torch.inference_mode():
            load_members=np.asarray([torch.sigmoid(m.both(torch.from_numpy(x))[1]).numpy() for m in learner.models]).reshape(3,32,4,10,2)
        load_actual=native_load_targets(native['cases'],metadata['load_threshold_newtons'])
        load_result=load_metrics(load_members.mean(0),load_actual,strata)
        result,arrays=native_metrics(predicted,actual,initial,strata,native['physical_falls'])
        for i,c in enumerate(native['cases']):c['predictions']=members[:,i].tolist()
        result.update(cases=native['cases'],checkpoint_sha256=r['checkpoint_sha256'],source_native_report_sha256=digest(NATIVE/'report.json'),new_physical_decisions=0,actor_updates=0)
        native_out=ROOT/'native-review';native_out.mkdir(exist_ok=False)
        np.savez_compressed(native_out/'comparison.npz',**arrays,case_id=[c['id'] for c in native['cases']])
        np.savez_compressed(native_out/'load-predictions.npz',members=load_members,target=load_actual,stratum=strata)
        result['load']=load_result
        result['horizons']={str(k+1):accuracy(sequence_members.mean(0)[:,:,k],sequence_actual[:,:,k],strata)[1] for k in (0,4,9)}
        np.savez_compressed(native_out/'sequence-predictions.npz',members=sequence_members,target=sequence_actual,stratum=strata)
        (native_out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
        report.update(completed=True,passed=bool(passed and result['passed'] and load_result['passed']),offline_passed=passed,native_passed=result['passed'],load_passed=load_result['passed'],
            checkpoint_sha256=r['checkpoint_sha256'],offline_report_sha256=digest(out/'report.json'),native_report_sha256=digest(native_out/'report.json'),
            created_at=datetime.now(ZONE).isoformat(),scope='Previously opened development forecast/intervention tests only. No unseen confirmation/contact forecast or policy/recovery claim.')
    except BaseException as exc:
        report['error']=repr(exc);(ROOT/'review-failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(ROOT/'review-result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
