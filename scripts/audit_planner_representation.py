"""Unselectable fit diagnostics; no dynamics, checkpoint or architecture change."""
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from human_fly.imitation import Student
from human_fly.stage0 import sha256
from scripts.prepare_planner_distillation import OUTPUT as DATA


def main():
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu' and torch.version.cuda is None
    torch.set_num_threads(2);started=time.monotonic()
    output=Path('artifacts/verification/planner-representation-20261103');output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,output/'source.py')
    shutil.copy2('ops/planner-representation-audit-20261103.md',output/'spec.md')
    manifest=json.loads((DATA/'manifest.json').read_text());assert sha256(DATA/'dataset.npz')==manifest['dataset_sha256']
    for path,digest in manifest['sources'].items():assert sha256(Path(path))==digest
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text());assert sha256(Path(pin['checkpoint']))==pin['checkpoint_sha256']
    parent=Student(pin['checkpoint'],backend='compiled').policy
    fitted_root=Path('artifacts/recovery/planner-stability-supervised-20261103')
    result=json.loads((fitted_root/'training/result.json').read_text());assert result['steps']==4096 and result['completed_endpoint']
    assert sha256(Path(result['checkpoint']))==result['checkpoint_sha256']
    fitted=Student(result['checkpoint'],backend='compiled').policy;sets={}
    with np.load(DATA/'dataset.npz') as archive,torch.no_grad():
        for family in ('intervention','coast','calm','prior'):
            x=torch.from_numpy(archive[family+'_observations']);target=torch.from_numpy(archive[family+'_commands'])
            features=[];signals=[];actual=[];means=[]
            for chunk in x.split(64):
                feature=parent.graph_features(chunk)
                torch.testing.assert_close(feature,fitted.graph_features(chunk),rtol=0,atol=0)
                signal=parent.decoder(feature)+chunk[:,-1:]*parent.impact_decoder(feature)
                mean=parent.latent_actions(chunk)
                torch.testing.assert_close(torch.tanh(signal),mean,rtol=0,atol=0)
                features.append(feature);signals.append(signal);means.append(mean);actual.append(fitted.latent_actions(chunk))
            sets[family]={'x':torch.cat(features).double(),'signal':torch.cat(signals).double(),
                'base':torch.cat(means).double(),'fitted':torch.cat(actual).double(),
                'target':target.double(),'case':torch.from_numpy(archive[family+'_case'])}
    ridge=1e-4;reports={}
    def errors(pred,target):
        e=pred-target
        return {'command_mse':float(e.square().mean()),'mean_state_rms':float(e.square().mean(1).sqrt().mean()),
            'max_state_rms':float(e.square().mean(1).sqrt().max())}
    for split in ('all_training','exclude_case_2'):
        xs=[];ys=[];logits=[]
        for family,d in sets.items():
            mask=d['case']!=2 if split=='exclude_case_2' else torch.ones(len(d['case']),dtype=torch.bool)
            weight=(.25/int(mask.sum()))**.5
            xs.append(d['x'][mask]*weight)
            ys.append((d['target'][mask]-d['base'][mask])*weight)
            logits.append((torch.atanh(d['target'][mask].clamp(-1+1e-6,1-1e-6))-d['signal'][mask])*weight)
        x=torch.cat(xs);y=torch.cat(ys);logit=torch.cat(logits)
        matrix=x.T@x+ridge*torch.eye(x.shape[1],dtype=torch.float64);rhs=x.T@torch.cat((y,logit),dim=1)
        solution=torch.linalg.solve(matrix,rhs);residual=float((matrix@solution-rhs).abs().max())
        assert torch.isfinite(solution).all() and residual<1e-8
        additive,pre=solution.split(138,dim=1)
        report={'ridge':ridge,'max_normal_equation_residual':residual,
            'matrix_condition_number':float(torch.linalg.cond(matrix)),
            'additive_weight_norm':float(additive.norm()),'pre_tanh_weight_norm':float(pre.norm()),'families':{}}
        for family,d in sets.items():
            correction=(d['x']@additive).clamp(-.1,.1)
            predictions={'unchanged':d['base'],'completed_fit':d['fitted'],
                'diagnostic_post_tanh':(d['base']+correction).clamp(-1,1),
                'diagnostic_inverse_tanh':torch.tanh(d['signal']+d['x']@pre)}
            row={'count':len(d['x']),'errors':{k:errors(v,d['target']) for k,v in predictions.items()}}
            needed=(d['target']-d['base']).square();total=float(needed.sum())
            row['target_change_energy_at_abs_base_over_0_95']=float(needed[d['base'].abs()>.95].sum())/total if total else None
            row['exact_boundary_target_fraction']=float((d['target'].abs()>=1.).double().mean())
            if family in ('intervention','coast'):
                row['by_case']={str(int(case)):{k:errors(v[d['case']==case],d['target'][d['case']==case]) for k,v in predictions.items()}
                    for case in d['case'].unique()}
            report['families'][family]=row
        reports[split]=report
    result={'completed':True,'dataset_sha256':manifest['dataset_sha256'],'parent_sha256':pin['checkpoint_sha256'],
        'rejected_fit_sha256':result['checkpoint_sha256'],'frozen_graph_feature_parity_exact':True,
        'reports':reports,'elapsed_seconds':time.monotonic()-started,
        'scope':'Unselectable diagnostic fits only. No physical rollout, checkpoint, selection or generalization claim. Inverse-tanh regression optimizes a different loss.'}
    (output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    for split,r in reports.items():
        print(json.dumps({'split':split,'errors':{f:v['errors'] for f,v in r['families'].items()}}),flush=True)


if __name__=='__main__':main()
