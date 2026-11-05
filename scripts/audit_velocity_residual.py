"""Fitting-only kinematic target audit; no model, optimizer, or simulation."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('artifacts/verification/velocity-residual-20261106')
BASE=Path('artifacts/dynamics')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk:=stream.read(1024*1024):h.update(chunk)
    return h.hexdigest()


def statistics(values):
    flattened=values.reshape(-1,6).astype(np.float64)
    variance=flattened.var(0)
    return dict(component_variance_m2=variance.tolist(),summed_centered_variance_m2=float(variance.sum()),
                component_mean_m=flattened.mean(0).tolist(),component_rms_m=np.sqrt(np.square(flattened).mean(0)).tolist(),
                mean_heel_norm_m=float(np.linalg.norm(values.reshape(*values.shape[:-1],2,3),axis=-1).mean()))


def mixture_statistics(a,b):
    a=a.reshape(-1,6).astype(np.float64);b=b.reshape(-1,6).astype(np.float64)
    mean=(a.mean(0)+b.mean(0))/2
    variance=(np.square(a-mean).mean(0)+np.square(b-mean).mean(0))/2
    return dict(component_variance_m2=variance.tolist(),summed_centered_variance_m2=float(variance.sum()),
                component_mean_m=mean.tolist(),component_rms_m=np.sqrt((np.square(a).mean(0)+np.square(b).mean(0))/2).tolist())


def comparison(before,after,mixture=False):
    if mixture:
        first=mixture_statistics(*before);second=mixture_statistics(*after)
    else:first=statistics(before);second=statistics(after)
    return dict(displacement=first,residual=second,variance_ratio=second['summed_centered_variance_m2']/first['summed_centered_variance_m2'])


def main():
    ROOT.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(completed=False,new_physical_decisions=0,new_forward_solves=0,model_inferences=0,optimizer_updates=0,validation_rows_opened=0)
    try:
        names={'feet':('foot-features-20261105','features.npz'),'direction':('direction-data-20261105','data.npz'),
               'sequence':('sequence-data-20261105','targets.npz'),'state':('state-sequence-data-20261105','targets.npz')}
        reports={};sources={}
        for key,(directory,file) in names.items():
            root=BASE/directory;r=json.loads((root/'report.json').read_text())
            assert not (root/'failure.json').exists() and r.get('passed',r.get('admitted',False))
            assert digest(root/file)==r['data_sha256']
            reports[key]=r;sources[str(root/'report.json')]=digest(root/'report.json')
        qualified_path=Path('artifacts/verification/state-sequence-predictor-20261105/report.json')
        qualified=json.loads(qualified_path.read_text());assert qualified['passed']
        for p,h in qualified['source_sha256'].items():assert digest(p)==h,p
        meta=qualified['metadata'];prior=reports['sequence']['prior_metadata']
        for key,name in [('feet','feature'),('direction','direction'),('sequence','sequence'),('state','state')]:
            directory,file=names[key]
            assert meta[name+'_data_sha256']==reports[key]['data_sha256']
            assert meta[name+'_report_sha256']==digest(BASE/directory/'report.json')
        assert prior['feature_data_sha256']==reports['feet']['data_sha256'] and prior['direction_data_sha256']==reports['direction']['data_sha256']
        assert prior['original_fit_windows']==7269 and prior['intervention_windows']==3048
        assert reports['sequence']['all_endpoint_labels_exact'] and reports['state']['endpoint_labels_exact']
        sources[str(qualified_path)]=digest(qualified_path)
        assert reports['feet']['geometry_and_jacobian_checks']==40
        assert reports['direction']['examples']==2286 and reports['direction']['admitted']
        with np.load(BASE/'foot-features-20261105/features.npz') as z:feet=z['fit'].copy()
        assert feet.shape==(8031,28)
        with np.load(BASE/'direction-data-20261105/data.npz') as z:
            extra=z['x'][:,2341:].copy();assert extra.shape==(2286,28)
        with np.load(BASE/'state-sequence-data-20261105/targets.npz') as z:
            new=z['x'][:,2341:].copy();new_y=z['y'].copy();assert new.shape==(1536,28)
        feet=np.concatenate([feet,extra,new]);assert feet.shape==(11853,28) and np.isfinite(feet).all()
        with np.load(BASE/'sequence-data-20261105/targets.npz') as z:y=z['fit'].copy()
        assert y.shape==(10317,10,9) and new_y.shape==(1536,10,9)
        y=np.concatenate([y,new_y]).astype(np.float64);assert np.isfinite(y).all()
        velocity=np.c_[feet[:,6:9],feet[:,20:23]].astype(np.float64)
        times=np.arange(1,11,dtype=np.float64)*.02
        baseline=np.zeros_like(y);baseline[:,:,:6]=times[None,:,None]*velocity[:,None,:]
        residual=y-baseline;error=float(np.max(np.abs(residual+baseline-y)))
        assert error<=1e-7 and np.array_equal(residual[:,:,6:],y[:,:,6:])
        n=7269;before=y[:,:,:6];after=residual[:,:,:6]
        groups={'original':comparison(before[:n],after[:n]),'intervention':comparison(before[n:],after[n:]),
                'equal_mixture':comparison((before[:n],before[n:]),(after[:n],after[n:]),True)}
        horizons={str(int(t*1000)):comparison((before[:n,k:k+1],before[n:,k:k+1]),(after[:n,k:k+1],after[n:,k:k+1]),True) for k,t in enumerate(times) if k in (0,4,9)}
        supported=groups['equal_mixture']['variance_ratio']<=.8 and all(groups[k]['variance_ratio']<=1 for k in ('original','intervention'))
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        names=list(groups);x=np.arange(len(names));axes[0].bar(x,[groups[k]['variance_ratio'] for k in names]);axes[0].axhline(1,color='gray',linestyle='--');axes[0].axhline(.8,color='green',linestyle=':');axes[0].set(xticks=x,xticklabels=names,ylabel='Centered variance: residual / displacement',title='Current-velocity subtraction on fitting labels')
        for name,values in [('Displacement',before),('Velocity residual',after)]:
            a=np.square(values[:n]).mean((0,2));b=np.square(values[n:]).mean((0,2));rms=np.sqrt((a+b)/2)*100
            axes[1].plot(times*1000,rms,label=name)
        axes[1].set(xlabel='Horizon (ms)',ylabel='Equal-mixture component RMS (cm)',title='Uncentered target magnitude');axes[1].legend()
        fig.savefig(ROOT/'residual-targets.png',dpi=140);plt.close(fig)
        np.savez_compressed(ROOT/'summary.npz',horizon_seconds=times,velocity_mean=velocity.mean(0),groups_variance_ratio=[groups[k]['variance_ratio'] for k in names])
        report.update(completed=True,residual_hypothesis_supported=bool(supported),fit_rows=len(y),original_rows=n,intervention_rows=len(y)-n,groups=groups,horizons=horizons,
                      reconstruction_error_m=error,root_targets_exact=True,reused_geometry_jacobian_checks=40,source_reports=sources,
                      source_sha256=digest(__file__),spec_sha256=digest('ops/velocity-residual-audit-20261106.md'),elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(ROOT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
