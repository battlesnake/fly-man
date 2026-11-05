"""Fitting-only forward contact information and numerical consistency audit."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from human_fly.predictor_support import InitialSupport

ROOT=Path('artifacts/verification/initial-support-20261105')
SOURCE=Path('artifacts/dynamics/state-data-20261105')
SPEC=Path('ops/initial-support-audit-20261105.md')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stats(predicted,actual):
    result={}
    for name,value in [('loaded',True),('unloaded',False)]:
        p=predicted==value;a=actual==value;tp=int(np.sum(p&a));fp=int(np.sum(p&~a));fn=int(np.sum(~p&a))
        result[name]=dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,recall=tp/(tp+fn) if tp+fn else None)
    recalls=[result[k]['recall'] for k in ('loaded','unloaded')]
    result['balanced_accuracy']=float(np.mean(recalls)) if None not in recalls else None
    return result


def main():
    ROOT.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(completed=False,admitted=False,feature_hypothesis_supported=False,forward_solves=0,physical_integration_decisions=0,optimizer_updates=0,actor_calls=0)
    try:
        source=json.loads((SOURCE/'report.json').read_text());assert source['completed'] and source['admitted'] and source['numerical_invalids']==source['physical_falls']==0
        assert digest('scripts/collect_predictor_states.py')==source['source_sha256']
        rows=source['rows'][::6];assert len(rows)==256 and all(r['variant']==0 and r['seed'] not in (24,25,32) for r in rows)
        support=InitialSupport();threshold=.1*support.weight;values=[];targets=[];gaps=[];records=[];trace_hashes={};repeat_indices=set(np.rint(np.linspace(0,255,12)).astype(int))
        repeat_max=translation_max=0.;limit_hits=0
        for index,row in enumerate(rows):
            path=Path(row['path'])/'traces.npz';assert digest(path)==row['trace_sha256'];trace_hashes[str(path)]=row['trace_sha256']
            with np.load(path) as a:
                args=[a[k][0].copy() for k in ('qpos','qvel','act','force','force_body')]
                original=support.evaluate(*args,integration=a['integration_state'][0],controls=a['controls'][0]);report['forward_solves']+=1
                fresh=support.evaluate(*args);report['forward_solves']+=1
                rounded=[v.astype(np.float32).astype(np.float64) if i<3 else v for i,v in enumerate(args)]
                lower=support.evaluate(*rounded);report['forward_solves']+=1
                np.testing.assert_allclose(a['contact_time'][0]-a['time'][0],.018,rtol=0,atol=1e-9)
                targets.append(a['foot_load'][0]>=threshold)
            results=[original,fresh,lower];values.append([v[0] for v in results]);gaps.append(lower[1]);limit_hits+=sum(v[2]['solver_limit_hit'] for v in results)
            record=dict(case_id=row['case_id'],family=row['family'],seed=row['seed'],solves=[v[2] for v in results])
            if index in repeat_indices:
                repeated=support.evaluate(*rounded);report['forward_solves']+=1
                np.testing.assert_array_equal(repeated[0],lower[0]);repeat_max=max(repeat_max,float(np.max(np.abs(repeated[0]-lower[0]))))
                moved=[v.copy() for v in rounded];moved[0][:2]+=[4.,-3.]
                translated=support.evaluate(*moved);report['forward_solves']+=1
                error=float(np.max(np.abs(translated[0]-lower[0])));translation_max=max(translation_max,error)
                assert error<=1e-4;limit_hits+=repeated[2]['solver_limit_hit']+translated[2]['solver_limit_hit']
                record['translation_error_newtons']=error
            records.append(record)
        values=np.asarray(values);truth=np.asarray(targets);gaps=np.asarray(gaps);family=np.array([r['family'] for r in rows])
        comparisons={}
        for name,i,j in [('inherited_vs_fresh',0,1),('fresh64_vs_fresh32',1,2)]:
            delta=np.abs(values[:,i]-values[:,j])/support.weight;agreement=float(np.mean((values[:,i]>=threshold)==(values[:,j]>=threshold)))
            comparisons[name]=dict(p95_bodyweight_error=float(np.quantile(delta,.95)),max_bodyweight_error=float(delta.max()),class_agreement=agreement,
                passed=bool(np.quantile(delta,.95)<=.01 and agreement>=.99))
        predicted=values[:,2]>=threshold;geometric=gaps<=0;majority=np.full_like(truth,bool(truth.mean()>=.5))
        metrics={name:stats(p,truth) for name,p in [('initial_load',predicted),('geometric_overlap',geometric),('majority',majority)]}
        by_family={name:stats(predicted[family==name],truth[family==name]) for name in sorted(set(family))}
        admitted=all(r['passed'] for r in comparisons.values()) and limit_hits==0
        ba=metrics['initial_load']['balanced_accuracy'];gain=ba-metrics['geometric_overlap']['balanced_accuracy']
        np.savez_compressed(ROOT/'comparisons.npz',loads=values,first_target=truth,clearance=gaps,family=family,case_id=[r['case_id'] for r in rows])
        fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
        for name,i,j in [('Inherited / fresh',0,1),('Float64 / float32',1,2)]:
            error=np.sort(np.abs(values[:,i]-values[:,j]).reshape(-1)/support.weight);axes[0].plot(error,np.arange(1,len(error)+1)/len(error),label=name)
        axes[0].set(xlabel='Absolute reaction difference / body weight',ylabel='Fraction of foot cases',xscale='symlog',title='Numerical sensitivity');axes[0].legend(fontsize=8)
        axes[1].bar(list(metrics),[m['balanced_accuracy'] for m in metrics.values()]);axes[1].set(ylim=(0,1),ylabel='Balanced accuracy',title='t=0 estimate versus measured t=18 ms');axes[1].tick_params(axis='x',rotation=20)
        axes[2].hist((values[:,2]/support.weight).reshape(-1),bins=40);axes[2].axvline(.1,color='r');axes[2].set(xlabel='Initial foot normal force / body weight',ylabel='Foot cases',title='Private forward solve; no integration')
        fig.savefig(ROOT/'support-audit.png',dpi=140);plt.close(fig)
        report.update(completed=True,admitted=bool(admitted),feature_hypothesis_supported=bool(admitted and ba>=.85 and gain>=.03),
            comparisons=comparisons,initial_label_metrics=metrics,family_metrics=by_family,balanced_accuracy_gain= gain,
            weight_newtons=support.weight,threshold_newtons=threshold,solver_limit_hits=int(limit_hits),repeat_max_force_error=repeat_max,
            translation_max_force_error=translation_max,trace_hashes=trace_hashes,source_report_sha256=digest(SOURCE/'report.json'),
            source_sha256={p:digest(p) for p in (str(SPEC),'human_fly/predictor_support.py','scripts/audit_initial_support.py','human_fly/measurements.py')},
            arrays_sha256=digest(ROOT/'comparisons.npz'),records=records,elapsed_seconds=time.monotonic()-started)
        assert report['forward_solves']==792
    except BaseException as exc:
        report['error']=repr(exc);(ROOT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:
        (ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('records','trace_hashes')}),flush=True)


if __name__=='__main__':main()
