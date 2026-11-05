"""Saved native intervention forecast errors grouped by measured foot loading."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from human_fly.short_predictor import digest

ROOT=Path('artifacts/dynamics/intervention-predictor-20261105')
OLD=Path('artifacts/dynamics/short-predictor-native-20261105')


def main():
    newer=json.loads((ROOT/'native-review/report.json').read_text());older=json.loads((OLD/'report.json').read_text())
    assert newer['completed'] and older['completed']
    out=ROOT/'contact-audit';out.mkdir(exist_ok=False);rows=[]
    for new,old in zip(newer['cases'],older['cases']):
        assert new['id']==old['id']
        pred=np.mean(new['predictions'],axis=0);previous=np.mean(old['predictions'],axis=0)
        for variant in (1,2,3):
            branch=new['branches'][variant];path=Path(branch['path'])/'measurements.json';assert digest(path)==branch['measurements_sha256']
            frames=json.loads(path.read_text());assert len(frames)==10
            target=np.asarray(branch['target']);current_error=np.linalg.norm((pred[variant,:6]-target[:6]).reshape(2,3),axis=1)
            previous_error=np.linalg.norm((previous[variant,:6]-target[:6]).reshape(2,3),axis=1)
            for i,side in enumerate(('r','l')):
                threshold=.1*frames[0]['targets']['mass_kg']*9.81
                load=np.array([f['feet'][side]['normal_force_newtons'] for f in frames]);loaded=load>=threshold
                transitions=np.diff(loaded.astype(int));up=bool(np.any(transitions==1));down=bool(np.any(transitions==-1))
                category=('loading-and-unloading' if up and down else 'loading' if up else 'unloading' if down else 'always-loaded' if loaded.all() else 'always-unloaded')
                times=np.array([f['time'] for f in frames]);force_times=np.array([f['feet'][side]['normal_force_time'] for f in frames]);np.testing.assert_allclose(times-force_times,.002,rtol=0,atol=1e-10)
                rows.append(dict(case=new['id'],seed=new['seed'],variant=variant,side=side,category=category,
                    first_sample_loaded=bool(loaded[0]),last_sample_loaded=bool(loaded[-1]),
                    new_error_cm=float(100*current_error[i]),old_error_cm=float(100*previous_error[i]),
                    threshold_newtons=threshold,minimum_clearance_cm=float(100*min(f['feet'][side]['clearance_m'] for f in frames)),
                    peak_load_newtons=float(load.max())))
    categories=sorted(set(r['category'] for r in rows));summary={}
    for name in categories:
        subset=[r for r in rows if r['category']==name]
        summary[name]=dict(feet=len(subset),new_median_cm=float(np.median([r['new_error_cm'] for r in subset])),
            new_p90_cm=float(np.quantile([r['new_error_cm'] for r in subset],.9)),old_median_cm=float(np.median([r['old_error_cm'] for r in subset])))
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
    positions=np.arange(len(categories))
    for offset,key,color,label in [(-.15,'old_error_cm','#b64b24','Recorded-data model'),(.15,'new_error_cm','#2774a4','Intervention-data model')]:
        med=np.array([np.median([r[key] for r in rows if r['category']==n]) for n in categories]);p90=np.array([np.quantile([r[key] for r in rows if r['category']==n],.9) for n in categories])
        ax.bar(positions+offset,med,width=.28,color=color,label=label)
        ax.errorbar(positions+offset,med,yerr=[np.zeros_like(med),p90-med],fmt='none',color=color,capsize=4)
    ax.set_xticks(positions,[f"{n}\n(n={summary[n]['feet']})" for n in categories]);ax.set(ylabel='Individual heel prediction error (cm)',title='Modified commands only: median and 90th percentile by native loading pattern\n10 samples over 200 ms; contacts are measured, not predicted');ax.legend();ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'contact-error.png',dpi=140);plt.close(fig)
    report=dict(completed=True,new_physical_decisions=0,new_inference=0,source_new_sha256=digest(ROOT/'native-review/report.json'),
        source_old_sha256=digest(OLD/'report.json'),rows=rows,summary=summary,
        scope='Descriptive opened-development audit, not causal attribution or a relaxed gate. Load transitions are sample-window observations, not qualified steps; left/right censoring explicit.')
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)


if __name__=='__main__':main()
