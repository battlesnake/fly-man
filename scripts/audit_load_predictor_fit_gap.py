"""Frozen contact/physical fitting versus saved opened-development outcomes."""
import json
from pathlib import Path
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from human_fly.load_sequence_predictor import ROOT,LoadSequencePredictor,dataset
from human_fly.short_predictor import digest
from human_fly.predictor_load_review import load_metrics,match_onsets
from scripts.train_load_sequence_predictor import qualification,verify_runtime


def errors(prediction,target):
    delta=prediction-target
    return np.c_[np.linalg.norm(delta[:,:6].reshape(-1,2,3),axis=2).mean(1),np.linalg.norm(delta[:,6:],axis=1)]


def duration_rows(probabilities,targets):
    records=[]
    for i in range(len(targets)):
        for j in range(targets.shape[1]):
            for side in range(2):
                pred=probabilities[i,j,:,side]>=.5;truth=targets[i,j,:,side].astype(bool)
                p=np.flatnonzero(np.diff(pred.astype(int))==1)+1;a=np.flatnonzero(np.diff(truth.astype(int))==1)+1
                pi=ai=0;matched=set()
                while pi<len(p) and ai<len(a):
                    if p[pi]<a[ai]-2:pi+=1
                    elif a[ai]<p[pi]-2:ai+=1
                    else:matched.add(int(a[ai]));pi+=1;ai+=1
                assert len(matched)==match_onsets(pred,truth)['matched']
                for onset in a:
                    end=int(onset)+1
                    while end<len(truth) and truth[end]:end+=1
                    censored=end==len(truth);duration=end-int(onset)
                    category='right-censored' if censored else 'one-complete-sample' if duration==1 else 'two-plus-complete-samples'
                    records.append(dict(case_index=i,variant=j,side=('r','l')[side],onset_sample=int(onset),loaded_samples=duration,
                        right_censored=censored,category=category,matched=int(onset) in matched))
    return records


def main():
    torch.set_num_threads(1);started=time.monotonic();out=ROOT/'fit-gap';out.mkdir(exist_ok=False)
    report=dict(completed=False,new_physical_decisions=0,optimizer_updates=0,actor_updates=0)
    try:
        qualified=qualification();r=json.loads((ROOT/'training/result.json').read_text());review=json.loads((ROOT/'review-result.json').read_text())
        assert r['completed_endpoint'] and r['iterations']==20000 and review['completed'] and not review['passed']
        verify_runtime(r,ROOT/'training');assert digest(r['checkpoint'])==r['checkpoint_sha256']
        saved=torch.load(r['checkpoint'],map_location='cpu',weights_only=True);assert saved['qualification_sha256']==qualified
        rows,norms,meta=dataset();learner=LoadSequencePredictor(rows,norms,meta);learner.restore(saved)
        before=[[p.detach().clone() for p in m.parameters()] for m in learner.models]
        x=rows['fit']['x'];members=[];loads=[]
        with torch.inference_mode():
            for model in learner.models:
                predictions=[];probabilities=[]
                for i in range(0,len(x),128):
                    physical,contact=model.both(torch.from_numpy(x[i:i+128]));predictions.append(physical.numpy());probabilities.append(torch.sigmoid(contact).numpy())
                physical=np.concatenate(predictions)*norms['y_std']+norms['y_mean'];members.append(physical[:,-9:]);loads.append(np.concatenate(probabilities))
        members=np.asarray(members);loads=np.asarray(loads);prediction=members.mean(0);fit=errors(prediction,rows['fit']['raw_y'][:,-9:]);n=meta['original_fit_windows']
        sources={};records=[]
        for name in ('intervention-data','direction-data'):
            p=Path(f'artifacts/dynamics/{name}-20261105/report.json');source=json.loads(p.read_text());records+=source['rows'];sources[str(p)]=digest(p)
        amplitude=np.array([record['amplitude'] for record in records]);assert len(amplitude)==len(fit)-n
        groups={'fit/recorded':fit[:n]}
        for a in (.01,.025,.05):groups[f'fit/modified/{a:.3f}']=fit[n:][amplitude==a]
        with np.load(ROOT/'review/predictions.npz') as a:groups['held-out/recorded']=errors(a['prediction'],a['target'])
        with np.load(ROOT/'native-review/comparison.npz') as a:groups['held-out/modified/0.050']=errors(a['prediction'][:,1:].reshape(-1,9),a['actual'][:,1:].reshape(-1,9))
        summary={name:dict(rows=len(e),median_heel_m=float(np.median(e[:,0])),p90_heel_m=float(np.quantile(e[:,0],.9)),
            median_velocity_mps=float(np.median(e[:,1])),p90_velocity_mps=float(np.quantile(e[:,1],.9))) for name,e in groups.items()}
        load_target=rows['fit']['load'][n:];assert rows['fit']['load_mask'][n:].all() and np.isfinite(load_target).all()
        fitting_load=load_metrics(loads.mean(0)[n:,None],load_target[:,None],np.full(len(load_target),'fitting-intervention'))
        with np.load(ROOT/'native-review/load-predictions.npz') as a:
            native_prob=a['members'].mean(0);native_target=a['target'];native_strata=a['stratum']
        native_load=load_metrics(native_prob,native_target,native_strata);native=json.loads((ROOT/'native-review/report.json').read_text())
        assert native_load==native['load']
        events=duration_rows(native_prob,native_target);assert len(events)==native_load['onsets']['observed']
        duration={cat:dict(observed=sum(e['category']==cat for e in events),matched=sum(e['category']==cat and e['matched'] for e in events)) for cat in ('one-complete-sample','two-plus-complete-samples','right-censored')}
        for value in duration.values():value['matched_fraction']=value['matched']/value['observed'] if value['observed'] else None
        for model,old in zip(learner.models,before):
            for p,q in zip(model.parameters(),old):assert torch.equal(p,q)
        assert learner.updates==20000 and digest(r['checkpoint'])==r['checkpoint_sha256']
        fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
        for name,e in groups.items():
            for i,ax in enumerate(axes):
                values=np.sort(e[:,i]*(100 if i==0 else 1));ax.plot(values,np.arange(1,len(e)+1)/len(e),label=name)
        for ax,label in zip(axes,('Heel error (cm)','Root-velocity error (m/s)')):ax.set(xlabel=label,ylabel='Fraction of windows',xscale='log');ax.grid(alpha=.2)
        axes[0].legend(fontsize=8);fig.suptitle('Frozen load-supervised model: fitting versus opened development\n200ms; states and command directions differ')
        fig.savefig(out/'fit-gap.png',dpi=140);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        state=fitting_load['state']['fitting-intervention'];names=['Loaded F1','Unloaded F1','Onset F1'];fit_scores=[state['loaded']['f1'],state['unloaded']['f1'],fitting_load['onsets']['f1']]
        from human_fly.predictor_load_review import binary_stats
        state_native=binary_stats(native_prob>=.5,native_target);native_scores=[state_native['loaded']['f1'],state_native['unloaded']['f1'],native_load['onsets']['f1']]
        positions=np.arange(3);axes[0].bar(positions-.15,fit_scores,width=.3,label='Fitting interventions');axes[0].bar(positions+.15,native_scores,width=.3,label='Opened native');axes[0].set(xticks=positions,xticklabels=names,ylim=(0,1.05),ylabel='F1');axes[0].legend(fontsize=8);axes[0].axhline(.9,color='gray',linestyle='--')
        categories=list(duration);counts=[duration[k]['observed'] for k in categories];matched=[duration[k]['matched'] for k in categories]
        axes[1].bar(positions,counts,label='Observed',color='#c6c6c6');axes[1].bar(positions,matched,label='Matched within40ms',color='#2774a4');axes[1].set(xticks=positions,xticklabels=['One complete sample','2+ complete samples','Right-censored'],ylabel='Native onset events');axes[1].legend(fontsize=8)
        fig.suptitle('Load threshold events: fit/generalization and observed duration\nNo label smoothing or relaxed gate; sampled load onset is not geometric touchdown')
        fig.savefig(out/'load-gap.png',dpi=140);plt.close(fig)
        np.savez_compressed(out/'fit-predictions.npz',members=members,load_members=loads,prediction=prediction,target=rows['fit']['raw_y'][:,-9:],intervention_amplitude=amplitude)
        report.update(completed=True,summary=summary,fitting_load=fitting_load,native_load_summary={k:v for k,v in native_load.items() if k!='event_rows'},
            native_event_duration=duration,native_events=events,fit_inference_rows=len(x),parameter_unchanged=True,
            broader_state_coverage_supported=bool(fitting_load['onsets']['f1']>=.9 and summary['fit/modified/0.050']['median_heel_m']<=.01),
            checkpoint_sha256=r['checkpoint_sha256'],qualification_sha256=qualified,source_sha256=digest(__file__),spec_sha256=digest('ops/load-fit-gap-20261105.md'),
            source_reports=sources,native_review_sha256=digest(ROOT/'native-review/report.json'),offline_review_sha256=digest(ROOT/'review/report.json'),predictions_sha256=digest(out/'fit-predictions.npz'),elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(out/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('fitting_load','native_events')}),flush=True)


if __name__=='__main__':main()
