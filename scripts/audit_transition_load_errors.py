"""Saved-label/error concentration audit; zero inference, physics or optimizer."""
import json
import hashlib
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('artifacts/verification/transition-load-20261105')
MODEL=Path('artifacts/dynamics/state-sequence-predictor-20261105')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def summarize(target,probabilities):
    transition=target[...,1:,:]!=target[...,:-1,:]
    error=(probabilities[...,1:,:]>=.5)!=target[...,1:,:]
    return dict(frames=int(error.size),transitions=int(transition.sum()),transition_fraction=float(transition.mean()),
        transition_error=float(error[transition].mean()),nontransition_error=float(error[~transition].mean()),
        onset_error=float(error[transition&target[...,1:,:]].mean()),offset_error=float(error[transition&~target[...,1:,:]].mean()))


def polish_support():
    root=Path('artifacts/verification/initial-support-20261105');r=json.loads((root/'report.json').read_text());assert r['completed']
    assert digest(root/'comparisons.npz')==r['arrays_sha256']
    with np.load(root/'comparisons.npz') as a:values=a['loads'].copy()
    original=root/'support-audit.png';saved=root/'support-audit-v1.png';assert not saved.exists();saved.write_bytes(original.read_bytes())
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for name,i,j in [('Inherited / fresh',0,1),('Float64 / float32',1,2)]:
        error=np.sort(np.abs(values[:,i]-values[:,j]).reshape(-1)*1000);axes[0].plot(error,np.arange(1,len(error)+1)/len(error),label=name)
    axes[0].set(xlabel='Absolute normal-force difference (mN)',ylabel='Fraction of foot cases',xlim=(0,None),title='Numerical sensitivity');axes[0].legend(fontsize=8)
    metrics=r['initial_label_metrics'];axes[1].bar(['Initial load','Overlap','Majority'],[metrics[k]['balanced_accuracy'] for k in metrics]);axes[1].set(ylim=(0,1),ylabel='Balanced accuracy',title='t=0 estimate versus measured t=18 ms')
    axes[2].hist((values[:,2]/r['weight_newtons']).reshape(-1),bins=40);axes[2].axvline(.1,color='r');axes[2].set(xlabel='Initial foot normal force / body weight',ylabel='Foot cases',title='Private forward solve; no integration')
    fig.savefig(original,dpi=140);plt.close(fig)
    return dict(original_image_sha256=digest(saved),corrected_image_sha256=digest(original),report_sha256=digest(root/'report.json'),new_forward_solves=0)


def main():
    ROOT.mkdir(parents=True,exist_ok=False);started=time.monotonic();report=dict(completed=False,new_physical_decisions=0,new_forward_solves=0,model_inferences=0,optimizer_updates=0)
    try:
        review=json.loads((MODEL/'review-result.json').read_text());assert review['completed'] and not review['passed']
        old=Path('artifacts/dynamics/load-sequence-data-20261105');new=Path('artifacts/dynamics/state-sequence-data-20261105')
        sources={}
        for root,file in [(old,'labels.npz'),(new,'targets.npz')]:
            r=json.loads((root/'report.json').read_text());assert r['passed'] and digest(root/file)==r['data_sha256'];sources[str(root/'report.json')]=digest(root/'report.json')
        with np.load(old/'labels.npz') as a:
            assert np.isnan(a['labels'][:7269]).all() and not a['mask'][:7269].any() and a['mask'][7269:].all()
            labels=a['labels'][7269:].copy()
        with np.load(new/'targets.npz') as a:labels=np.concatenate([labels,a['load']])
        assert labels.shape==(4584,10,2) and np.isfinite(labels).all()
        changed=labels[:,1:]!=labels[:,:-1];count=int(changed.sum());fraction=float(changed.mean())
        with np.load(MODEL/'native-review/load-predictions.npz') as a:prob=a['members'].mean(0);target=a['target'].copy();strata=a['stratum'].copy()
        summary=summarize(target,prob);by_stratum={str(s):summarize(target[strata==s],prob[strata==s]) for s in sorted(set(strata))}
        ratio=summary['transition_error']/summary['nontransition_error'] if summary['nontransition_error'] else float('inf')
        supported=count>=100 and .01<=fraction<=.20 and summary['transition_error']>=.20 and summary['transition_error']>=2*summary['nontransition_error']
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        onset=int(np.sum(changed&(labels[:,1:]==1)));offset=count-onset
        axes[0].bar(['Loading','Unloading','No transition'],[onset,offset,changed.size-count]);axes[0].set(ylabel='Fitting labelled sample pairs',title=f'Transition fraction {fraction:.1%}; first sample excluded')
        groups={'pooled':summary,**by_stratum};x=np.arange(len(groups));axes[1].bar(x-.16,[r['transition_error'] for r in groups.values()],width=.32,label='Transition frames');axes[1].bar(x+.16,[r['nontransition_error'] for r in groups.values()],width=.32,label='Other frames');axes[1].set(xticks=x,xticklabels=list(groups),ylim=(0,1),ylabel='State classification error',title='Saved native proposals; no new inference');axes[1].legend(fontsize=8)
        fig.savefig(ROOT/'transition-errors.png',dpi=140);plt.close(fig)
        np.savez_compressed(ROOT/'counts.npz',fit_transition=changed,native_transition=target[:,:,1:]!=target[:,:,:-1],native_error=(prob[:,:,1:]>=.5)!=target[:,:,1:])
        report.update(completed=True,loss_hypothesis_supported=bool(supported),fitting_pairs=int(changed.size),fitting_transitions=count,
            fitting_transition_fraction=fraction,fitting_onsets=onset,fitting_offsets=offset,native=summary,by_stratum=by_stratum,error_ratio=ratio,
            source_reports=sources,native_predictions_sha256=digest(MODEL/'native-review/load-predictions.npz'),review_sha256=digest(MODEL/'review-result.json'),
            source_sha256=digest(__file__),spec_sha256=digest('ops/transition-load-audit-20261105.md'),support_plot_repair=polish_support(),elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(ROOT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
