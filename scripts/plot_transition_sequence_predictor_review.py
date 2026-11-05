"""Endpoint and horizon plots from saved sequence forecasts; no new inference."""
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from human_fly.transition_sequence_predictor import ROOT
from human_fly.short_predictor import digest
from scripts import plot_short_predictor_review as plot


if __name__=='__main__':
    plot.PREDICTOR=ROOT
    plot.NATIVE=ROOT/'native-review'
    plot.main()
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
    for directory,color,label in [('review','#2774a4','Recorded validation'),('native-review','#b64b24','Native proposals')]:
        with np.load(ROOT/directory/'sequence-predictions.npz') as a:
            prediction=a['members'].mean(0);target=a['target'];strata=a['stratum']
        delta=prediction-target
        heel=np.linalg.norm(delta[...,:6].reshape(*delta.shape[:-1],2,3),axis=-1).mean(-1)*100
        velocity=np.linalg.norm(delta[...,6:],axis=-1)
        for column,name in enumerate(('calm','motor-noise','post-pulse')):
            mask=strata==name
            for row,values in enumerate((heel,velocity)):
                values=values[mask].reshape(-1,10);ax=axes[row,column]
                ax.plot(np.arange(1,11)*20,np.median(values,axis=0),color=color,label=label)
                ax.plot(np.arange(1,11)*20,np.quantile(values,.9,axis=0),color=color,linestyle='--')
    for column,name in enumerate(('Calm','Motor noise','Pulse onset or later')):
        for row,(unit,limit) in enumerate((('Heel error (cm)',2),('Root velocity error (m/s)',.2))):
            ax=axes[row,column];ax.axhline(limit,color='gray',linewidth=.8)
            ax.set(title=name if row==0 else None,xlabel='Prediction horizon (ms)',ylabel=unit)
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Causal sequence model: median (solid) and 90th percentile (dashed)\nGray limits apply to the unchanged 200 ms median gates; shorter horizons are diagnostic')
    out=ROOT/'evidence';fig.savefig(out/'horizon-accuracy.png',dpi=140);plt.close(fig)
    report=json.loads((out/'report.json').read_text());report['plots'].append('horizon-accuracy.png')
    report['sequence_sources']={str(ROOT/d/'sequence-predictions.npz'):digest(ROOT/d/'sequence-predictions.npz') for d in ('review','native-review')}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    page=out/'index.html';page.write_text(page.read_text().replace('</html>','<p><img src="horizon-accuracy.png" alt="Forecast error by horizon"></p></html>'))

    from scripts.polish_predictor_effect_plot import polish
    polish(ROOT)
    native=json.loads((ROOT/'native-review/report.json').read_text());load=native['load']
    with np.load(ROOT/'native-review/load-predictions.npz') as a:
        probabilities=a['members'].mean(0);actual=a['target'];strata=a['stratum']
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for ax,name in zip(axes,('calm','motor-noise','post-pulse')):
        state=load['state'][name];matrix=np.array([[state['unloaded']['tp'],state['loaded']['fp']],[state['loaded']['fn'],state['loaded']['tp']]])
        im=ax.imshow(matrix,cmap='Blues')
        for row in range(2):
            for col in range(2):ax.text(col,row,str(matrix[row,col]),ha='center',va='center',color='white' if matrix[row,col]>matrix.max()/2 else 'black',fontsize=12)
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Unloaded','Loaded'],yticklabels=['Unloaded','Loaded'],xlabel='Predicted',ylabel='Measured',title=name)
    fig.suptitle('Load-bearing classification at saved solver timestamps (2 ms before state)')
    fig.savefig(out/'load-confusion.png',dpi=140);plt.close(fig)
    errors=np.mean(np.abs(probabilities-actual),axis=(2,3));case,variant=np.unravel_index(np.argmax(errors),errors.shape)
    times=np.arange(1,11)*20-2;fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for side,ax in enumerate(axes[:2]):
        ax.step(times,actual[case,variant,:,side].astype(float),where='mid',label='Measured load state')
        ax.plot(times,probabilities[case,variant,:,side],label='Predicted probability');ax.axhline(.5,color='gray',linestyle='--')
        ax.set(xlabel='Solver time since start (ms)',ylabel='Load probability / state',ylim=(-.05,1.05),title=('Right','Left')[side]);ax.legend(fontsize=8);ax.grid(alpha=.2)
    matched=load['onsets']['signed_error_seconds'];axes[2].hist(np.array(matched)*1000,bins=np.arange(-50,61,20))
    axes[2].set(xlabel='Predicted minus measured onset (ms)',ylabel='Matched events',title=f"Onset F1 {load['onsets']['f1']:.3f}; missing {load['onsets']['missing']}, spurious {load['onsets']['spurious']}")
    fig.suptitle(f"Largest load probability error: {native['cases'][case]['id']}, variant {variant}\n10%-body-weight threshold is not geometric touchdown; left/right window censoring reported")
    fig.savefig(out/'load-timing.png',dpi=140);plt.close(fig)
    report=json.loads((out/'report.json').read_text());report['plots']+=['load-confusion.png','load-timing.png'];report['load_passed']=load['passed']
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    page.write_text(page.read_text().replace('</html>','<p><img src="load-confusion.png" alt="Load classification"></p><p><img src="load-timing.png" alt="Load timing"></p></html>'))
