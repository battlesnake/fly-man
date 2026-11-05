"""Endpoint and horizon plots from saved sequence forecasts; no new inference."""
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from human_fly.sequence_predictor import ROOT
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
