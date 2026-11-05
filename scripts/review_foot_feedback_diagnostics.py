"""Render the completed representation diagnostics from saved results only."""
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from human_fly.stage0 import sha256


def main():
    root=Path('artifacts/verification/foot-feedback-diagnostics-20261104');root.mkdir(exist_ok=False)
    shutil.copy2(__file__,root/'source.py')
    base=Path('artifacts/verification/foot-features-20261104-v3/report.json')
    original=json.loads(base.read_text());assert original['completed']
    files=[Path('artifacts/verification')/s/'report.json' for s in
        ('foot-history-20261104','foot-sensory-transmission-20261104','dedicated-feedback-transmission-20261104')]
    reports=[json.loads(p.read_text()) for p in files]
    assert all(r['completed'] and r['parent_report_sha256']==sha256(base) for r in reports)
    groups=[('Original graph',original['held_out']),
        ('Current + 20/80 ms graph history',reports[0]['held_out_causal_history']),
        ('Supplied foot signals, added to original inputs',reports[1]['held_out_explicit_foot_channel']),
        ('Supplied foot/balance signals, separate graph pass',reports[2]['held_out_dedicated_mechanical_channel'])]
    fig,axes=plt.subplots(1,2,figsize=(16,8))
    fig.subplots_adjust(left=.14,right=.98,top=.78,bottom=.13,wspace=.18)
    y=np.arange(8)
    for j,(name,scores) in enumerate(groups):
        offset=(j-1.5)*.19
        axes[0].barh(y+offset,scores['r2'],height=.18,label=name)
        axes[1].barh(y+offset,np.asarray(scores['rmse'])/original['held_out']['fitting_mean_rmse'],height=.18,label=name)
    axes[0].set(yticks=y,yticklabels=original['labels'],xlabel='Held-out R²')
    axes[1].set(yticks=y,yticklabels=[],xlabel='RMSE / fitting-mean RMSE')
    axes[0].axvline(0,color='black',lw=.8);axes[1].axvline(1,color='black',lw=.8)
    for ax in axes:ax.grid(axis='x',alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.55,.90),fontsize=10,ncol=2)
    fig.suptitle('Foot-feedback diagnostics · fit training seed 761, check training seed 762\nThe supplied-signal conditions test transmission, not independent prediction or motor recovery.',y=.99,fontsize=14)
    for ext in ('png','svg'):fig.savefig(root/('comparison.'+ext),dpi=140,bbox_inches='tight')
    plt.close(fig)
    rows=[]
    for i,label in enumerate(original['labels']):
        rows.append('<tr><th>'+label+'</th>'+''.join(f'<td>{r["rmse"][i]:.5f}</td>' for _,r in groups)+f'<td>{original["units"][i]}</td></tr>')
    (root/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Human Fly · foot-feedback diagnostics</title><style>body{font:17px/1.6 system-ui;max-width:1500px;margin:2rem auto;padding:1rem}img{width:100%}td,th{padding:.5rem;border-bottom:1px solid #bbb}</style>'
        '<h1>Making current foot motion available to recovery feedback</h1><p>Recent graph history did not improve vertical toe-velocity decoding. '
        'Adding weak measured foot signals to the old sensory logits helped only slightly. A separate mechanics-driven pass through the same frozen fly graph '
        'transmits the supplied signals much more accurately. These are different representation diagnostics, not four walking controllers.</p>'
        '<p>The last two conditions deliberately supply the quantities being decoded. Their scores show transmission of known current measurements; '
        'they do not show inference from independent inputs, physical recovery, or a policy that knows what correction to make.</p>'
        '<img src="comparison.png" alt="All eight foot quantity scores for original, history, additive and dedicated sensory passes">'
        '<p><a href="comparison.svg">Vector figure</a></p><table><tr><th>Physical quantity</th><th>Original RMSE</th><th>History RMSE</th><th>Additive RMSE</th><th>Separate pass RMSE</th><th>Unit</th></tr>'+''.join(rows)+'</table>'
        '<p>All conditions use 964 fitting rows from seed 761 and 699 rows from excluded training seed 762. '
        'No final/development starts or new physics were used. History triples readout dimension; supplied-signal conditions change the information presented to the graph. '
        'The fixed ridge and projection settings were declared before each diagnostic; no diagnostic regression weights were saved as a motor controller.</p>'
        '<p>Original encoder logits have RMS 9.57, with 62.88% beyond magnitude 3 before tanh; additive foot logits have RMS .146. '
        'That supports investigating saturation, but does not isolate the cause of a fall. The separate computation reuses the graph weights and is not biological recurrence.</p>'
        '<ul>'+''.join(f'<li><a href="../{p.parent.name}/report.json">{name} measurements</a></li>' for p,name in zip([base,*files],[g[0] for g in groups]))+'</ul>'
        '<p><a href="../coordinate-authority-20261104/index.html">Physical action responses and loading traces</a></p></html>')
    result={'completed':True,'source_report_hashes':{str(p):sha256(p) for p in [base,*files]},'new_physics':0,'new_fits':0}
    (root/'report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
