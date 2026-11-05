"""Display all eight completed frozen coordinate probes, without rerunning physics."""
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root=Path('artifacts/verification/coordinate-temporal-exploration-20261104')
    report=json.loads((root/'report.json').read_text())
    assert report['engineering_passed'] and report['frozen_weights_exact'] and len(report['rows'])==8
    page=Path('artifacts/coordinate-temporal-exploration-20261104-review/index.html')
    page.parent.mkdir(parents=True,exist_ok=False)
    viewer=Path('artifacts/three-viewer-coordinate-temporal-exploration-20261104')
    rows=report['rows'];selected=[];cells=[]
    for row in rows:
        selected.append({'path':row['path'],'label':f"Frozen {row['branch']} noise · {row['scenario']} · {row['seed']}",
            'group':'All eight training-only exploration probes',
            'reason':'No optimizer or learned recovery. Same frozen graph and matched initial state. '+
                (f"Physical fall at {row['prefall_seconds']:.2f}s, with recorded aftermath." if row['physical_fall'] else 'Survives the 16-second recording.')})
        cells.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in (row['branch'],row['scenario'],row['seed'],
            f"{row['prefall_seconds']:.2f}",f"{row['stable_fraction']:.3f}",f"{row['noise_lag_one_correlation']:.3f}"))+'</tr>')
    selection=page.parent/'selected-runs.json';selection.write_text(json.dumps(selected,indent=2)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    fields=(('prefall_seconds','Pre-fall duration (s)'),('stable_fraction','Stable fraction before fall'),
            ('noise_step_difference_rms','Coefficient change per step (RMS)'),('activation_step_difference_rms','Muscle activation change per step (RMS)'))
    for ax,(key,title) in zip(axes.flat,fields):
        for scenario,color in (('calm','#167d65'),('lateral-jab','#bc4b32')):
            for seed in (761,762):
                group=[next(r for r in rows if r['branch']==branch and r['scenario']==scenario and r['seed']==seed) for branch in ('independent','temporal')]
                ax.plot([0,1],[r[key] for r in group],'o-',color=color,alpha=.7,label=scenario if seed==761 else None)
        ax.set(title=title,xticks=[0,1],xticklabels=['Independent','Temporal ρ=.9']);ax.grid(alpha=.2)
    axes[0,0].legend();fig.suptitle('Frozen exploration: persistence increased; recovery did not improve')
    fig.savefig(root/'comparison.png',dpi=150);fig.savefig(root/'comparison.svg');plt.close(fig)
    link=lambda path:html.escape(os.path.relpath(path,page.parent),quote=True)
    page.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Frozen coordinate exploration</title><style>body{font:17px/1.6 system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;background:#10191f;color:#e0edf4}a{color:#74ddce}td,th{padding:.6rem;border-bottom:1px solid #354650}img{width:100%}</style>'
        '<h1>What does persistent exploration do?</h1><p>All eight runs use the same frozen fly graph. No learning occurred. '
        'Both branches use eight raw coefficients with stationary standard deviation .02 and the same bounded muscle transform. '
        'Temporal exploration carries noise between decisions with correlation .9. The critic is not used in this diagnostic.</p>'
        '<p>Calm survival falls from 2/2 to 1/2; both lateral conditions fall in 2/2 trials. More persistent noise does not itself improve balance. '
        'These are training starts, and neither correlation nor amplitude is selected using survival.</p>'
        f'<p><a href="{link(viewer/"index.html")}">All eight interactive replays and falls</a> · <a href="{link(root/"report.json")}">Measured results</a></p>'
        '<table><tr><th>Noise</th><th>Scenario</th><th>Start</th><th>Pre-fall seconds</th><th>Stable fraction</th><th>Noise lag correlation</th></tr>'+''.join(cells)+'</table>'
        f'<img src="{link(root/"comparison.png")}" alt="Paired physical duration, stability, coefficient change and muscle activation change">'
        '<p>Motion summaries stop at first fall; coefficient and activation summaries include available aftermath. '
        'Initial states and saved random draws/physical actions reproduce exactly. No extra-step or learned-recovery claim.</p></html>')
    for name,command in (
        ('build',['npm','run','build','--prefix','web/viewer']),
        ('export',[sys.executable,'-u','-B','-m','human_fly.three_export','--runs',str(selection),'--output',str(viewer),'--body','full','--hide-tendons','--review',str(page)]),
        ('browser',['node','scripts/check_fullbody_viewer.mjs',str(viewer)])):
        with (root/('review-'+name+'.log')).open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert json.loads((viewer/'browser-check.json').read_text())['passed']
    (root/'review-complete.json').write_text(json.dumps({'completed':True,'viewer':str(viewer),'review':str(page),
        'runs':8,'scope':'All frozen training probes; no new physics or learning.'},indent=2)+'\n')


if __name__=='__main__':main()
