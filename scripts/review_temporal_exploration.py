"""Validate and display the frozen temporal exploration diagnostic."""
import argparse
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def make_plot(root,report,manifest):
    indexed={(r['branch'],r['scenario'],r['seed']):r for r in report['rows']}
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    fields=[('prefall_seconds','Pre-fall duration (s)'),('stable_fraction','Stable fraction'),
        ('mean_velocity_error_mps','Mean horizontal velocity error (m/s)'),('noise_step_difference_rms','Command-noise change per step (RMS)'),
        ('activation_step_difference_rms','Muscle activation change per step (RMS)'),
        ('mean_individual_arm_angular_momentum_magnitude','Individual arm momentum magnitudes\n(sum; kg·m²/s)')]
    labels=list(manifest['branches']);colors={'calm':'#167d65','lateral-jab':'#bc4b32'}
    for ax,(key,title) in zip(axes.flat,fields):
        for offset,(scenario,color) in enumerate(colors.items()):
            x=np.arange(len(labels))+(offset-.5)*.24
            groups=[[indexed[branch,scenario,seed][key] for seed in manifest['seeds']] for branch in labels]
            ax.plot(x,[np.mean(g) for g in groups],'o-',color=color,label=scenario)
            for xi,group in zip(x,groups):ax.scatter(np.full(len(group),xi),group,s=15,alpha=.5,color=color)
        ax.set(title=title,xticks=np.arange(len(labels)),xticklabels=labels);ax.grid(alpha=.2)
    axes[0,0].legend();fig.suptitle('Frozen graph · exploration diagnostic only\nMotion statistics stop at first fall; noise/activation statistics include recorded aftermath')
    for suffix in ('png','svg'):fig.savefig(root/('comparison.'+suffix),dpi=150)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--plots-only',action='store_true',help='Redraw plots from completed measurements; no physics or browser rerun')
    p.add_argument('--slug',default='temporal-exploration-20261103')
    args=p.parse_args();root=args.root
    if not args.slug or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in args.slug):p.error('Invalid artifact slug')
    report=json.loads((root/'report.json').read_text());manifest=json.loads((root/'manifest.json').read_text())
    assert report['frozen_weights_exact'] and len(report['rows'])==24
    if args.plots_only:make_plot(root,report,manifest);return
    def run(name,command):
        print(name,flush=True)
        with (root/(name+'.log')).open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    for branch in manifest['branches']:
        for module in ('scripts.validate_balance','scripts.analyze_push_sequence','scripts.analyze_aligned_balance'):
            run(branch+'-'+module.split('.')[-1],[sys.executable,'-u','-B','-m',module,str(root/branch)])
    indexed={(r['branch'],r['scenario'],r['seed']):r for r in report['rows']}
    selected=[];pairs=[]
    for scenario in manifest['scenarios']:
        difference=lambda seed:indexed['temporal',scenario,seed]['prefall_seconds']-indexed['independent',scenario,seed]['prefall_seconds']
        seeds=[max(manifest['seeds'],key=difference),min(manifest['seeds'],key=difference)]
        for seed in dict.fromkeys(seeds):
            for branch in manifest['branches']:
                row=indexed[branch,scenario,seed]
                selected.append({'path':row['path'],'label':f'{branch} exploration · {scenario} · {seed}',
                    'group':'Frozen exploration diagnostic',
                    'reason':f'Selected largest/smallest temporal-minus-independent duration change on these training starts ({difference(seed):+.2f} s). Same frozen graph controller; no learning or selected recovery policy. Complete fall aftermath is retained.'})
                if scenario!='calm':
                    calm=Path(indexed[branch,'calm',seed]['path']);pushed=Path(row['path'])
                    with np.load(calm/'traces.npz') as a,np.load(pushed/'traces.npz') as b:
                        count=70
                        for key in ('qpos','qvel','act'):np.testing.assert_array_equal(a[key][:count+1],b[key][:count+1])
                        for key in ('policy_action','policy_observation','external_wrench'):np.testing.assert_array_equal(a[key][:count],b[key][:count])
                    out=root/'strict-contacts'/f'{branch}-{seed}.json'
                    run(f'strict-contacts-{branch}-{seed}',[sys.executable,'-u','-B','-m','scripts.inspect_recovery_steps',
                        '--calm',str(calm),'--pushed',str(pushed),'--output',str(out),'--zoom','1.1','4.0'])
                    pairs.append({'branch':branch,'seed':seed,'matched_pre_push_decisions':count,'report':str(out)})
    labels=list(manifest['branches']);make_plot(root,report,manifest)
    viewer=Path('artifacts/three-viewer-'+args.slug)
    page=Path('artifacts/temporal-exploration-review-20261103/index.html') if args.slug=='temporal-exploration-20261103' else Path('artifacts/'+args.slug+'-review/index.html')
    page.parent.mkdir(exist_ok=False)
    relative=lambda path:html.escape(os.path.relpath(path,page.parent),quote=True)
    selection=page.parent/'selected-runs.json';selection.write_text(json.dumps(selected,indent=2)+'\n')
    cells=[]
    for branch in labels:
        for scenario,row in report['summary'][branch].items():
            values=(branch,scenario,f'{row["survivors"]}/{row["trials"]}',f'{row["prefall_seconds"]:.2f}',f'{row["stable_fraction"]:.3f}',row['invalid'])
            cells.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
    page.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Human Fly · frozen exploration</title><style>body{font:17px/1.6 system-ui;max-width:1100px;margin:3rem auto;padding:0 1rem;background:#10191f;color:#e0edf4}a{color:#74ddce}td,th{text-align:left;padding:.6rem;border-bottom:1px solid #354650}table{border-collapse:collapse;width:100%}img{width:100%}</style>'
        '<h1>What does temporally coherent exploration change?</h1><p>These runs use the same frozen qualified graph controller. '
        'No training occurred. The stochastic branches share a spatial covariance and marginal command-noise standard deviation of .02; the temporal branch uses correlation .9 between adjacent steps.</p>'
        +('<p>Commands are clipped to [−1, 1] before the muscle sigmoid, matching training. Noise statistics refer to raw commands before clipping.</p>' if manifest.get('physical_command_clipping') else '<p>This original diagnostic passed raw commands directly to the muscle sigmoid. Training clips commands first; this is not an exact physical reproduction of training exploration.</p>')+
        f'<p><a href="{relative(viewer/"index.html")}">Open {len(selected)} selected replays</a> · <a href="{relative(root/"report.json")}">All 24 outcomes</a></p>'
        '<table><tr><th>Exploration</th><th>Scenario</th><th>Survivors</th><th>Mean pre-fall seconds</th><th>Stable fraction</th><th>Invalid</th></tr>'+''.join(cells)+'</table>'
        f'<p><a href="{relative(root/"comparison.svg")}">Vector plot</a></p><img src="{relative(root/"comparison.png")}" alt="Measured physical effects and noise statistics across three frozen-controller exploration conditions">'
        '<p>More arm motion, an earlier contact, or a longer noisy rollout does not establish learned recovery. '
        'Selected pushed/calm prefixes are identical before the force; strict foot-contact audits are linked below. '
        'All learning and final-test claims remain separate.</p><ul>'+''.join(
            f'<li><a href="{relative(row["report"])}">{row["branch"]}, start {row["seed"]}: strict contact comparison</a></li>' for row in pairs)+'</ul></html>')
    run('viewer-build',['npm','run','build','--prefix','web/viewer'])
    run('viewer-export',[sys.executable,'-u','-B','-m','human_fly.three_export','--runs',str(selection),
        '--output',str(viewer),'--body','full','--hide-tendons','--review',str(page)])
    run('browser-check',['node','scripts/check_fullbody_viewer.mjs',str(viewer)])
    (root/'review-complete.json').write_text(json.dumps({'completed':True,'viewer':str(viewer),'review':str(page),
        'selected_runs':len(selected),'strict_contact_pairs':pairs,'scope':report['scope']},indent=2)+'\n')


if __name__=='__main__':main()
