"""Inspect complete longer observations without changing selection or old results."""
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


def main():
    root=Path('artifacts/verification/late-recovery-endurance-20261103')
    report=json.loads((root/'report.json').read_text());assert report['completed'] and len(report['rows'])==40
    assert all(r['common_prefix_exact'] for r in report['rows'])
    review=Path('artifacts/late-recovery-endurance-20261103-review');review.mkdir(parents=True,exist_ok=False)
    viewer=Path('artifacts/three-viewer-late-recovery-endurance-20261103')
    def run(name,command):
        print(name,flush=True)
        with (root/(name+'.log')).open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    for who in ('readout','original'):
        for module in ('validate_balance','analyze_push_sequence','analyze_aligned_balance'):
            run(who+'-'+module,[sys.executable,'-u','-B','-m','scripts.'+module,str(root/who)])
    indexed={(r['controller'],r['scenario'],r['seed']):r for r in report['rows']}
    identity=[]
    for seed in range(110,120):
        with np.load(Path(indexed['readout','calm',seed]['path'])/'traces.npz') as a,np.load(Path(indexed['original','calm',seed]['path'])/'traces.npz') as b:
            for key in ('qpos','qvel','act','policy_action','state_time','integration_state'):
                np.testing.assert_array_equal(a[key],b[key])
            np.testing.assert_array_equal(a['policy_observation'][:,:3601],b['policy_observation'])
            assert np.all(a['impact_gate']==0.)
        identity.append({'seed':seed,'full_recording_exact':True,'impact_cue_zero':True})
    (root/'long-calm-identity.json').write_text(json.dumps({'passed':True,'rows':identity},indent=2)+'\n')
    pushed=[r for r in report['rows'] if r['controller']=='readout' and r['scenario']=='back-shove']
    chosen={111:['User-reported delayed failure']}
    def choose(row,why):chosen.setdefault(row['seed'],[]).append(why)
    late=[r for r in pushed if r['late_fall']]
    if late:choose(min(late,key=lambda r:r['pre_fall_seconds']),'Earliest pushed fall after passing the original 16 s horizon')
    survivors=[r for r in pushed if r['survived_30s']]
    if survivors:choose(max(survivors,key=lambda r:r['final_stable_tail_seconds']),'Longest final stable interval among 30 s pushed survivors')
    difference=lambda r:r['pre_fall_seconds']-indexed['original','back-shove',r['seed']]['pre_fall_seconds']
    choose(min(pushed,key=difference),'Largest readout-minus-original duration loss')
    choose(max(pushed,key=difference),'Largest readout-minus-original duration gain')
    selection=[]
    labels={'readout':'Qualified supervised readout','original':'Original 300k'}
    for seed,reasons in chosen.items():
        for who,scenario in (('readout','back-shove'),('original','back-shove'),('readout','calm')):
            r=indexed[who,scenario,seed]
            end=f"Fall at {r['pre_fall_seconds']:.2f} s." if r['physical_fall'] else 'No fall through 30 s.'
            tail=f" {r['recorded_seconds']-r['pre_fall_seconds']:.2f} s of aftermath." if r['physical_fall'] else f" Final continuous balance interval {r['final_stable_tail_seconds']:.2f} s."
            if r['invalid_transition']:tail+=' Simulator-invalid tail is incomplete.'
            selection.append({'path':r['path'],'label':f'{labels[who]} · {scenario} · {seed}',
                'group':'30-second endurance diagnostic',
                'reason':'; '.join(reasons)+'. Exact original-recording prefix verified. '+end+tail+' No new learning, promotion or extra-step claim.'})
    (review/'selected-runs.json').write_text(json.dumps(selection,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,scenario in zip(axes,('calm','back-shove')):
        for who,shift,color in (('original',-.12,'#298b78'),('readout',.12,'#bb4a35')):
            rows=[indexed[who,scenario,seed] for seed in range(110,120)]
            ax.scatter([r['seed']+shift for r in rows],[r['pre_fall_seconds'] for r in rows],label=labels[who],color=color)
            for r in rows:
                if r['survived_30s']:ax.annotate('+',(r['seed']+shift,30),xytext=(0,5),textcoords='offset points',ha='center',color=color)
        ax.axhline(16,color='grey',ls='--',label='Old observation horizon');ax.set_title(scenario)
        ax.set_xlabel('Existing development start');ax.set_xticks(range(110,120));ax.grid(alpha=.2)
    axes[0].set_ylabel('First fall or observation limit (s)');axes[0].legend(fontsize=8)
    fig.suptitle('Longer observation of unchanged controllers · + means no fall through 30 s')
    fig.tight_layout();fig.savefig(review/'durations.png',dpi=150);fig.savefig(review/'durations.svg');plt.close(fig)
    def link(path):return html.escape(os.path.relpath(path,review),quote=True)
    rows=[]
    for who in ('original','readout'):
        for scenario,s in report['summary'][who].items():
            rows.append(f'<tr><td>{labels[who]}</td><td>{scenario}</td><td>{s["survived_16s"]}/10</td><td>{s["survived_30s"]}/10</td><td>{s["late_fall"]}</td><td>{s["survivors_with_two_second_stable_tail"]}/10</td><td>{s["invalid"]}</td></tr>')
    (review/'index.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Late recovery and endurance</title><style>:root{{color-scheme:dark;font:16px/1.5 system-ui;background:#10171c;color:#e0e9eb}}body{{max-width:1200px;margin:auto;padding:24px}}a{{color:#91d7d4}}img{{width:100%}}table{{border-collapse:collapse}}td,th{{padding:10px;border-bottom:1px solid #44606b}}.scroll{{overflow-x:auto}}</style>
<h1>What happens after the apparent recovery?</h1><p><a href="{link(viewer/'index.html')}">Open the {len(selection)} selected interactive replays</a> · <a href="{link(root/'report.json')}">All 40 results</a></p>
<p>The same existing development starts and controllers now run for up to 30 seconds. Every common physical/action prefix matches its original 16-second recording exactly. All ten complete calm trajectories also match exactly between controllers. The back shove remains 20 N for half a second, ending at 1.5 seconds. No model was trained or selected by this check.</p>
<div class="scroll"><table><thead><tr><th>Controller</th><th>Condition</th><th>Survive 16 s</th><th>Survive 30 s</th><th>Falls after 16 s</th><th>30 s survivor with ≥2 s stable tail</th><th>Invalid</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>Survival and sustained balance are separate. The last column about stability uses the existing diagnostic band; it does not prove stability under arbitrary disturbances. Original 16-second results remain preserved.</p>
<img src="durations.png" alt="All matched first-fall times and 30-second observation limits">
<p>Selected replays include the user's #111, late failures, the longest final stable interval and the largest matched duration gain/loss. Their matched calm motion is included. Available fall aftermath is preserved and any simulator-invalid truncation is explicit.</p>
<p><a href="{link(Path('artifacts/verification/delayed-recovery-gate-20261103/late-feedback.png'))}">Recorded correction and balance in #111/#114</a> · <a href="{link(Path('artifacts/verification/toe-clearance-20261103-v2/index.html'))}">Toe/heel clearance audit</a></p></html>''')
    run('export-viewer',[sys.executable,'-u','-B','-m','human_fly.three_export','--runs',str(review/'selected-runs.json'),
        '--output',str(viewer),'--body','full','--hide-tendons','--review',str(review/'index.html')])
    run('browser-viewer',['node','scripts/check_fullbody_viewer.mjs',str(viewer)])
    check=json.loads((viewer/'browser-check.json').read_text());assert check['passed']
    (root/'review-complete.json').write_text(json.dumps({'completed':True,'runs':len(selection),
        'viewer':str(viewer/'index.html'),'review':str(review/'index.html'),
        'scope':'Actual viewer browser checks and saved-force/contact analyses. Static summary page not separately browser-tested.'},indent=2)+'\n')


if __name__=='__main__':main()
