"""Summarize completed local physical responses, with all signs/states retained."""
import html
import json
import os
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from human_fly.stage0 import sha256

ROOT=Path('artifacts/verification/coordinate-authority-20261104')


def main():
    report=json.loads((ROOT/'report.json').read_text());manifest=json.loads((ROOT/'manifest.json').read_text())
    assert report['completed'] and report['branches']==205 and report['independent_zero_continuation_exact']
    assert report['all_prefix_starts_exact'] and report['frozen_weights_exact']
    assert not (ROOT/'failure.json').exists()
    shutil.copy2(__file__,ROOT/'review-source.py')
    rows=[r for r in report['rows'] if r['variant']!='zero-repeat']
    indexed={(r['template'],r['variant']):r for r in rows};assert len(indexed)==204
    names=[v[0] for v in manifest['variants'][1:]]
    templates=[t['id'] for t in manifest['templates']]
    labels=[f"case {t['case']} · {t['prefix_steps']*.02:.1f}s" for t in manifest['templates']]
    xticks=[f'{i+1}{sign}' for i in range(8) for sign in ('+','−')]
    def grid(sample,field,side=None):
        result=np.full((12,16),np.nan)
        for i,template in enumerate(templates):
            base=indexed[template,'zero']['samples'].get(str(sample))
            if base is None:continue
            for j,name in enumerate(names):
                value=indexed[template,name]['samples'].get(str(sample))
                if value is None:continue
                if field=='toe_clearance_m':a,b=[s['feet'][side][field] for s in (value,base)]
                elif field in ('toe_x','toe_y'):
                    axis=0 if field=='toe_x' else 1
                    a,b=[s['feet'][side]['toe_relative_com_m'][axis] for s in (value,base)]
                else:a,b=value[field],base[field]
                result[i,j]=a-b
        return result
    def panel(ax,values,title,units):
        bound=float(np.nanmax(np.abs(values))) if np.isfinite(values).any() else 1.
        image=ax.imshow(values,aspect='auto',cmap='coolwarm',vmin=-max(bound,1e-9),vmax=max(bound,1e-9))
        ax.set(title=title,xticks=np.arange(16),xticklabels=xticks,yticks=np.arange(12),yticklabels=labels)
        ax.tick_params(labelsize=8);ax.set_xlabel('Individual coefficient (+.04 or −.04)')
        plt.colorbar(image,ax=ax,label=units,shrink=.8)
    fig,axes=plt.subplots(2,3,figsize=(19,10),layout='constrained')
    for i,side in enumerate(('r','l')):
        for j,sample in enumerate((5,10,20)):
            panel(axes[i,j],100*grid(sample,'toe_clearance_m',side),f'{side.upper()} toe clearance, {sample*.02:.2f}s after takeover','Change from zero correction (cm)')
    fig.suptitle('Local foot-clearance response · frozen graph with bounded individual mode offsets\nMatched state for each branch; no controller learning or recovery test')
    for ext in ('png','svg'):fig.savefig(ROOT/('clearance-response.'+ext),dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    for i,side in enumerate(('r','l')):
        for j,axis in enumerate(('x','y')):
            panel(axes[i,j],100*grid(20,'toe_'+axis,side),f'{side.upper()} toe relative to COM, {axis.upper()}, after .40s','Change from zero correction (cm)')
    fig.suptitle('Foot-placement response relative to moving COM · individual modes only')
    for ext in ('png','svg'):fig.savefig(ROOT/('placement-response.'+ext),dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for ax,field,title,units in zip(axes,('velocity_error_mps','angular_momentum_magnitude'),
            ('Horizontal COM velocity-error magnitude','Net angular-momentum magnitude'),('Change (m/s)','Change (kg·m²/s)')):
        panel(ax,grid(20,field),title+' after .40s',units)
    fig.suptitle('Whole-body responses can accompany foot motion\nTemporary angular momentum need not be zero; these are not recovery scores')
    for ext in ('png','svg'):fig.savefig(ROOT/('momentum-response.'+ext),dpi=150)
    plt.close(fig)
    responses=[]
    for template in templates:
        baseline=indexed[template,'zero'];group=[]
        with np.load(Path(baseline['path'])/'traces.npz') as a:base_act=a['act'].copy()
        for name in names:
            row=indexed[template,name];path=Path(row['path'])/'traces.npz';assert sha256(path)==row['trace_sha256']
            with np.load(path) as a:
                count=min(len(a['act']),len(base_act))
                activation_rms=float(np.sqrt(np.mean((a['act'][:count]-base_act[:count])**2)))
            group.append({'variant':name,'activation_difference_rms':activation_rms,'physical_fall':row['physical_fall'],
                'measurement_path':str(Path(row['path'])/'measurements.json')})
        feet={}
        for side in ('r','l'):
            i=templates.index(template);values=grid(20,'toe_clearance_m',side)[i]*100
            finite=values[np.isfinite(values)]
            feet[side]={'initial_toe_clearance_cm':baseline['samples']['0']['feet'][side]['toe_clearance_m']*100,
                'initial_load_newtons':baseline['samples']['0']['feet'][side]['total_normal_load_newtons'],
                'minimum_clearance_change_cm':float(finite.min()) if len(finite) else None,
                'maximum_clearance_change_cm':float(finite.max()) if len(finite) else None,
                'complete_comparisons':int(len(finite))}
        responses.append({'template':template,'feet':feet,'variants':group})
    summary={'completed':True,'report_sha256':sha256(ROOT/'report.json'),'responses':responses,
        'physical_falls':sum(bool(r['physical_fall']) for r in rows),'numerical_failures':sum(r['invalid'] is not None for r in rows),
        'scope':'Finite individual interventions over .4s; no global controllability, safe combination, learned recovery or model selection claim.'}
    (ROOT/'response-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    table=[]
    for row in responses:
        for side,f in row['feet'].items():
            values=(row['template'],side.upper(),f"{f['initial_toe_clearance_cm']:.2f}",f"{f['initial_load_newtons']:.1f}",
                f"{f['minimum_clearance_change_cm']:.2f}" if f['minimum_clearance_change_cm'] is not None else 'censored',
                f"{f['maximum_clearance_change_cm']:.2f}" if f['maximum_clearance_change_cm'] is not None else 'censored',f['complete_comparisons'])
            table.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
    (ROOT/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Human Fly · local correction authority</title><style>body{font:17px/1.6 system-ui;max-width:1400px;margin:2rem auto;padding:0 1rem;background:#10191f;color:#e0edf4}a{color:#74ddce}td,th{padding:.5rem;border-bottom:1px solid #354650}img{width:100%}</style>'
        '<h1>Can these correction directions move the recovering foot?</h1><p>Each matched state receives zero correction or one of eight coefficients held at +.04 or −.04 for .40 seconds. '
        'The frozen fly graph continues ordinary feedback; no planner acts after initialization. All twelve starts come from qualified training trajectories. No learning or action selection occurred.</p>'
        f'<p>204 branches plus one exactly reproduced zero branch. Physical falls: {summary["physical_falls"]}; numerical failures: {summary["numerical_failures"]}. '
        'Kinematics are current; contact loads are from the preceding 2 ms solver tick. Missing later samples are censored, never filled with a guessed target.</p>'
        '<p><a href="response-summary.json">Response summary and per-branch measurements</a> · <a href="report.json">All recorded sample values</a> · <a href="spec.md">Prospective protocol</a></p>'
        '<table><tr><th>State</th><th>Foot</th><th>Initial toe gap, cm</th><th>Initial load, N</th><th>Minimum gap change, cm</th><th>Maximum gap change, cm</th><th>Complete branches</th></tr>'+''.join(table)+'</table>'
        +''.join(f'<p><a href="{name}.svg">Vector plot</a></p><img src="{name}.png" alt="{label}">' for name,label in (
            ('clearance-response','Toe-clearance differences after individual corrections'),('placement-response','Toe placement changes relative to COM'),('momentum-response','Changes in linear and angular momentum errors')))+
        '<p>Response depends on gait phase and contact state. A lifted or displaced foot does not establish sustained recovery; individual mode responses do not establish safe combined actions or an accurate dynamics model. '
        'This audit also does not establish whether the fixed graph features can choose the appropriate correction.</p></html>')
    print(json.dumps({k:v for k,v in summary.items() if k!='responses'}),flush=True)


if __name__=='__main__':main()
