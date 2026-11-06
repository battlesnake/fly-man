"""Saved paired survival plots and selected full-fall mechanics replays."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from human_fly.common_evaluation import CONDITIONS, clustered_summary, schedule
from human_fly.common_review_batch import completed_case, completed_endpoint, digest

ROOT = Path('artifacts/repertoire/common-students-20261106')
MATRIX = Path('artifacts/verification/common-native-review-20261106/cases.json')
LABELS = {'graph': 'Fly graph', 'mlp': 'MLP control', 'gru': 'Recurrent control'}
COLORS = {'graph': '#55baa5', 'mlp': '#dc8d45', 'gru': '#8d8bd2'}


def read_review(training):
    spec, endpoint, _ = completed_endpoint(training, ROOT/'campaign.json')
    folder = training.parent/'development'
    report = json.loads((folder/'report.json').read_text())
    identity = json.loads((folder/'identity.json').read_text())
    if (folder/'failure.json').exists() or not report['complete'] or report['completed_cases'] != 500:
        raise ValueError('Only complete, nonfailed 500-case reviews can be compared')
    assert report['identity'] == identity and identity['checkpoint_sha256'] == endpoint['checkpoint_sha256']
    assert identity['cases_sha256'] == digest(MATRIX) and identity['run'] == endpoint['run']
    matrix = json.loads(MATRIX.read_text())['cases']
    rows = [completed_case(folder/'cases'/case['id'], case, identity) for case in matrix]
    return dict(folder=folder, endpoint=endpoint, report=report, rows=rows,
                config=spec['runs'][endpoint['run']], by_id={r['case']['id']: r for r in rows})


def select_cases(reviews):
    selected = {}
    for condition in CONDITIONS:
        candidates = [(r['case']['id'], run, r) for run, review in reviews.items()
                      for r in review['rows'] if r['case']['condition'] == condition]
        survivors = sorted((cid, run) for cid, run, r in candidates if not r['outcome']['event'])
        if survivors:
            selected.setdefault(survivors[0][0], []).append('first 30-second survivor across models')
        falls = sorted(((-r['outcome']['time'], cid, run) for cid, run, r in candidates
                        if r['outcome']['reason'] == 'physical_fall'))
        if falls:
            selected.setdefault(falls[0][1], []).append('longest observed physical fall across models')
    invalid = sorted(r['case']['id'] for review in reviews.values() for r in review['rows'] if r['invalid'] is not None)
    if invalid:
        selected.setdefault(invalid[0], []).append('first numerical or actor invalid case')
    return selected


def clip_for(run, review, case_id, output):
    row = review['by_id'][case_id]
    folder = review['folder']/'cases'/case_id
    with np.load(folder/'traces.npz') as data:
        time = data['time'].copy(); points = data['model_markers'].copy(); names = data['marker_names'].tolist()
        force = data['force'].reshape(-1, 3)
        assert len(time) == len(force)+1
        np.testing.assert_allclose(force.sum(0)*.02, row['applied_impulse_Ns'], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(data['foot_load_time'], time[1:]-.002, atol=1e-8, rtol=0)
        _, bodies = schedule(row['case'])
        anchors = np.stack([points[i, names.index(bodies[min(i,len(bodies)-1)]
                            if bodies[min(i,len(bodies)-1)].startswith('humerus_') else 'sternum')]
                            for i in range(len(time))])
        # Force is the command over [time[i], time[i]+20 ms). The final frame has no following interval.
        forces = np.vstack([force, np.zeros((1,3))])
        load = [[None, None]] + data['foot_load'].tolist()
        mechanics = dict(com=data['com'].tolist(), velocity=data['com_velocity'].tolist(),
                         angular=data['angular_momentum'].tolist(), feet=data['foot_positions'].tolist(),
                         clearance=data['toe_heel_clearance'].tolist(), force=forces.tolist(),
                         forceOrigin=anchors.tolist(), load=load)
    kind = run.split('-')[0]
    return dict(category=LABELS[kind], source_name=f'{case_id} · source {row["case"]["source_seed"]}/{row["case"]["source_index"]}',
                run=run, caseId=case_id, time=time.tolist(), dt=.02, names=names,
                target=points.tolist(), model=points.tolist(), mechanics=mechanics,
                passed=not row['outcome']['event'], fallTime=row['first_failure_time'],
                successLabel='Reached 30 s without a failure', failureLabel=row['outcome']['reason'].replace('_',' '),
                controlLabel=f'{LABELS[kind]}; no teacher clock/reference or assistance. Forward progress {row["forward_progress_m"]:.2f} m.',
                report=os.path.relpath(folder/'metrics.json', output))


def figures(reviews, output):
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.7), sharey=True, layout='constrained')
    for axis, condition in zip(axes, CONDITIONS):
        for run, review in reviews.items():
            kind = run.split('-')[0]
            summary = review['report']['conditions'][condition]
            curve = summary['survival']['curve']
            axis.step([0]+[r['time'] for r in curve]+[30], [1]+[r['survival'] for r in curve]+[curve[-1]['survival']],
                      where='post', label=LABELS[kind], color=COLORS[kind])
        axis.set(title=condition, xlabel='Seconds', xlim=(0,30), ylim=(0,1.03));axis.grid(alpha=.2)
    axes[0].set_ylabel('Failure-free survival'); axes[-1].legend(loc='upper right', fontsize=8)
    fig.suptitle('100 paired cases per condition · numerical invalids are adverse events · one training seed')
    fig.savefig(output/'survival.png', dpi=160);fig.savefig(output/'survival.svg');plt.close(fig)
    metrics = [('restricted_mean_seconds','Restricted mean failure-free time (s)'),
               ('forward_progress_m','Forward progress through task endpoint (m)'),
               ('mean_com_velocity_error_m_s','COM velocity error (m/s)')]
    fig, axes = plt.subplots(1,3,figsize=(15,4.4),layout='constrained')
    for axis, (key,label) in zip(axes, metrics):
        for offset,(run,review) in enumerate(reviews.items()):
            kind=run.split('-')[0]; estimates=[review['report']['conditions'][c]['estimates'][key] for c in CONDITIONS]
            mean=np.array([e['mean'] for e in estimates]);bounds=np.array([e['cluster_percentile_95'] for e in estimates])
            x=np.arange(5)+(offset-(len(reviews)-1)/2)*.2
            axis.errorbar(x,mean,yerr=np.maximum(0,np.stack([mean-bounds[:,0],bounds[:,1]-mean])),fmt='o',capsize=3,
                          color=COLORS[kind],label=LABELS[kind])
        axis.set(xticks=np.arange(5),xticklabels=CONDITIONS,ylabel=label);axis.grid(axis='y',alpha=.2)
    axes[-1].legend(fontsize=8)
    fig.suptitle('95% source-cluster bootstrap intervals · 10 source families · longer survival is not established recovery')
    fig.savefig(output/'outcomes.png',dpi=160);fig.savefig(output/'outcomes.svg');plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Comparison output must stay in the campaign')
    reviews={}
    for training in args.training:
        review=read_review(training);run=review['endpoint']['run']
        if run in reviews:raise ValueError('Duplicate model')
        reviews[run]=review
    assert len(reviews)>=2
    assert len({run.split('-')[1] for run in reviews})==1 and len({run.split('-')[2] for run in reviews})==1
    args.output.mkdir(parents=True,exist_ok=False)
    pairs={}
    for left,right in combinations(reviews,2):
        pairs[left+' minus '+right]={c:clustered_summary([r for r in reviews[left]['rows'] if r['case']['condition']==c],
                                                       reference=[r for r in reviews[right]['rows'] if r['case']['condition']==c]) for c in CONDITIONS}
    (args.output/'paired-differences.json').write_text(json.dumps(pairs,indent=2)+'\n')
    figures(reviews,args.output)
    selected=select_cases(reviews)
    clips=[clip_for(run,review,case_id,args.output) for case_id in selected for run,review in reviews.items()]
    for clip in clips:assert (args.output/clip['report']).resolve().is_file()
    subprocess.run(['web/viewer/node_modules/.bin/esbuild','web/viewer/mocap.js','--bundle','--format=iife',
                    '--target=chrome110','--minify','--outfile='+str(args.output/'viewer.js')],check=True)
    columns=''.join(f'<th>{LABELS[r.split("-")[0]]}</th>' for r in reviews)
    table=''
    for condition in CONDITIONS:
        cells=[]
        for review in reviews.values():
            s=review['report']['conditions'][condition];m=s['estimates']['restricted_mean_seconds']
            cells.append(f'<td>{s["survivors"]}/100 at 30 s; {s["invalid_trials"]} invalid<br>mean {m["mean"]:.2f} s [{m["cluster_percentile_95"][0]:.2f}, {m["cluster_percentile_95"][1]:.2f}]</td>')
        table+=f'<tr><th>{condition}</th>'+''.join(cells)+'</tr>'
    charts=''.join('<svg'+(args.output/name).read_text().split('<svg',1)[1].split('</svg>')[0]+'</svg>'
                   for name in ('survival.svg','outcomes.svg'))
    page=Path('web/viewer/common-review.html').read_text()
    replacements=dict(TITLE=f'Matched physical students · {next(iter(reviews)).split("-")[1]} rows · seed {next(iter(reviews)).split("-")[2]}',
                      TABLE=f'<table><thead><tr><th>Condition</th>{columns}</tr></thead><tbody>{table}</tbody></table>',
                      CHARTS=charts,DATA=json.dumps(dict(kind='physical',clips=clips),separators=(',',':')).replace('</','<\\/'),
                      BUNDLE=(args.output/'viewer.js').read_text())
    for key,value in replacements.items():page=page.replace('__'+key+'__',value)
    (args.output/'index.html').write_text(page)
    receipt=dict(completed=True,clips=len(clips),selection=selected,new_physical_decisions=0,actor_inference=0,
                 source_reports={str(r['folder']/'report.json'):digest(r['folder']/'report.json') for r in reviews.values()},
                 source_sha256={p:digest(p) for p in ('scripts/build_common_student_review.py','web/viewer/mocap.js','web/viewer/mechanics.js','web/viewer/common-review.html','ops/common-student-comparison-viewer-20261106.md')},
                 clip_cases=[dict(run=c['run'],case=c['caseId'],survived=c['passed'],fall_time=c['fallTime']) for c in clips],
                 scope='Selected matched development replays; all 500 cases per model determine metrics; one training seed, no promotion.')
    (args.output/'build.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(completed=True,clips=len(clips),output=str(args.output))),flush=True)


if __name__=='__main__':main()
