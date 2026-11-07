"""Saved mobility command/state displays; no actor loading or native integration."""
import argparse
import html
import json
import os
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from human_fly.mobility_evaluation import PLAN, require_complete
from human_fly.mobility_review_plan import FAMILIES
from human_fly.mobility_review_reporting import completed_case, summarize
from human_fly.mobility_run import ROOT, load_spec
from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest
from scripts.build_common_student_review import clip_for
from scripts.review_mobility import QUAL as RUNNER, NATIVE, checked_qualification

QUAL=Path('artifacts/verification/mobility-review-viewer-20261107')
SOURCES=('scripts/build_mobility_review.py','scripts/qualify_mobility_review_viewer.py',
    'tests/test_mobility_review_viewer.py','web/viewer/mobility-review.html',
    'web/viewer/mobility-commands.mjs','web/viewer/mobility-commands.test.mjs',
    'web/viewer/mobility-mechanics.js','web/viewer/build-mobility.mjs',
    'web/viewer/mechanics.js','web/viewer/mocap.js','scripts/check_mobility_preview.mjs',
    'scripts/build_common_student_review.py','ops/mobility-review-viewer-20261107.md')


def align_commands(time, velocity, post_time):
    time=np.asarray(time);velocity=np.asarray(velocity).reshape(-1,2);post_time=np.asarray(post_time)
    if len(time)!=len(velocity)+1 or len(post_time)!=len(velocity):raise ValueError('Command/state lengths differ')
    if not np.isfinite(velocity).all() or not np.isfinite(time).all():raise ValueError('Nonfinite saved commands/time')
    np.testing.assert_allclose(time[0],0.,atol=1e-8,rtol=0)
    np.testing.assert_allclose(time[1:],post_time,atol=1e-8,rtol=0)
    np.testing.assert_allclose(np.diff(time),.02,atol=1e-8,rtol=0)
    return [None]+np.column_stack([velocity,np.zeros(len(velocity))]).tolist()


def enrich_clip(clip, velocity, post_time, *, evidence):
    clip['executedCommands']=align_commands(clip['time'],velocity,post_time)
    p=np.asarray(clip['model']);names=clip['names']
    hip=p[:,names.index('femur_l'),:2]-p[:,names.index('femur_r'),:2]
    valid=np.linalg.norm(hip,axis=1)>1e-6
    heading=np.unwrap(np.arctan2(hip[valid,1],hip[valid,0])-np.pi/2)
    values=iter(heading.tolist());clip['heading']=[next(values) if v else None for v in valid]
    clip['commandEvidence']=evidence
    return clip


def mobility_clip(review, case_id, output):
    row=review['by_id'][case_id];folder=review['folder']/'cases'/case_id
    clip=clip_for('graph',review,case_id,output)
    with np.load(folder/'commands.npz',allow_pickle=False) as commands:
        enrich_clip(clip,commands['executed_velocity'],commands['post_step_time'],evidence='Recorded executed commands')
    clip.update(category=row['case']['mobility_family'],report=os.path.relpath(folder/'mobility-metrics.json',output),
        passed=bool(row['mobility_metrics']['acquisition']['acquisition_success']),
        successLabel='Reached30s and met acquisition tracking criteria',
        failureLabel='Acquisition criteria not met; '+row['outcome']['reason'],
        controlLabel='Fly graph, world-axis velocity requests. Full recorded fall tails are display only; no teacher or root assistance.')
    return clip


def select_cases(rows):
    selected={}
    for family in FAMILIES:
        subset=[r for r in rows if r['case']['mobility_family']==family]
        categories=[('first acquisition success',sorted(r['case']['id'] for r in subset if r['mobility_metrics']['acquisition']['acquisition_success'])),
            ('longest fall',[cid for _,cid in sorted((-r['outcome']['time'],r['case']['id']) for r in subset if r['first_failure_time'] is not None)]),
            ('first invalid',sorted(r['case']['id'] for r in subset if r['invalid'] is not None))]
        for reason,ids in categories:
            if ids:selected.setdefault(ids[0],[]).append(reason)
        if subset and not any(r['case']['id'] in selected for r in subset):selected[sorted(r['case']['id'] for r in subset)[0]]=['first case']
    return dict(sorted(selected.items()))


def read_review():
    load_spec(ROOT/'spec.json');checked_qualification(QUAL);checked_qualification(RUNNER);checked_qualification(NATIVE)
    folder=ROOT/'development';report=json.loads((folder/'report.json').read_text());identity=json.loads((folder/'identity.json').read_text())
    if ((folder/'failure.json').exists() or report.get('complete') is not True or report.get('completed_cases')!=600
        or report.get('target_cases')!=600 or report.get('teacher_queries')!=0 or report.get('identity')!=identity):
        raise ValueError('Require complete nonfailed600-case review')
    training=Path(identity['training'])
    if training.parent.resolve()!=(ROOT/'segments').resolve() or (training/'failure.json').exists():raise ValueError('Foreign or failed endpoint')
    endpoint=json.loads((training/'result.json').read_text())
    require_complete(endpoint,json.loads((training/'verified.json').read_text()),spec_sha=digest(ROOT/'spec.json'),result_sha=digest(training/'result.json'))
    if identity['checkpoint_sha256']!=endpoint['checkpoint_artifacts']['learner.pt'] or digest(training/'learner.pt')!=identity['checkpoint_sha256']:raise ValueError('Changed endpoint')
    for key,source in [('spec_sha256',ROOT/'spec.json'),('cases_sha256',PLAN/'cases.json'),
        ('runner_qualification_sha256',RUNNER/'report.json'),('native_qualification_sha256',NATIVE/'report.json'),('viewer_qualification_sha256',QUAL/'report.json')]:
        if identity[key]!=digest(source):raise ValueError(f'Changed identity {key}')
    for p,h in identity['source_sha256'].items():
        if digest(p)!=h:raise ValueError(f'Changed source {p}')
    cases=json.loads((PLAN/'cases.json').read_text())['cases']
    rows=[completed_case(folder/'cases'/c['id'],c,identity) for c in cases]
    summaries=summarize(rows,cases)
    for k,v in summaries.items():
        if report[k]!=v:raise ValueError('Saved summaries changed')
    return dict(folder=folder,rows=rows,by_id={r['case']['id']:r for r in rows},report=report,identity=identity)


def figures(clips, output):
    fig,axes=plt.subplots(len(clips),2,figsize=(11,2.8*len(clips)),squeeze=False,layout='constrained')
    for c,pair in zip(clips,axes):
        t=np.asarray(c['time']);v=np.asarray(c['mechanics']['velocity']);goals=np.array([[np.nan]*3 if g is None else g for g in c['executedCommands']])
        for i,axis in enumerate(pair):
            axis.plot(t,v[:,i],label='actual');axis.step(t,goals[:,i],where='pre',label='preceding interval command')
            if c['fallTime'] is not None:axis.axvline(c['fallTime'],color='grey',ls='--',label='fall')
            axis.set(title=f"{c['caseId']} · {'xy'[i]} · {c['commandEvidence']}",xlabel='Recorded seconds',ylabel='m/s');axis.grid(alpha=.2);axis.legend(fontsize=7)
    fig.suptitle('Saved traces only · full tails displayed, never scored as successful tracking')
    fig.savefig(output/'commands.png',dpi=130);plt.close(fig)


def render_page(output, clips, *, title, explanation, table=''):
    subprocess.run(['node','web/viewer/build-mobility.mjs',str(output/'viewer.js')],check=True,timeout=60)
    page=Path('web/viewer/mobility-review.html').read_text()
    replacements=dict(TITLE=html.escape(title),EXPLANATION=html.escape(explanation),TABLE=table,
        DATA=json.dumps(dict(kind='physical',mobilityCommands=True,clips=clips),separators=(',',':'),allow_nan=False).replace('</','<\\/'),BUNDLE=(output/'viewer.js').read_text())
    for k,v in replacements.items():page=page.replace('__'+k+'__',v)
    (output/'index.html').write_text(page)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'development/viewer');args=parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT/'development').resolve()) or args.output.exists():raise ValueError('Preserve existing/foreign output')
    review=read_review();args.output.mkdir(parents=True)
    try:
        selected=select_cases(review['rows']);clips=[mobility_clip(review,k,args.output) for k in selected]
        figures(clips,args.output)
        cells=''.join(f'<tr><th>{f}</th><td>{s["survivors"]}/100</td><td>{s["successes"]}/100</td><td>{s["invalids"]}</td></tr>' for f,s in review['report']['families'].items())
        render_page(args.output,clips,title='Movement repertoire · complete fixed endpoint',explanation='600 opened development cases, ten source families, one training seed. Selected clips are descriptive; no recovery or controller promotion.',table='<table><tr><th>Family</th><th>Survivors</th><th>Acquisition</th><th>Invalids</th></tr>'+cells+'</table>')
        write_json(args.output/'build.json',dict(completed=True,clips=len(clips),selection=selected,identity=review['identity'],source_sha256={p:digest(p) for p in SOURCES},review_sha256=digest(review['folder']/'report.json'),visual_inspection_pending=True,physical_decisions=0,inferences=0,optimizer_updates=0))
    except BaseException as e:write_json(args.output/'failure.json',dict(error=repr(e),automatic_retry=False));raise


if __name__=='__main__':main()
