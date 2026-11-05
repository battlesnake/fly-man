"""Record and independently audit searched teaching plans, including failures."""
import argparse
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from human_fly.balance import stable
from human_fly.biomechanics import centroidal_reward
from human_fly.local_plan import PlannedStudent
from human_fly.stage0 import load_components,record_episode,sha256
from scripts.local_recovery_search import SearchBatch,inputs,disturbance
from scripts.resume_local_recovery_search import read_ledger


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    args=p.parse_args();root=args.root
    if (root/'review-complete.json').exists():raise ValueError('Review already completed; do not repeat it')
    report=json.loads((root/'report.json').read_text());assert report['completed'] and report['frozen_weights_exact']
    ledger,incomplete=read_ledger(root);assert len(ledger)==384
    attempted=sum(row['steps'] for row in ledger.values());invalid=sum(row['invalid'] is not None for row in ledger.values())
    decision_audit={'recorded_proposals':len(ledger),'recorded_attempted_decisions':attempted,
        'recorded_valid_physical_decisions':attempted-invalid,'invalid_proposals':invalid,
        'scope':'An invalid terminal is one rejected attempted transition, not a valid physical step. Interrupted unrecorded work, if any, is excluded.',
        'preserved_partial_tail_lines':incomplete}
    (root/'search-decision-audit.json').write_text(json.dumps(decision_audit,indent=2)+'\n')
    manifest=json.loads((root/'manifest.json').read_text())
    student,basis,pin=inputs();torch.set_num_threads(2)
    assert pin['checkpoint_sha256']==manifest['checkpoint']['checkpoint_sha256']
    replay=root/'replays';replay.mkdir(exist_ok=True)
    env,norm,_,config=load_components('zero',False,30,'full');rows=[];selected=[];contacts=[]
    def run(name,command):
        marker=root/(name+'-completed.json')
        if marker.exists():
            assert json.loads(marker.read_text())['command']==command
            return
        print(name,flush=True)
        path=root/(name+'.log');attempt=1
        while path.exists():
            attempt+=1;path=root/(name+f'-attempt-{attempt}.log')
        with path.open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        marker.write_text(json.dumps({'command':command,'completed':True,'log':str(path)},indent=2)+'\n')
    try:
        for case in report['results']:
            seed,sign=case['seed'],case['sign']
            for label,key in (('unchanged','unchanged'),('searched','best')):
                chosen=case[key];plan=np.asarray(chosen['plan']);controller=PlannedStudent(student,plan,basis)
                scenario=f'case-{case["case"]}-{label}';folder=replay/scenario;folder.mkdir(exist_ok=True)
                recording_manifest={**manifest,'config':config,'disturbances':disturbance(sign),'seeds':[seed]}
                if (folder/'manifest.json').exists():assert json.loads((folder/'manifest.json').read_text())==recording_manifest
                else:(folder/'manifest.json').write_text(json.dumps(recording_manifest,indent=2)+'\n')
                out=folder/f'seed-{seed}'
                teaching={'scope':'Offline searched intervention; not learned fly recovery.',
                    'active_seconds':[1.4,3.6],'seed':seed,'force_sign':sign,'plan':plan.tolist(),
                    'search_result':str(root/f'case-{case["case"]}-result.json'),'branch':label}
                if (out/'metrics.json').exists():
                    metrics=json.loads((out/'metrics.json').read_text())
                    assert metrics['scenario']==scenario and metrics['planner_teaching']==teaching
                else:
                    metrics=record_episode(env,norm,controller,'student',seed,out,800,0,False,
                        cycle_frame=1,disturbance_config=disturbance(sign),continue_after_failure=True,aligned_balance=True)
                    metrics.update(scenario=scenario,planner_teaching=teaching)
                    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
                assert metrics['physical_fall']==chosen['fall']
                if metrics['invalid_transition']:
                    assert chosen['fall'] and metrics['invalid_transition']['time']>=chosen['fall']['time']
                    assert not chosen['useful_recovery_example'],'Invalid recording cannot be a teaching target'
                telemetry=json.loads((out/'telemetry.json').read_text());n=chosen['steps'];total=0.
                with np.load(out/'traces.npz') as trace:
                    clone=PlannedStudent(student,plan,basis)
                    for obs,action in zip(trace['policy_observation'],trace['policy_action']):
                        np.testing.assert_array_equal(clone.predict(obs)[0],action)
                    assert len(trace['policy_action'])>=n
                    for i in range(n):
                        fallen=bool(chosen['fall'] and i+1==n)
                        reward,_=centroidal_reward(telemetry[i+1]['aligned_balance'],trace['ctrl'][i+1],trace['ctrl'][i],trace['pose_mae'][i],fallen)
                        total+=reward
                np.testing.assert_allclose(total,chosen['score'],rtol=0.,atol=1e-9)
                controller=clone
                offsets=np.asarray([r['offset'] for r in controller.rows]);assert np.all(offsets[180:]==0.)
                commands={k:np.asarray([r[k] for r in controller.rows]) for k in ('mean','raw','offset')}
                if (out/'teaching-commands.npz').exists():
                    with np.load(out/'teaching-commands.npz') as saved:
                        for key,value in commands.items():np.testing.assert_array_equal(saved[key],value)
                else:np.savez_compressed(out/'teaching-commands.npz',**commands)
                grouping=json.loads(Path('configs/fullbody-actuator-groups.json').read_text())
                assert grouping['actuator_names']==[env.unwrapped.model.actuator(i).name for i in range(700)]
                indices=student.policy.muscle_group_index.numpy()
                raw=np.asarray([r['raw'] for r in controller.rows]);means=np.asarray([r['mean'] for r in controller.rows])
                effective=(np.clip(raw,-1.,1.)-means)[:,indices]
                arms=grouping['arm_indices'];legs=grouping['leg_indices']
                regions={'arms':arms,'legs':legs,'remaining_upper':sorted(set(range(700))-set(arms)-set(legs))}
                intervention={name:{'rms_effective_command_change':float(np.sqrt(np.mean(effective[70:min(180,len(effective)),ids]**2))),
                    'maximum_effective_command_change':float(np.max(np.abs(effective[:,ids])))} for name,ids in regions.items()}
                valid=telemetry[1:n+1];tail=0
                for frame in reversed(valid):
                    if chosen['fall'] or not stable(frame['aligned_balance']):break
                    tail+=1
                assert tail*.02==chosen['stable_tail_seconds']
                row={**{k:v for k,v in chosen.items() if k!='plan'},'branch':label,'path':str(out),
                    'recorded_score_exact':abs(total-chosen['score'])<1e-9,'commands_reproduced_exactly':True,
                    'regional_command_intervention':intervention,
                    'trace_sha256':sha256(out/'traces.npz')}
                if metrics['invalid_transition']:
                    row.update(recording_invalid_after_fall=metrics['invalid_transition'],
                        actual_post_fall_seconds=metrics['simulation_seconds']-chosen['fall']['time'],
                        fall_tail_complete=False)
                rows.append(row)
                if (out/'teaching-review.json').exists():assert json.loads((out/'teaching-review.json').read_text())==row
                else:(out/'teaching-review.json').write_text(json.dumps(row,indent=2)+'\n')
                selected.append({'path':str(out),'label':f'{label} · lateral {sign:+d} · {seed}',
                    'group':'Offline recovery teaching search','reason':'Matched unchanged versus searched correction. '+
                    ('Post-fall recording is truncated by a numerical failure; no complete aftermath claim. ' if metrics['invalid_transition'] else 'The requested fall aftermath is recorded when a fall occurs. ')+
                    'The graph supplies feedback throughout; the searched intervention is zero after 3.6 s. This is not a trained controller or evidence of generalization.'})
    finally:norm.close()
    # A second reset/replay path reproduces all search winners physically.
    batch=SearchBatch(student,basis,root/'replay-faults')
    try:
        for case in report['results']:
            proof=root/f'independent-replay-case-{case["case"]}.json'
            recorded=next(r for r in rows if r['case']==case['case'] and r['branch']=='searched')
            if proof.exists():
                assert json.loads(proof.read_text())['trace_sha256']==recorded['trace_sha256']
                continue
            actual=batch.evaluate([np.asarray(case['best']['plan'])],case['seed'],case['sign'],capture=True)[0]
            with np.load(Path(recorded['path'])/'traces.npz') as trace:
                n=actual['steps']
                for key in ('qpos','qvel','act'):np.testing.assert_array_equal(actual['trace'][key],trace[key][:n+1])
                for key in ('policy_observation','policy_action'):np.testing.assert_array_equal(actual['trace'][key],trace[key][:n])
            assert actual['score']==case['best']['score'] and actual['fall']==case['best']['fall']
            proof.write_text(json.dumps({'case':case['case'],'trace_sha256':recorded['trace_sha256'],
                'independent_native_states_actions_score_fall_exact':True,'steps':actual['steps']},indent=2)+'\n')
    finally:batch.close()
    # Reuse immutable recorded calm inputs; analyzers write their own reports
    # beside these links, never into the original recording directories.
    for seed in (761,762):
        original=Path(f'artifacts/verification/temporal-exploration-20261103/deterministic/calm/seed-{seed}').resolve()
        target=replay/'calm'/f'seed-{seed}';target.mkdir(parents=True,exist_ok=True)
        for name in ('metrics.json','telemetry.json','traces.npz'):
            path=target/name
            if path.exists():assert path.is_symlink() and path.resolve()==original/name
            else:path.symlink_to(original/name)
        (target/'reference-provenance.json').write_text(json.dumps({'source':str(original),
            'files':{name:sha256(original/name) for name in ('metrics.json','telemetry.json','traces.npz')},
            'scope':'Existing matched calm reference; no new physics.'},indent=2)+'\n')
    for module in ('scripts.validate_balance','scripts.analyze_push_sequence','scripts.analyze_aligned_balance'):
        run(module.split('.')[-1],[sys.executable,'-u','-B','-m',module,str(replay)])
    for row in rows:
        if row['branch']!='searched':continue
        calm=Path(f'artifacts/verification/temporal-exploration-20261103/deterministic/calm/seed-{row["seed"]}')
        pushed=Path(row['path'])
        with np.load(calm/'traces.npz') as a,np.load(pushed/'traces.npz') as b:
            for key in ('qpos','qvel','act'):np.testing.assert_array_equal(a[key][:71],b[key][:71])
            for key in ('policy_observation','policy_action'):np.testing.assert_array_equal(a[key][:70],b[key][:70])
        out=root/'strict-contacts'/f'case-{row["case"]}.json'
        run(f'contacts-{row["case"]}',[sys.executable,'-u','-B','-m','scripts.inspect_recovery_steps',
            '--calm',str(calm),'--pushed',str(pushed),'--output',str(out),'--zoom','1.1','4.0'])
        contacts.append(str(out))
    fig,axes=plt.subplots(4,2,figsize=(12,12),layout='constrained')
    for row in rows:
        telemetry=json.loads((Path(row['path'])/'telemetry.json').read_text())
        valid=[r for r in telemetry if r['time']<=row['time']+1e-9];times=[r['time'] for r in valid]
        states=[r['aligned_balance'] for r in valid]
        axes[row['case'],0].plot(times,[np.linalg.norm(np.asarray(s['com_velocity_world'])[:2]-[1.,0.]) for s in states],label=row['branch'])
        axes[row['case'],1].plot(times,[np.linalg.norm(s['whole_body_angular_momentum']) for s in states],label=row['branch'])
    for i,(left,right) in enumerate(axes):
        left.set_ylabel(f'Case {i} · speed error (m/s)');right.set_ylabel('Net angular momentum (kg·m²/s)')
        for ax in (left,right):ax.axvspan(1.4,3.6,color='gray',alpha=.12);ax.set_xlabel('Time (s)');ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Offline teaching interventions · measured until first fall\nShaded region: bounded command correction; no learned recovery claim')
    for suffix in ('png','svg'):fig.savefig(root/f'comparison.{suffix}',dpi=140)
    plt.close(fig)
    viewer=Path('artifacts/three-viewer-local-search-20261103');page=Path('artifacts/local-search-review-20261103/index.html')
    page.parent.mkdir(exist_ok=True);selection=page.parent/'selected-runs.json';selection.write_text(json.dumps(selected,indent=2)+'\n')
    relative=lambda path:html.escape(os.path.relpath(path,page.parent),quote=True)
    cells=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in (
        r['seed'],r['sign'],r['branch'],r['survived'],round(r['time'],2),round(r['stable_tail_seconds'],2),r['useful_recovery_example']))+'</tr>' for r in rows)
    page.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Human Fly · recovery teaching search</title>'
        '<style>body{font:17px/1.6 system-ui;max-width:1100px;margin:3rem auto;padding:0 1rem;background:#10191f;color:#e0edf4}a{color:#74ddce}td,th{padding:.5rem;text-align:left;border-bottom:1px solid #354650}table{border-collapse:collapse}img{width:100%}</style>'
        '<h1>Can a short correction teach a recovery?</h1><p>These are four training cases searched offline. '
        'The graph remains frozen and supplies feedback throughout. A bounded correction ends at 3.6 s; the rest is unassisted. '
        'Search success is a possible teaching example, not learned fly recovery or generalization.</p>'
        f'<p><a href="{relative(viewer/"index.html")}">Open all eight matched replays</a> · <a href="{relative(root/"report.json")}">Complete search results</a></p>'
        '<table><tr><th>Start</th><th>Y force sign</th><th>Branch</th><th>Survived</th><th>Pre-fall seconds</th><th>Stable tail seconds</th><th>Useful example</th></tr>'+cells+'</table>'
        '<p>A useful example survives 16 s and finishes with two continuous seconds inside the existing stability band. '
        'More arm motion or an earlier contact alone does not establish a recovery step. '
        'Case 3 searched falls at 8.62 s; its aftermath is truncated at 8.82 s by numerical failure. Other selected falls include the requested 1.5 s tail.</p>'
        f'<p><a href="{relative(root/"comparison.svg")}">Vector plot</a></p><img src="{relative(root/"comparison.png")}" alt="Measured velocity error and angular momentum for unchanged and searched runs">'
        '<ul>'+''.join(f'<li><a href="{relative(path)}">Strict contact audit {i}</a></li>' for i,path in enumerate(contacts))+'</ul></html>')
    run('viewer-build',['npm','run','build','--prefix','web/viewer'])
    run('viewer-export',[sys.executable,'-u','-B','-m','human_fly.three_export','--runs',str(selection),'--output',str(viewer),'--body','full','--hide-tendons','--review',str(page)])
    run('browser-check',['node','scripts/check_fullbody_viewer.mjs',str(viewer)])
    (root/'review-complete.json').write_text(json.dumps({'completed':True,'rows':rows,'contacts':contacts,
        'viewer':str(viewer),'review':str(page),'decision_audit':decision_audit,'scope':manifest['scope']},indent=2)+'\n')


if __name__=='__main__':main()
