"""Explicit pose-only GPU replays, paired with untouched native recordings."""
import html
import json
from pathlib import Path
import subprocess
import sys
import mujoco
import numpy as np
from human_fly.stage0 import load_components,sha256
from human_fly.warp_bridge import reference,JAB


def main():
    root=Path('artifacts/verification/mjwarp-closedloop-20261102')
    prepared=json.loads((root/'report.json').read_text())
    report=json.loads((root/'gpu/report.json').read_text())
    assert len(report['cases'])==8 and all(r['interrupted'] is None for r in report['cases'])
    output=root/'display-poses';output.mkdir(exist_ok=False)
    review=Path('artifacts/mjwarp-review-20261102');review.mkdir(parents=True,exist_ok=False)
    env,norm,_,_=load_components('zero',False,20,'full');base=env.unwrapped
    selected={('graph','calm',650),('graph','right-jab',651),('teacher','right-jab',650),('teacher','right-jab',651)}
    runs=[];table=[]
    try:
        for row in report['cases']:
            native=Path(row['native_episode']);nm=json.loads((native/'metrics.json').read_text())
            def outcome(fall,invalid):return 'Invalid physics' if invalid else f'Fall at {fall["time"]:.2f} s' if fall else 'No fall through 8 s'
            table.append('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in (row['mode'],row['scenario'],row['seed'],outcome(nm['physical_fall'],nm['invalid_transition']),outcome(row['fall'],row['invalid'])))+'</tr>')
            if (row['mode'],row['scenario'],row['seed']) not in selected:continue
            env.reset(seed=row['seed'])
            parent=output/row['mode']/row['scenario'];parent.mkdir(parents=True,exist_ok=True)
            manifest=parent/'manifest.json'
            if not manifest.exists():
                manifest.write_text(json.dumps({**prepared,'physics_backend':'mujoco_warp-float32',
                    'scope':'Display conversion of GPU qpos/qvel/activation only; no fabricated or resumable integration state.'},indent=2)+'\n')
            folder=parent/f'seed-{row["seed"]}';folder.mkdir()
            source=Path(row['episode'])/'traces.npz';assert sha256(source)==row['trace_sha256']
            with np.load(source) as a:
                times=a['logical_time'].copy();n=len(times)-1
                targets=np.asarray([reference(base,t)[0] for t in times[:-1]])
                data={k:a[k].copy() for k in ('qpos','qvel','act','external_force','external_point')}
                data.update(state_time=times,reference_target=targets)
                np.savez_compressed(folder/'traces.npz',**data)
                telemetry=[];positions=[]
                for i,t in enumerate(times):
                    base.data.qpos[:]=data['qpos'][i];mujoco.mj_kinematics(base.model,base.data)
                    p=base.data.xpos[base.pelvis_id].copy();positions.append(p)
                    error=float(np.mean(np.abs(data['qpos'][i,3:]-targets[max(0,i-1),3:])))
                    telemetry.append({'time':float(t),'height':float(p[2]),'pose_mae':error,
                        'contacts':int(a['contacts'][i]),'gpu_simulation_time':float(a['gpu_time'][i])})
            tracking=next((r['time'] for r in telemetry if r['time']>0 and r['pose_mae']>base.qpos_diff_th),None)
            metrics={'mode':'teacher' if row['mode']=='teacher' else 'student','controller_type':'teacher' if row['mode']=='teacher' else 'graph',
                'seed':row['seed'],'recording_format':'pose-only-backend-comparison-v1','physics_backend':'mujoco_warp-float32',
                'simulation_seconds':float(times[-1]),'control_dt':base.dt,'physics_dt':base.model.opt.timestep,'steps':n,
                'reference_cycles':20,'initial_reference_time_seconds':float(base.init_time),'diagnostic_continuation':True,
                'first_tracking_failure_seconds':tracking,'physical_fall':row['fall'],'invalid_transition':row['invalid'],
                'termination_reason':'invalid_transition' if row['invalid'] else 'physical_fall_with_tail' if row['fall'] else 'step_limit',
                'pelvis_displacement':(positions[-1]-positions[0]).tolist(),'kinematic_play':False,'gravity':base.model.opt.gravity.tolist(),
                'disturbances':{'config':{} if row['scenario']=='calm' else JAB},
                'student_training_steps':300000 if row['mode']=='graph' else None,
                'training_algorithm':'imitation' if row['mode']=='graph' else None,
                'recovery':{'classification':'not_evaluated_backend_compatibility','scope':'No native recovery qualification inferred.'},
                'source_episode':row['episode'],'source_trace_sha256':row['trace_sha256'],
                'scope':'Frozen controller on GPU physics; display-only pose conversion, not a native integration state or new learning candidate.'}
            (folder/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
            (folder/'telemetry.json').write_text(json.dumps(telemetry)+'\n')
            group=f'{row["mode"]}-{row["scenario"]}-{row["seed"]}'
            for backend,path in (('Native',native),('Warp GPU',folder)):
                runs.append({'path':str(path),'label':f'{backend} · {row["mode"]} · {row["scenario"]} · {row["seed"]}',
                    'group':group,'reason':'Matched training-only simulator comparison with a frozen controller. GPU poses are display-only; this is not a newly learned recovery. Falls include their recorded aftermath.'})
    finally:norm.close()
    config=review/'selected-runs.json';config.write_text(json.dumps(runs,indent=2)+'\n')
    viewer='artifacts/three-viewer-mjwarp-20261102'
    (review/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Human Fly — GPU physics comparison</title><style>body{font:17px/1.6 system-ui;max-width:1050px;margin:3rem auto;padding:0 1rem;background:#10191f;color:#e0edf4}a{color:#74ddce}td,th{text-align:left;padding:.5rem;border-bottom:1px solid #354650}table{border-collapse:collapse;width:100%}</style><h1>GPU physics with live feedback</h1><p><a href="../three-viewer-mjwarp-20261102/index.html">Open eight paired replays</a> · <a href="../recovery-review-20261102/index.html">Learning results</a></p><p>The released teacher and retained fly controller are unchanged. These training-only starts compare native MuJoCo with float32 Warp physics. All four calm walks complete eight seconds across the two controllers. One teacher jab case falls on GPU despite surviving natively; both fly jab cases fall on both backends. This does not establish stronger recovery or native transfer of a trained GPU policy.</p><table><tr><th>Controller</th><th>Condition</th><th>Start</th><th>Native</th><th>GPU</th></tr>'''+''.join(table)+'''</table><p><a href="../biomechanics/mjwarp-20261102/closed-loop.png">Live-feedback pose comparison</a> · <a href="../biomechanics/mjwarp-20261102/fixed-input.png">Fixed-input drift and throughput</a></p><p>The sixteen-world microbenchmark reaches about 7,300 aggregate physics steps/s below 0.75 GB whole-device VRAM. It excludes policy inference and learning, and uses cloned starts. The live-feedback experiment here uses one GPU world and CPU inference. Native physics remains the controller acceptance test.</p><p>GPU replays contain recorded qpos, velocity and muscle activation, with kinematic mesh reconstruction for display. They do not fabricate a resumable native integration state. GPU contact/fall diagnostics and both logical and actual clocks are saved in the source records; unrecorded balance/momentum charts are disabled.</p></html>''')
    subprocess.run([sys.executable,'-u','-B','-m','human_fly.three_export','--runs',str(config),'--output',viewer,
                    '--body','full','--hide-tendons','--review',str(review/'index.html')],check=True)
    subprocess.run(['node','scripts/check_fullbody_viewer.mjs',viewer],check=True)
    print(json.dumps({'viewer':viewer,'review':str(review/'index.html'),'runs':len(runs)}),flush=True)


if __name__=='__main__':main()
