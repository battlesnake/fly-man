"""Export actual independent-world GPU trajectories with complete selected falls."""
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import mujoco
import numpy as np
from human_fly.stage0 import load_components,sha256
from human_fly.warp_bridge import reference


def main():
    review=Path('artifacts/warp-batch-review-20261102');review.mkdir(parents=True,exist_ok=False)
    output=review/'display-poses';output.mkdir()
    prepared=json.loads(Path('artifacts/verification/warp-batch-bank-v2-20261102/report.json').read_text())
    analysis=Path('artifacts/biomechanics/warp-batch-v3-20261102')
    assert json.loads((analysis/'report.json').read_text())['passed']
    measurements=json.loads((analysis/'measurements.json').read_text())
    env,norm,_,_=load_components('zero',False,20,'full');base=env.unwrapped
    runs=[];rows=[];source_hashes={}
    try:
        for batch in ('four','sixteen'):
            source=Path(f'artifacts/verification/warp-batch-{batch}-20261102')
            report=json.loads((source/'report.json').read_text());assert report['passed']
            parent=output/batch;parent.mkdir()
            source_hashes[batch]=sha256(source/'traces.npz')
            (parent/'manifest.json').write_text(json.dumps({**prepared,'physics_backend':'mujoco_warp-float32',
                'source_trace_sha256':source_hashes[batch],
                'scope':'Display conversion of recorded GPU poses; no fabricated native integration state.'},indent=2)+'\n')
            with np.load(source/'traces.npz') as archive:a={k:archive[k] for k in archive.files}
            for world,row in enumerate(report['records'][:4]):
                env.reset(seed=row['seed']);times=a['logical_time'][:,world];n=len(times)-1
                fall=report['falls'][world]
                if fall:assert times[-1]-fall['time']>=1.5-1e-8
                folder=parent/f'seed-{row["seed"]}';folder.mkdir()
                targets=np.asarray([reference(base,t)[0] for t in times[:-1]])
                data={key:a[key][:,world].copy() for key in ('qpos','qvel','act','external_force','external_point')}
                np.savez_compressed(folder/'traces.npz',**data,state_time=times,reference_target=targets)
                telemetry=[];positions=[]
                for frame,t in enumerate(times):
                    base.data.qpos[:]=data['qpos'][frame];mujoco.mj_kinematics(base.model,base.data)
                    p=base.data.xpos[base.pelvis_id].copy();positions.append(p)
                    error=float(np.mean(np.abs(data['qpos'][frame,3:]-targets[max(0,frame-1),3:])))
                    sample={'time':float(t),'height':float(p[2]),'pose_mae':error,
                        'contacts':int(a['contacts'][frame,world]),'gpu_simulation_time':float(a['time'][frame,world])}
                    if batch=='sixteen':
                        state=measurements[world][frame]
                        assert abs(state['logical_control_time']-t)<1e-10
                        sample['aligned_balance']=state
                        sample['balance']=state
                    telemetry.append(sample)
                tracking=next((r['time'] for r in telemetry if r['time']>0 and r['pose_mae']>base.qpos_diff_th),None)
                metrics={'mode':'student','controller_type':'graph','seed':row['seed'],
                    'recording_format':'pose-only-backend-comparison-v1','physics_backend':'mujoco_warp-float32',
                    'simulation_seconds':float(times[-1]),'control_dt':base.dt,'physics_dt':base.model.opt.timestep,
                    'steps':n,'reference_cycles':20,'initial_reference_time_seconds':float(base.init_time),
                    'diagnostic_continuation':True,'first_tracking_failure_seconds':tracking,'physical_fall':fall,
                    'invalid_transition':None,'termination_reason':'physical_fall_with_tail' if fall else 'step_limit',
                    'pelvis_displacement':(positions[-1]-positions[0]).tolist(),'kinematic_play':False,
                    'gravity':base.model.opt.gravity.tolist(),'disturbances':{'config':row['disturbance']},
                    'student_training_steps':300000,'training_algorithm':'imitation',
                    'recovery':{'classification':'not_evaluated_batch_diagnostic','scope':'Short prototype horizon, not recovery qualification.'},
                    'source_trace':str(source/'traces.npz'),'source_trace_sha256':source_hashes[batch],
                    'batch_worlds':report['worlds'],'scope':'Unchanged retained graph. Actual GPU dynamics; CPU pose reconstruction for display. No new learning.'}
                (folder/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
                (folder/'telemetry.json').write_text(json.dumps(telemetry)+'\n')
                condition=('calm','100 N lateral jab','20 N forward shove','100 N opposite jab')[world]
                runs.append({'path':str(folder),'label':f'{report["worlds"]} worlds · {condition} · {row["seed"]}',
                    'group':str(row['seed']),'reason':'Same retained fly controller and training start across batch sizes. Complete aftermath for selected falls. Sixteen-world charts use current-pose momentum and actual GPU contact forces; no native force solve or new learned recovery.'})
                rows.append((report['worlds'],row['seed'],condition,f'Fall at {fall["time"]:.2f} s; complete tail' if fall else f'No fall through {times[-1]:.2f} s'))
    finally:norm.close()
    selection=review/'selected-runs.json';selection.write_text(json.dumps(runs,indent=2)+'\n')
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)
    (review/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Human Fly — independent GPU worlds</title><style>body{font:17px/1.6 system-ui;max-width:1050px;margin:3rem auto;padding:0 1rem;background:#10191f;color:#e0edf4}a{color:#74ddce}td,th{text-align:left;padding:.5rem;border-bottom:1px solid #354650}table{border-collapse:collapse;width:100%}img{width:100%;background:white}</style><h1>Independent GPU worlds</h1><p><a href="../three-viewer-warp-batch-20261102/index.html">Open eight replays</a> · <a href="../recovery-review-20261102/index.html">Learning results</a></p><p>The same retained fly controller runs four and sixteen independently initialized humans. The selected starts compare batch sizes, with calm walking, short 100 N shoulder jabs and a longer 20 N back shove. These are short engineering diagnostics; staying upright here is not evidence of robust recovery. Every selected fall includes at least 1.5 seconds of aftermath.</p><p>Daytime physics uses 5 ms cooperative work targets and synchronized 10 ms pauses. Measured throughput is 52.7 and 124.1 aggregate control decisions per second, including CPU graph inference, transfers and recording. Peak total device memory was 0.778 GB. No optimizer ran.</p><table><tr><th>Batch</th><th>Start</th><th>Condition</th><th>Recorded outcome</th></tr>'''+table+'''</table><p>The sixteen-world replays include current-pose momentum, arm/trunk/leg contributions and actual GPU foot loads. Force samples belong to the last solver state, 2 ms before the displayed integration state. Four-world replays lack the matching full momentum trace, so those charts are disabled. No native contact solve supplies these measurements.</p><p><a href="../biomechanics/warp-batch-v3-20261102/mechanics.svg">Export mechanics plot</a> · <a href="../biomechanics/warp-batch-v3-20261102/throughput.svg">Export timing plot</a> · <a href="../biomechanics/warp-batch-v3-20261102/report.json">Complete measurement audit</a></p><img src="../biomechanics/warp-batch-v3-20261102/mechanics.png" alt="Recorded GPU momenta and contact forces"><img src="../biomechanics/warp-batch-v3-20261102/throughput.png" alt="Measured daytime throughput and physics-step times"><p>Per-world reset tests passed for normal, fallen and deliberately invalid states. The mechanics audit preserves nonzero discrete impulse residuals; these measurements have not yet qualified a GPU training reward. Native development tests remain the acceptance gate for future candidates.</p></html>''')
    viewer='artifacts/three-viewer-warp-batch-20261102'
    subprocess.run([sys.executable,'-u','-B','-m','human_fly.three_export','--runs',str(selection),
        '--output',viewer,'--body','full','--hide-tendons','--review',str(review/'index.html')],check=True)
    subprocess.run(['node','scripts/check_fullbody_viewer.mjs',viewer],check=True)
    (review/'report.json').write_text(json.dumps({'passed':True,'runs':len(runs),'source_trace_hashes':source_hashes,
        'viewer':viewer,'selected_falls_complete':True,'scope':'Recorded feedback diagnostics; no newly trained policy.'},indent=2)+'\n')
    shutil.copy2(__file__,review/Path(__file__).name)
    print(json.dumps({'review':str(review),'viewer':viewer,'runs':len(runs)}),flush=True)


if __name__=='__main__':main()
