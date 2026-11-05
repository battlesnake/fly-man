"""Pose-based native/GPU diagnostics; no policy or physics integration."""
import json
from pathlib import Path
import mujoco
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path('artifacts/biomechanics/mjwarp-20261102');root.mkdir(parents=True,exist_ok=False)
    source=Path('artifacts/verification/mjwarp-gpu-v3-20261102')
    report=json.loads((source/'report.json').read_text())
    m=mujoco.MjModel.from_binary_path(report['source']['model']);d=mujoco.MjData(m)
    pelvis=m.body('pelvis').id
    def positions(q):
        result=[]
        for row in q:
            d.qpos[:]=row;mujoco.mj_kinematics(m,d)
            result.append(d.xpos[pelvis].copy())
        return np.asarray(result)
    with np.load(report['source']['fixture']) as a:
        times=a['time'][::10];native=positions(a['qpos'][::10])
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    axes[0,0].plot(times,native[:,2],color='black',label='Native, one world')
    axes[0,1].plot(times,native[:,0]-native[0,0],color='black',label='Native')
    evidence=[]
    for row,color in zip(report['batches'],('#167d9a','#c57913','#9a3c86')):
        with np.load(row['recording']) as a:
            p=np.stack([positions(a['qpos'][:,i]) for i in range(row['worlds'])],axis=1)
        mean=p.mean(1);error=np.linalg.norm(p-native[:,None],axis=2)
        for ax,values in ((axes[0,0],p[:,:,2]),(axes[0,1],p[:,:,0]-p[0,:,0])):
            ax.plot(times,values.mean(1),color=color,label=f'Warp {row["worlds"]} worlds')
            ax.fill_between(times,values.min(1),values.max(1),color=color,alpha=.15)
        axes[1,0].semilogy(times[1:],np.maximum(error[1:].mean(1),1e-10),color=color,label=f'{row["worlds"]} worlds')
        evidence.append({'worlds':row['worlds'],'final_pelvis_error_metres_min_mean_max':[float(error[-1].min()),float(error[-1].mean()),float(error[-1].max())],
                         'final_pelvis_height_mean':float(mean[-1,2])})
    axes[0,0].set(ylabel='Current-pose pelvis height (m)',xlabel='Simulation time (s)')
    axes[0,1].set(ylabel='Forward displacement (m)',xlabel='Simulation time (s)')
    axes[1,0].set(ylabel='Pelvis position error versus native (m)',xlabel='Simulation time (s)')
    for ax in axes.flat[:3]:
        ax.axvspan(1.4,1.5,color='orange',alpha=.12);ax.legend(fontsize=8);ax.grid(alpha=.2)
    axes[1,1].bar([str(r['worlds']) for r in report['batches']],[r['aggregate_physics_steps_per_second'] for r in report['batches']],color='#167d9a')
    axes[1,1].axhline(report['source']['native_physics_steps_per_second'],color='black',ls='--',label='Native one-world replay incl. assertions')
    axes[1,1].set(xlabel='Cloned GPU worlds',ylabel='Aggregate physics steps / wall second');axes[1,1].legend(fontsize=8)
    fig.suptitle('Same recorded inputs, no feedback: GPU execution scales but motion drifts\nFloat32 Warp; unchanged native 1e−8 solver tolerance. Throughput excludes policy/learning and cold compilation.')
    for ext in ('png','svg'):fig.savefig(root/f'fixed-input.{ext}',dpi=150)
    plt.close(fig)
    closed=Path('artifacts/verification/mjwarp-closedloop-20261102/gpu/report.json')
    pairs=[]
    if closed.exists():
        data=json.loads(closed.read_text());fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
        for row in data['cases']:
            ax=axes[0 if row['mode']=='teacher' else 1,0 if row['scenario']=='calm' else 1]
            color='#167d9a' if row['seed']==650 else '#c57913'
            with np.load(Path(row['native_episode'])/'traces.npz') as a:
                nt=a['state_time'];np_=positions(a['qpos'])
            with np.load(Path(row['episode'])/'traces.npz') as a:
                gt=a['logical_time'];gp=positions(a['qpos'])
            ax.plot(nt,np_[:,2],color=color,label=f'Native {row["seed"]}')
            ax.plot(gt,gp[:,2],color=color,ls='--',label=f'Warp {row["seed"]}')
            ax.set(title=f'{row["mode"]} · {row["scenario"]}',xlabel='Logical control time (s)',ylabel='Current-pose pelvis height (m)')
            ax.grid(alpha=.2);ax.legend(fontsize=8)
            nm=json.loads((Path(row['native_episode'])/'metrics.json').read_text())
            pairs.append({'mode':row['mode'],'scenario':row['scenario'],'seed':row['seed'],
                'native_fall':nm['physical_fall'],'gpu_fall':row['fall'],'gpu_invalid':row['invalid'],
                'gpu_interrupted':row['interrupted'],'gpu_valid_steps':row['valid_steps']})
        fig.suptitle('Fixed controllers with live feedback: matched training-only native/GPU runs\nCPU inference and released normalization; no learned candidate or native-transfer qualification.')
        for ext in ('png','svg'):fig.savefig(root/f'closed-loop.{ext}',dpi=150)
        plt.close(fig)
    (root/'report.json').write_text(json.dumps({'fixed_input':evidence,'native_final_pelvis_height':float(native[-1,2]),
        'closed_loop':pairs,'pose_method':'MuJoCo kinematics on recorded qpos only; no physics integration.',
        'initial_frame_note':'Fixed-input archive begins with the original native state; subsequent GPU frames are actual float32 outputs.',
        'scope':'Backend compatibility diagnostics, not improved recovery or end-to-end learning throughput.'},indent=2)+'\n')
    print(json.dumps({'plots':str(root),'closed_loop_cases':len(pairs),'fixed_input':evidence}),flush=True)


if __name__=='__main__':main()
