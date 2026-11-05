"""Explain recorded late failures without new dynamics or causal claims."""
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from human_fly.imitation import Student
from human_fly.stage0 import sha256
from human_fly.balance import stable


def main():
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu' and torch.version.cuda is None
    torch.set_num_threads(2);started=time.monotonic()
    root=Path('artifacts/verification/delayed-recovery-gate-20261103');root.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,root/'source.py')
    current=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    original=json.loads(Path('configs/retained-controller.json').read_text())
    for pin in (current,original):assert sha256(Path(pin['checkpoint']))==pin['checkpoint_sha256']
    policy=Student(current['checkpoint'],backend='compiled').policy
    old=Student(original['checkpoint'],backend='compiled').policy
    results=[]
    for seed,scenario,force_end in ((111,'back-shove',1.5),(114,'shoulder-right-jab',1.1)):
        path=Path('artifacts/recovery/impact-readout-supervised-20261102/expanded-development/candidate')/scenario/f'seed-{seed}'
        metrics=json.loads((path/'metrics.json').read_text());rows=json.loads((path/'telemetry.json').read_text())
        fall=metrics['physical_fall']['time'];frames=[]
        with np.load(path/'traces.npz') as trace,torch.no_grad():
            for i,(t,obs,action,cue) in enumerate(zip(trace['observation_time'],trace['policy_observation'],trace['policy_action'],trace['impact_gate'])):
                if t>fall+1e-9:break
                assert abs(rows[i]['time']-t)<1e-10 and abs(float(obs[-1])-cue)<1e-7
                x=torch.from_numpy(obs)[None]
                mean=policy.latent_actions(x)
                np.testing.assert_array_equal(policy.expand_actions(mean)[0].numpy(),action)
                parent=old.latent_actions(x[:,:3601].contiguous())
                delta=float((mean-parent).abs().max())
                if cue==0.:torch.testing.assert_close(mean,parent,rtol=0,atol=0)
                b=rows[i]['aligned_balance']
                frames.append({'time':float(t),'cue':float(cue),'max_command_difference_from_old_on_same_state':delta,
                    'stable':stable(b),'com_velocity_error_mps':(np.asarray(b['com_velocity_world'])-[1.,0.,0.]).tolist(),
                    'net_angular_momentum':b['whole_body_angular_momentum'],
                    'right_clearance_m':b['feet']['r']['clearance_m'],'left_clearance_m':b['feet']['l']['clearance_m']})
        first_off=next(r['time'] for r in frames if r['time']>force_end and r['cue']==0.) if any(r['time']>force_end and r['cue']==0. for r in frames) else None
        report={'seed':seed,'scenario':scenario,'source':str(path),'trace_sha256':sha256(path/'traces.npz'),
            'force_end_seconds':force_end,'fall_seconds':fall,'delay_from_force_end_to_fall_seconds':fall-force_end,
            'first_post_force_zero_cue_seconds':first_off,
            'original_parent_commands_exact_on_all_zero_cue_states':True,
            'recorded_actions_reproduced_exactly':True,'frames':frames}
        (root/f'{seed}.json').write_text(json.dumps(report,indent=2)+'\n');results.append(report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(13,10),sharex='col')
    for col,result in enumerate(results):
        rows=result['frames'];t=[r['time'] for r in rows]
        axes[0,col].plot(t,[r['cue'] for r in rows],label='Past-load cue')
        axes[0,col].plot(t,[r['max_command_difference_from_old_on_same_state'] for r in rows],label='Largest command correction')
        axes[0,col].set_title(f"#{result['seed']} · {result['scenario']} · fall {result['fall_seconds']:.2f}s")
        axes[0,col].set_ylabel('Cue / command');axes[0,col].legend(fontsize=8)
        for j,label in enumerate(('Forward','Lateral')):
            axes[1,col].plot(t,[r['com_velocity_error_mps'][j] for r in rows],label=label)
        axes[1,col].set_ylabel('COM velocity error (m/s)');axes[1,col].legend(fontsize=8)
        axes[2,col].plot(t,[r['right_clearance_m']*1000 for r in rows],label='Right')
        axes[2,col].plot(t,[r['left_clearance_m']*1000 for r in rows],label='Left')
        axes[2,col].set_ylabel('Whole-foot gap (mm)');axes[2,col].legend(fontsize=8)
        axes[3,col].step(t,[int(r['stable']) for r in rows],where='post')
        axes[3,col].set_ylabel('In diagnostic balance band');axes[3,col].set_xlabel('Time (s)')
        for ax in axes[:,col]:
            ax.axvspan(1.,result['force_end_seconds'],alpha=.15,color='orange')
            ax.axvline(result['fall_seconds'],color='red',ls=':');ax.grid(alpha=.2)
            if result['first_post_force_zero_cue_seconds'] is not None:ax.axvline(result['first_post_force_zero_cue_seconds'],color='grey',ls='--')
    fig.suptitle('Recorded feedback on late failures · the original graph remains active when the correction cue is zero\nNo new dynamics; selected cases do not establish causality')
    fig.tight_layout();fig.savefig(root/'late-feedback.png',dpi=150);fig.savefig(root/'late-feedback.svg');plt.close(fig)
    summary={'completed':True,'current_sha256':current['checkpoint_sha256'],'original_sha256':original['checkpoint_sha256'],
        'runs':[{k:v for k,v in row.items() if k!='frames'} for row in results],
        'elapsed_seconds':time.monotonic()-started,
        'scope':'Same-state action attribution on existing development recordings, not an intervention or model selection. Old graph feedback remains active; a zero correction does not imply open-loop motion.'}
    (root/'report.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
