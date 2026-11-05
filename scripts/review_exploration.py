"""All-trial paired noise diagnostics, explicitly separate from learned behavior."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


root=Path('artifacts/fullbody/exploration-probe-20261101')
report=json.loads((root/'report.json').read_text())
assert report['actor_state_bit_identical']
scales=[0.,.001,.005,.02];scenarios=['calm','sequence-0.1','sequence-1.0']
branches={sigma:json.loads((root/f'std-{sigma:g}/results.json').read_text()) for sigma in scales}
base={(r['scenario'],r['seed']):r for r in branches[0.]}
paired={}
for sigma,rows in branches.items():
    validation=json.loads((root/f'std-{sigma:g}/validation.json').read_text())
    assert validation['episodes']==24
    assert len(rows)==24
    paired[str(sigma)]=[]
    for r in rows:
        original=base[(r['scenario'],r['seed'])]
        assert r['disturbances']['config']==original['disturbances']['config']
        episode=root/f'std-{sigma:g}'/r['scenario']/f"seed-{r['seed']}"
        with np.load(episode/'traces.npz') as trace:
            active=trace['observation_time']<r['prefall_seconds']-1e-9
            clipped=float(np.mean(np.abs(trace['policy_action'][active])>1.)) if active.any() else None
        paired[str(sigma)].append({'scenario':r['scenario'],'seed':r['seed'],
            'prefall_seconds_difference':r['prefall_seconds']-original['prefall_seconds'],
            'return_difference':r['physical_task_return_before_fall']-original['physical_task_return_before_fall'],
            'physical_muscle_command_clipped_fraction':clipped,
            'invalid':r['invalid_transition'] is not None,'baseline_invalid':original['invalid_transition'] is not None})
report['paired_differences']=paired
(root/'paired-report.json').write_text(json.dumps(report,indent=2)+'\n')
fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
for col,scenario in enumerate(scenarios):
    for seed in range(500,508):
        matched=[next(r for r in branches[s] if r['seed']==seed and r['scenario']==scenario) for s in scales]
        axes[0,col].plot(range(4),[r['prefall_seconds'] for r in matched],marker='o',alpha=.65,label=str(seed))
        axes[1,col].plot(range(4),[r['physical_task_return_before_fall'] for r in matched],marker='o',alpha=.65)
        for i,r in enumerate(matched):
            if r['invalid_transition']:
                axes[0,col].scatter(i,r['prefall_seconds'],marker='x',s=100,color='black',zorder=5)
    axes[0,col].set_title(scenario);axes[0,col].set_ylim(0,16.5)
    axes[0,col].set_ylabel('valid pre-fall / pre-invalid seconds')
    axes[1,col].set_ylabel('physical return before fall / invalid')
    axes[1,col].set_xticks(range(4),[str(s) for s in scales]);axes[1,col].set_xlabel('independent-command noise std')
axes[0,0].legend(ncol=2,fontsize=8)
fig.suptitle('Frozen 300k fly: paired training starts, no optimizer; × = invalid dynamics')
fig.tight_layout();fig.savefig(root/'paired-noise.png',dpi=150);plt.close(fig)
print(json.dumps(report['summary'],indent=2))
