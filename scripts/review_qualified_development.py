"""Summarize all matched development observations and inspect recovery contact timing."""
import json
from hashlib import file_digest
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from human_fly.balance import stable
def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


root=Path('artifacts/recovery/qualified-imitation-20261031/300k')
expanded=root/'expanded-development'
summary=json.loads((expanded/'comparison.json').read_text())
motion={};episodes=[]
for who in ('baseline','candidate'):
    motion[who]={}
    for scenario in summary['comparisons']:
        speeds=[];bands=[]
        for file in sorted((expanded/who/scenario).glob('seed-*/metrics.json')):
            m=json.loads(file.read_text());fall=m['physical_fall']
            end=fall['time'] if fall else m['simulation_seconds']
            rows=[r for r in json.loads((file.parent/'telemetry.json').read_text()) if r['time']<end]
            speeds.append(float(np.mean([r['balance']['com_velocity_world'][0] for r in rows])))
            bands.append(float(np.mean([stable(r['balance']) for r in rows])))
            episodes.append({'controller':who,'scenario':scenario,'seed':m['seed'],
                'observed_prefall_seconds':end,'survived':fall is None and m['invalid_transition'] is None,
                'recovery':m['recovery']['classification']})
        motion[who][scenario]={'mean_episode_forward_speed':float(np.mean(speeds)),
            'mean_episode_stable_fraction':float(np.mean(bands))}
calm=summary['comparisons']['calm']
sequence=summary['comparisons']['sequence-1.0']
gates={'valid':all(not row['candidate_invalid'] for row in summary['comparisons'].values()),
    'calm_preserved':calm['candidate_survivors']>=calm['baseline_survivors'] and calm['mean_paired_prefall_gain_seconds']>=-.25,
    'gentle_sequences_improved':sequence['candidate_survivors']>sequence['baseline_survivors'] and sequence['mean_paired_prefall_gain_seconds']>0,
    'motion_preserved':all(.75<=motion['candidate'][s]['mean_episode_forward_speed']<=1.25 and
        motion['candidate'][s]['mean_episode_stable_fraction']>=motion['baseline'][s]['mean_episode_stable_fraction']-.05 for s in motion['candidate'])}
checkpoint=Path(summary['checkpoint'])
report={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
    'comparisons':summary['comparisons'],'motion':motion,'engineering_review':gates,
    'development_candidate_qualified':all(gates.values()),
    'scope':'Engineering review of expanded development evidence, not an untouched final test or general robustness claim. Earlier 250k retained as comparison.'}
(root/'review.json').write_text(json.dumps(report,indent=2)+'\n')

fig,axes=plt.subplots(1,5,figsize=(16,4.2),sharey=True,layout='constrained')
titles=['Calm','Four tiny pulses + wind','Four gentle pulses + wind','100 N shoulder jab','20 N back shove']
for ax,scenario,title in zip(axes,summary['comparisons'],titles):
    for i,who in enumerate(('baseline','candidate')):
        rows=[r for r in episodes if r['controller']==who and r['scenario']==scenario]
        for j,row in enumerate(rows):
            ax.scatter(row['observed_prefall_seconds'],i+(j-4.5)*.05,
                marker='>' if row['survived'] else 'o',color='#127858' if row['survived'] else '#c34e36',s=24)
        mean=np.mean([r['observed_prefall_seconds'] for r in rows]);ax.plot([mean,mean],[i-.3,i+.3],c='#293645')
        ax.text(16.3,i,f"{sum(r['survived'] for r in rows)}/10",va='center',fontsize=8)
    ax.set(title=title,xlim=(0,19),xlabel='Pre-fall time (s)',ylim=(1.5,-.6))
    ax.set_yticks([0,1],['Original 250k','Qualified-data 300k']);ax.set_xticks([0,4,8,12,16]);ax.grid(axis='x',alpha=.2)
fig.suptitle('All ten new development starts · dots: falls; arrows: observed through 16 s')
for ext in ('png','svg'): fig.savefig(root/f'development-comparison.{ext}',dpi=150)
plt.close(fig)
(root/'development-plot-data.json').write_text(json.dumps(episodes,indent=2)+'\n')

# This is the only complete 1.0x sequence recovery among the ten starts. Show
# measured foot timing, not an inferred extra-step or arm-momentum mechanism.
seed=111;paths={name:expanded/'candidate'/scenario/f'seed-{seed}' for name,scenario in [('calm','calm'),('pushed','sequence-1.0')]}
analysis=json.loads((paths['pushed']/'sequence-analysis.json').read_text())
with np.load(paths['calm']/'traces.npz') as calm,np.load(paths['pushed']/'traces.npz') as pushed:
    count=min(len(calm['reference_target']),len(pushed['reference_target']))
    reference_equal=bool(np.array_equal(calm['reference_target'][:count],pushed['reference_target'][:count]))
fig,axes=plt.subplots(4,1,figsize=(11,9),sharex=True,layout='constrained')
for name,path in paths.items():
    rows=json.loads((path/'telemetry.json').read_text());t=np.array([r['time'] for r in rows]);b=[r['balance'] for r in rows]
    color='#658297' if name=='calm' else '#d16b35'
    axes[0].plot(t,[np.linalg.norm(np.asarray(s['com_velocity_world'])[:2]-[1,0]) for s in b],label=name,color=color)
    axes[1].plot(t,[s['upright_cosine'] for s in b],label=name,color=color)
    # Signed world-Y arm subtree angular momentum, not a relative-to-trunk or causal decomposition.
    axes[2].plot(t,[sum(s['arm_angular_momentum'][side][1] for side in ('r','l')) for s in b],label=name,color=color)
    contacts=json.loads((path/'sequence-analysis.json').read_text())['footfalls']
    for side,level in [('r',0),('l',1)]:
        times=[e['time'] for e in contacts if e['side']==side]
        axes[3].scatter(times,[level+(0 if name=='calm' else .27)]*len(times),color=color,marker='|',s=140)
for ax in axes:
    for pulse in analysis['pushes']:
        p=pulse['pulse'];ax.axvspan(p['start_seconds'],p['start_seconds']+p['duration_seconds'],alpha=.12,color='#ae50ab')
    ax.grid(alpha=.2)
axes[0].axhline(.35,ls=':',color='#555');axes[0].set_ylabel('COM speed error\n(m/s)');axes[0].legend()
axes[1].axhline(.85,ls=':',color='#555');axes[1].set_ylabel('Torso upright cosine')
axes[2].set_ylabel('Arms: world-Y angular\nmomentum (kg m²/s)')
axes[3].set(yticks=[0,.27,1,1.27],yticklabels=['Right calm','Right pushed','Left calm','Left pushed'],xlabel='Simulation time (s)')
advances=[r for r in analysis['aligned_footfalls'] if (r['seconds_earlier_than_matched_calm'] or 0)>.039]
largest=max(advances,key=lambda r:r['seconds_earlier_than_matched_calm']) if advances else None
if largest:
    event=largest['actual'];y=.27 if event['side']=='r' else 1.27
    axes[3].annotate(f"{largest['seconds_earlier_than_matched_calm']*1000:.0f} ms earlier",(event['time'],y),
        xytext=(event['time']+1.1,y+.3),arrowprops={'arrowstyle':'->'},fontsize=9)
fig.suptitle('300k fly · seed 111 · matched calm and four gentle pulses + wind\nContact differences alone do not establish an extra recovery step',fontsize=12)
for ext in ('png','svg'): fig.savefig(root/f'matched-recovery-111.{ext}',dpi=150)
plt.close(fig)
(root/'matched-recovery-111.json').write_text(json.dumps({'paths':{k:str(v) for k,v in paths.items()},
    'reference_targets_bit_identical':reference_equal,'analysis':analysis,
    'largest_matched_touchdown_advance':largest,
    'scope':'Same externally supplied gait reference; actual foot contacts can differ. Wind starts at time zero. No isolated pulse/arm causality or extra-step claim.'},indent=2)+'\n')
print(json.dumps({'review':str(root/'review.json'),'gates':gates,'reference_targets_bit_identical':reference_equal}),flush=True)
