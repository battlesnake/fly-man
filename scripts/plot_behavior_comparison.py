"""Plot every initial development trial, including rejected policies and falls."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


root=Path('artifacts/recovery/behavior-comparison-20261031')
reports=json.loads((root/'comparison.json').read_text())
sources=[('Retained 250k',Path('artifacts/fullbody/curriculum-preparation-20261031/calibration')),
         *[(name.replace('-',' ').title(),root/name/'development') for name in reports]]
fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True,layout='constrained')
plot_data=[]
for ax,scenario,title in zip(axes,('calm','sequence-0.1'),('Calm walking','Four tiny pushes + slight wind')):
    for index,(name,path) in enumerate(sources):
        durations=[];survivors=0
        for seed in range(100,106):
            m=json.loads((path/scenario/f'seed-{seed}/metrics.json').read_text())
            fall=m['physical_fall'];duration=fall['time'] if fall else m['simulation_seconds']
            valid_survivor=fall is None and m['invalid_transition'] is None
            survivors+=valid_survivor;durations.append(duration)
            invalid=m['invalid_transition'] is not None
            marker='x' if invalid else '>' if valid_survivor else 'o'
            color='#9c32a5' if invalid else '#127858' if valid_survivor else '#c34e36'
            ax.scatter(duration,index+(seed-102.5)*.065,marker=marker,color=color,s=42,zorder=3)
            plot_data.append({'controller':name,'scenario':scenario,'seed':seed,
                              'observed_prefall_seconds':duration,'valid_survivor':valid_survivor,'invalid':invalid})
        mean=sum(durations)/len(durations)
        ax.plot([mean,mean],[index-.24,index+.24],color='#293645',lw=1.6)
        ax.text(16.35,index,f'{survivors}/6',va='center',fontsize=10)
    ax.set(title=title,xlabel='Observed time before fall (seconds)',xlim=(0,18))
    ax.set_xticks(range(0,17,2));ax.axvline(16,color='#b3bec7',ls=':',lw=1)
    ax.set_yticks(range(len(sources)),[name for name,_ in sources]);ax.set_ylim(len(sources)-.5,-.85)
    ax.grid(axis='x',color='#e4e8ec');ax.set_axisbelow(True)
    for spine in ('top','right'): ax.spines[spine].set_visible(False)
    ax.text(16.35,-.47,'No fall',fontsize=9,color='#51616f')
fig.suptitle('Whole-body preservation pilots · all six matched development starts',fontsize=13)
fig.legend(handles=[Line2D([],[],marker='o',ls='',color='#c34e36',label='Physical fall'),
                    Line2D([],[],marker='>',ls='',color='#127858',label='No fall through 16 s'),
                    Line2D([],[],marker='|',ls='',color='#293645',markersize=14,label='Mean observed pre-fall time')],
           loc='outside lower center',ncols=3,frameon=False)
for suffix in ('png','svg'): fig.savefig(root/f'screening.{suffix}',dpi=160)
(root/'screening-plot-data.json').write_text(json.dumps(plot_data,indent=2)+'\n')
print(json.dumps({'plot':str(root/'screening.png'),'observations':len(plot_data),
                  'scope':'Development observations with a common finite horizon, not held-out recovery rates.'}))
