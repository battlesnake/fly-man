"""Plot measured training diagnostics across normally resumed native segments."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from human_fly.stage0 import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args()
    segments=[]
    for path in args.root.glob('training*/history.jsonl'):
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        if rows:segments.append((rows[0]['steps'],path,rows))
    segments.sort(key=lambda item:item[0]);assert segments
    history=[];episodes=[];provenance={};config=None
    for _,path,rows in segments:
        current=json.loads((path.parent/'manifest.json').read_text())['configuration']
        if config is None:config=current
        else:assert current==config
        assert not history or rows[0]['steps']>history[-1]['steps']
        history.extend(rows);episode_path=path.parent/'episodes.jsonl'
        episodes.extend(json.loads(line) for line in episode_path.read_text().splitlines())
        for source in (path,episode_path):provenance[str(source)]=sha256(source)
    x=np.asarray([row['steps'] for row in history])/1000
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for ax,key,title in zip(axes.flat[:4],
            ('mean_reward','critic_explained_variance','actor_minibatches',None),
            ('Mean physical/task reward','Critic explained variance','Accepted actor minibatches','Historical imitation archive KL')):
        y=[row['preservation']['mean'] if key is None else row[key] for row in history]
        ax.plot(x,y);ax.set(title=title,xlabel='Optimized decisions (thousands)');ax.grid(alpha=.2)
        if key is None:
            ax.axhline(.1,color='#c34e36',linestyle=':',label='Old threshold, reported only');ax.legend(fontsize=8)
    def family(row):
        if row['record'].get('initialization_kind')=='planned-recovery-prefix':return 'recovery start'
        return 'disturbed' if row['record']['disturbance'] else 'calm'
    for name,color in (('calm','#127858'),('disturbed','#b3472e'),('recovery start','#7256a6')):
        group=[(i,row) for i,row in enumerate(episodes,1) if family(row)==name]
        if not group:continue
        indices=[i for i,_ in group];seconds=[row['time']-row['record'].get('policy_start_time',0.) for _,row in group]
        axes[1,1].scatter(indices,seconds,s=12,alpha=.6,color=color,label=name)
        if group:
            smoothed=[float(np.mean(seconds[max(0,i-19):i+1])) for i in range(len(seconds))]
            axes[1,2].plot(indices,smoothed,color=color,label=name)
    axes[1,1].set(title='Every completed training episode',xlabel='Completed episode index',ylabel='Seconds under learner control')
    axes[1,2].set(title='Rolling mean of up to 20 same-type episodes',xlabel='Completed episode index',ylabel='Seconds under learner control')
    for ax in axes[1,1:]:ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Native stability correction · noisy training diagnostics, not recovery evaluation\nPhysical calm and push-recovery gates are evaluated separately at the fixed endpoint')
    for ext in ('png','svg'):
        path=args.root/('training-diagnostics.'+ext);assert not path.exists();fig.savefig(path,dpi=150)
    plt.close(fig)
    (args.root/'training-diagnostics.json').write_text(json.dumps({'segments':len(segments),
        'optimized_decisions':history[-1]['steps'],'completed_episodes':len(episodes),'source_sha256':provenance,
        'scope':'Training diagnostics only. Different random starts/pulses and exploration prevent a matched recovery claim.'},indent=2)+'\n')


if __name__=='__main__':main()
