"""Small read-only diagnostics; never selects an intermediate checkpoint."""
import argparse
import json
from pathlib import Path
from statistics import mean


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('training',type=Path);args=parser.parse_args()
    def rows(name):
        path=args.training/name
        if not path.exists():return []
        lines=path.read_text().splitlines();result=[]
        for i,line in enumerate(lines):
            try:result.append(json.loads(line))
            except json.JSONDecodeError:
                if i!=len(lines)-1:raise
        return result
    history=rows('history.jsonl');episodes=rows('episodes.jsonl')
    summary={'training':str(args.training),'completed_updates':len(history),
        'latest':history[-1] if history else None,'episodes':len(episodes),'groups':{},
        'scope':'Live training diagnostics, including stochastic exploration; not native development or recovery evidence.'}
    for name,group in [('calm',[r for r in episodes if not r['record']['disturbance']]),
                       ('disturbed',[r for r in episodes if r['record']['disturbance']])]:
        summary['groups'][name]={'episodes':len(group)}
        if group:
            summary['groups'][name].update(mean_seconds=mean(r['time'] for r in group),
                mean_return=mean(r['return'] for r in group),
                physical_falls=sum(r['physical_fall'] is not None for r in group),
                numerical_terminals=sum(r.get('numerical_failure') is not None for r in group),
                training_collapses=sum(r.get('training_collapse') is not None for r in group),
                horizon_completions=sum(r['truncated'] and not r['terminated'] for r in group))
    if history:
        recent=history[-8:]
        summary['recent_updates']={key:mean(r[key] for r in recent if r.get(key) is not None) for key in
            ('mean_reward','collection_seconds','critic_update_seconds','actor_update_and_preservation_seconds',
             'critic_explained_variance','actor_minibatches') if any(r.get(key) is not None for r in recent)}
        config=json.loads((args.training/'manifest.json').read_text())['configuration']
        decisions=len(recent)*config['worlds']*config['rollout']
        summary['recent_decisions_per_collection_second']=decisions/sum(r['collection_seconds'] for r in recent)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
