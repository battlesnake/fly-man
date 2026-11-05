"""Summarize training exposure separately from matched physical evaluation."""
import argparse
import json
from pathlib import Path
from statistics import mean


def rows(path):
    if not path.exists():return []
    text=path.read_text()
    # An active writer may have an unfinished last line; never hide an earlier error.
    return [json.loads(line) for line in text.splitlines(keepends=True) if line.endswith('\n')]


def summarize(root):
    history=rows(root/'history.jsonl');episodes=rows(root/'episodes.jsonl')
    groups={}
    for name,wanted in [('calm',False),('scheduled_pushes',True)]:
        subset=[r for r in episodes if bool(r['record']['disturbance'].get('pushes'))==wanted]
        groups[name]={'completed_episodes':len(subset),
            'falls':sum(bool(r['terminated']) and not r.get('numerical_failure') for r in subset),
            'numerical_terminals':sum(bool(r.get('numerical_failure')) for r in subset),
            'horizon_completions':sum(bool(r['truncated']) and not r['terminated'] for r in subset),
            'mean_completed_seconds':mean(r['time'] for r in subset) if subset else None,
            'episodes_reaching_a_pulse':sum(bool(r['applied_pulses']) for r in subset),
            'applied_pulses':sum(len(r['applied_pulses']) for r in subset)}
    return {'directory':str(root),'steps':history[-1]['steps'] if history else 0,
        'updates_in_segment':len(history),'actor_minibatches':sum(r['actor_minibatches'] for r in history),
        'rejected_updates':sum(r['actor_update_rejected'] for r in history),
        'last_preservation':history[-1]['preservation'] if history else None,
        'last_critic_explained_variance':history[-1]['critic_explained_variance'] if history else None,
        'completed_training_episodes':groups,
        'scope':'Randomized training episodes with exploration; not matched evaluation, recovery counts, or evidence of a learned quick step.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    p.add_argument('--output',type=Path);args=p.parse_args()
    result=summarize(args.directory);text=json.dumps(result,indent=2)+'\n'
    if args.output:args.output.write_text(text)
    print(text,end='')


if __name__=='__main__':main()
