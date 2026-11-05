"""Audit actual pulse exposure in completed native training episodes."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean
from human_fly.stage0 import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    rows=[];sources={};configuration=None;segments=[]
    for folder in sorted(args.root.glob('training*')):
        if not folder.is_dir():continue
        result=folder/'result.json'
        if not result.exists():raise ValueError(f'Training segment has not closed: {folder}')
        segments.append(json.loads(result.read_text()))
        config=json.loads((folder/'manifest.json').read_text())['configuration']
        if configuration is None:configuration=config
        else:assert config==configuration
        path=folder/'episodes.jsonl';sources[str(path)]=sha256(path)
        rows.extend(json.loads(line) for line in path.read_text().splitlines())
    assert rows
    assert len({r['record']['seed'] for r in rows})==len(rows)
    pulses=[];episode_groups=defaultdict(list);phase_seeds=Counter();initializations=[]
    for row in rows:
        if row['record'].get('initialization_kind')=='planned-recovery-prefix':
            record=row['record'];episode_groups['recovery-prefix'].append(row)
            phase_seeds[record['phase_seed']]+=1
            assert row['time']>=record['policy_start_time']
            assert not any(pulse['intervals'] for pulse in row['applied_pulses'].values())
            initializations.append({'episode_seed':record['seed'],'prefix_id':record['prefix_id'],
                'initialization_decisions':record['initialization_decisions'],'past_pulses':record['prefix_applied_pulses'],
                'policy_start_time':record['policy_start_time'],'learner_seconds':row['time']-record['policy_start_time']})
            continue
        planned=row['record']['disturbance'].get('pushes',[])
        episode_groups['disturbed' if planned else 'calm'].append(row)
        phase_seeds[row['record']['phase_seed']]+=1
        for index,pulse in enumerate(planned):
            applied=row['applied_pulses'].get(str(index),{'intervals':0,'impulse_Ns':[0.,0.,0.]})
            magnitude=math.sqrt(sum(v*v for v in pulse['force_world_newtons']))
            actual=math.sqrt(sum(v*v for v in applied['impulse_Ns']))
            seconds=applied['intervals']*.02
            expected=[v*seconds for v in pulse['force_world_newtons']]
            assert all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9) for a,b in zip(applied['impulse_Ns'],expected))
            full=math.isclose(seconds,pulse['duration_seconds'],rel_tol=0,abs_tol=1e-8)
            assert seconds<=pulse['duration_seconds']+1e-8
            vector=pulse['force_world_newtons'];axis=0 if abs(vector[0])>=abs(vector[1]) else 1
            direction=('forward' if vector[0]>0 else 'backward') if axis==0 else ('left' if vector[1]>0 else 'right')
            pulses.append({'episode_seed':row['record']['seed'],'phase_seed':row['record']['phase_seed'],
                'index':index,'direction':direction,'location':pulse['location'],
                'planned_duration_seconds':pulse['duration_seconds'],'actual_duration_seconds':seconds,
                'force_newtons':magnitude,'requested_impulse_Ns':pulse['nominal_impulse_Ns'],
                'capped_planned_impulse_Ns':magnitude*pulse['duration_seconds'],'actual_impulse_Ns':actual,
                'exposure':'full' if full else ('partial' if seconds else 'unreached'),
                'episode_end_seconds':row['time']})
    summaries={}
    for key in ('index','direction','location','planned_duration_seconds'):
        groups=defaultdict(list)
        for pulse in pulses:groups[str(pulse[key])].append(pulse)
        summaries[key]={label:{'planned':len(group),
            **{status:sum(r['exposure']==status for r in group) for status in ('full','partial','unreached')},
            'actual_impulse_Ns_sum':sum(r['actual_impulse_Ns'] for r in group)} for label,group in sorted(groups.items())}
    episodes={key:{'count':len(group),'mean_seconds':mean(r['time'] for r in group),
        'mean_learner_seconds':mean(r['time']-r['record'].get('policy_start_time',0.) for r in group),
        'physical_falls':sum(r['physical_fall'] is not None for r in group),
        'training_collapses':sum(r.get('training_collapse') is not None for r in group),
        'numerical_terminals':sum('numerical_failure' in r for r in group),
        'horizon_completions':sum(r['truncated'] and not r['terminated'] for r in group)}
        for key,group in episode_groups.items()}
    report={'completed_episodes':len(rows),'episodes':episodes,'phase_seed_counts':dict(sorted(phase_seeds.items())),
        'pulse_groups':summaries,'pulses':pulses,'source_sha256':sources,
        'scope':'Completed stochastic training episodes only; unfinished episodes and discarded partial rollout boundaries are not reconstructed. Actual impulse excludes wind. Direction labels use the dominant world-XY component. This is exposure evidence, not recovery or policy improvement.'}
    if initializations:
        last=max(segments,key=lambda r:r['steps'])['collector_counters']
        report['recovery_initializations']={'completed_episodes':initializations,
            'all_reset_initialization_decisions':last['prefix_initialization_decisions'],
            'all_prefix_resets':last['prefix_resets'],
            'scope':'Initialization impulses are past state provenance, excluded from learner pulse exposure. Global episode-end time and learner-controlled duration are separate. All-reset counters also include worlds still active at the endpoint.'}
    output=args.root/'training-exposure.json'
    with output.open('x') as f:f.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('pulses','phase_seed_counts','source_sha256')},indent=2))


if __name__=='__main__':main()
