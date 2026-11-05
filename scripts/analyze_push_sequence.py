"""Per-pulse forces, recovery and footfall timing relative to matched calm motion."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

from human_fly.balance import footfall_events,recovery_summary,align_footfalls
from human_fly.disturbances import pulse_schedule


def analyze(root):
    reports=[]
    for file in sorted(root.glob('*/seed-*/metrics.json')):
        m=json.loads(file.read_text()); config=m.get('disturbances',{}).get('config',{})
        pulses=pulse_schedule(config)
        rows=json.loads((file.parent/'telemetry.json').read_text())
        contacts=footfall_events(rows)
        fall_time=m['physical_fall']['time'] if m['physical_fall'] else float('inf')
        contacts=[e for e in contacts if e['time']<fall_time]
        calm=root/f'calm/seed-{m["seed"]}/telemetry.json'
        calm_contacts=footfall_events(json.loads(calm.read_text())) if calm.exists() else []
        calm_end=0.
        if calm.exists():
            calm_metrics=json.loads((calm.parent/'metrics.json').read_text())
            calm_end=calm_metrics['simulation_seconds']
            if calm_metrics.get('physical_fall'):
                calm_end=calm_metrics['physical_fall']['time']
                calm_contacts=[e for e in calm_contacts if e['time']<calm_metrics['physical_fall']['time']]
        aligned=align_footfalls(contacts,calm_contacts,calm_end)
        comparisons=[]
        with np.load(file.parent/'traces.npz') as data:
            times=data['observation_time']; forces=data['external_force'][:,1]
            for i,pulse in enumerate(pulses):
                start=pulse['start_seconds']; end=start+pulse['duration_seconds']
                until=min(pulses[i+1]['start_seconds'] if i+1<len(pulses) else float('inf'),m['simulation_seconds'],fall_time)
                active=(times>=start-1e-9)&(times<end-1e-9)
                impulse=forces[active].sum(axis=0)*m['control_dt']
                steps=[e for e in contacts if start<=e['time']<until]
                changes=[]
                for side in ('r','l'):
                    actual=next((e for e in steps if e['side']==side),None)
                    reference=next((e for e in calm_contacts if e['side']==side and start<=e['time']<until),None)
                    if actual and reference:
                        changes.append({'side':side,'pushed_touchdown':actual['time'],'calm_touchdown':reference['time'],
                                        'seconds_earlier_than_calm':reference['time']-actual['time']})
                comparisons.append({'index':i,'pulse':pulse,'applied_impulse_world_newton_seconds':impulse.tolist(),
                                    'applied_intervals':int(np.count_nonzero(np.linalg.norm(forces[active],axis=1))),
                                    'prefall_touchdowns_before_next_push':steps,'first_touchdown_changes':changes,
                                    'aligned_touchdowns':[row for row in aligned if start<=row['actual']['time']<until]})
        report={'episode':str(file.parent),'analysis_source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
                'recovery':recovery_summary(rows,m),'footfalls':contacts,'pushes':comparisons,
                'aligned_footfalls':aligned,'alignment':{'maximum_shift_seconds':.2,'calm_observation_end_seconds':calm_end,
                'method':'Monotone same-foot matching across the entire valid calm observation. A calm touchdown just before a push may match one just after it. Unmatched events are not automatically extra recovery steps; first-after-push comparisons can pair different gait cycles.'},
                'scope':'Debounced physical foot contacts: >2 N, at least 60 ms air and 40 ms contact, sampled every 20 ms. Earlier touchdown is not proof of an extra recovery step; inspect matched pose, foot placement, upper-body correction and regained stability.'}
        (file.parent/'sequence-analysis.json').write_text(json.dumps(report,indent=2)+'\n');reports.append(report)
    (root/'sequence-analysis.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps({'root':str(root),'episodes':len(reports),'applied_pushes':sum(p['applied_intervals']>0 for r in reports for p in r['pushes'])}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    analyze(p.parse_args().root)
