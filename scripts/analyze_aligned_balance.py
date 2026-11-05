"""Current-state recovery and conservative load-bearing footfalls in new traces."""
import argparse
import json
from pathlib import Path
import numpy as np
from human_fly.balance import recovery_summary, align_footfalls
from human_fly.steps import qualify_touchdowns


def inspect(path):
    metrics=json.loads((path/'metrics.json').read_text())
    rows=json.loads((path/'telemetry.json').read_text())
    if any(r.get('aligned_balance',{}).get('measurement_version')!='aligned-centroidal-v1' for r in rows):
        raise ValueError('Every frame must contain the aligned measurement version')
    current=[{**r,'balance':r['aligned_balance']} for r in rows]
    mass=current[0]['balance']['targets']['mass_kg']
    clearance=[{s:r['balance']['feet'][s]['clearance_m'] for s in ('r','l')} for r in current]
    loaded=qualify_touchdowns(current,clearance,mass)
    end=metrics['physical_fall']['time'] if metrics['physical_fall'] else metrics['simulation_seconds']
    events=[e for e in loaded['events'] if e['qualified_load_bearing_touchdown'] and e['time']<end]
    pref=[r['balance'] for r in current if r['time']<end]
    total=np.asarray([r['whole_body_angular_momentum'] for r in pref])
    arms=np.asarray([np.asarray(r['angular_by_region_kg_m2_s']['right-arm'])+r['angular_by_region_kg_m2_s']['left-arm'] for r in pref])
    return {'recovery':recovery_summary(current,metrics),'load_bearing_steps':loaded,
            'qualified_prefall_events':events,'prefall_end_seconds':end,
            'whole_body_L_rms_xyz_kg_m2_s':np.sqrt(np.mean(total**2,axis=0)).tolist(),
            'arms_L_rms_xyz_kg_m2_s':np.sqrt(np.mean(arms**2,axis=0)).tolist(),
            'scope':'Current kinematics with recorded solver loads 2 ms earlier, sampled every 20 ms. Qualified landings require clearance and sustained load; an early or unmatched landing alone is not an adaptive recovery step.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);args=parser.parse_args()
    reports={}
    for path in sorted(args.root.glob('*/seed-*')):
        if not (path/'metrics.json').exists():continue
        reports[path]=inspect(path)
    for path,report in reports.items():
        calm=reports.get(args.root/'calm'/path.name)
        report['matched_calm_steps']=align_footfalls(report['qualified_prefall_events'],
            calm['qualified_prefall_events'] if calm else [],calm['prefall_end_seconds'] if calm else 0.)
        (path/'aligned-analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    summary={'episodes':len(reports),'qualified_load_bearing_contacts':sum(len(r['qualified_prefall_events']) for r in reports.values()),
             'classifications':{str(p.relative_to(args.root)):r['recovery']['classification'] for p,r in reports.items()}}
    (args.root/'aligned-analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='classifications'}),flush=True)


if __name__=='__main__':main()
