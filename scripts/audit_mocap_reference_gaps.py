"""Offline clearance summary of existing references; no new physics or learning."""
import json
from pathlib import Path
import numpy as np
from human_fly.stage0 import sha256


def main():
    source=Path('artifacts/mocap/oriented-curriculum-20261104/report.json')
    report=json.loads(source.read_text()); rows=[]
    for item in report['clips']:
        if not item['kinematic_screen_passed']: continue
        path=Path(item['reference']); assert sha256(path)==item['reference_sha256']
        with np.load(path) as a:
            gap=a['floor_minimum']; delta=a['model_markers'][-1,0]-a['model_markers'][0,0]
            rows.append({'id':item['id'],'split':item['split'],'min_foot_gap_m_quantiles':np.quantile(gap,[0,.5,.9,1]).tolist(),
                         'both_feet_above_2cm_fraction':float(np.mean(gap>.02)),
                         'both_feet_above_5cm_fraction':float(np.mean(gap>.05)),
                         'root_displacement_m':delta.tolist()})
    out=Path('artifacts/mocap/reference-gap-audit-20261104');out.mkdir(exist_ok=False)
    result={'complete':True,'source_sha256':sha256(source),'rows':rows,
            'scope':'Geometry only. Clearance is not actual contact, load-bearing support or dynamic feasibility.'}
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
