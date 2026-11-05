"""Audit articulated push feedback and recompute fixed-band recovery from saved data."""
import argparse
from collections import Counter
import json
from pathlib import Path

import mujoco
import numpy as np

from human_fly.balance import recovery_summary
from scripts.audit_control import MODELS, compare, digest


def analyze(args):
    model = mujoco.MjModel.from_xml_path(str(MODELS/'MS-Human-700.xml'))
    leg_model = mujoco.MjModel.from_xml_path(str(MODELS/'MS-Human-700-Locomotion.xml'))
    leg_names = {leg_model.actuator(i).name for i in range(leg_model.nu)}
    legs = np.asarray([model.actuator(i).name in leg_names for i in range(model.nu)])
    assert legs.sum()==100 and (~legs).sum()==600
    joint_names = ('L5_S1_FE','L5_S1_LB','L5_S1_AR','T12_L1_FE',
                   'shoulder_elv_r','shoulder_elv_l','shoulder_rot_r','shoulder_rot_l',
                   'elbow_flexion_r','elbow_flexion_l')
    joints = {name:int(model.joint(name).qposadr[0]) for name in joint_names}
    rows = []
    pairs = []
    for file in sorted(args.root.glob('*/seed-*/metrics.json')):
        metrics = json.loads(file.read_text())
        telemetry = json.loads((file.parent/'telemetry.json').read_text())
        recovery = recovery_summary(telemetry,metrics)
        rows.append({'episode':str(file.parent),'scenario':file.parent.parent.name,
                     'seed':metrics['seed'],'fall':metrics['physical_fall'],
                     'duration':metrics['simulation_seconds'],'recovery':recovery})
        if not metrics['disturbances']['config'].get('push'):
            continue
        calm_path = args.root/f'calm/seed-{metrics["seed"]}/traces.npz'
        pushed_path = file.parent/'traces.npz'
        if not calm_path.exists():
            continue
        with np.load(calm_path) as calm, np.load(pushed_path) as pushed:
            active = np.flatnonzero(np.linalg.norm(pushed['external_force'][:,1],axis=1))
            if not len(active) or len(calm['policy_action'])<=active[0]:
                continue
            paired = compare(calm_path,pushed_path)
            paired['upper_body_feedback'] = []
            for sample in paired['samples']:
                index = round((paired['push_start_seconds']+sample['seconds_after_push_start'])/.02)
                action_difference = pushed['applied_action'][index]-calm['applied_action'][index]
                paired['upper_body_feedback'].append({
                    'seconds_after_push_start':sample['seconds_after_push_start'],
                    'upper_control_mae':float(np.abs(action_difference[~legs]).mean()),
                    'leg_control_mae':float(np.abs(action_difference[legs]).mean()),
                    'joint_difference_degrees':{name:float(np.rad2deg(pushed['qpos'][index,address]-calm['qpos'][index,address])) for name,address in joints.items()}})
            pairs.append(paired)
    summary = {scenario:{'trials':len(selected),'falls':sum(r['fall'] is not None for r in selected),
                         'recovery':dict(Counter(r['recovery']['classification'] for r in selected))}
               for scenario in sorted({r['scenario'] for r in rows})
               if (selected := [r for r in rows if r['scenario']==scenario])}
    report = {'summary':summary,'episodes':rows,'paired_pushes':pairs,
              'upper_actuators':[model.actuator(i).name for i in np.flatnonzero(~legs)],
              'classification_code_sha256':digest(Path('human_fly/balance.py')),
              'scope':'Saved-trajectory analysis. Feedback changes are not evidence of causal arm benefit. Recovery is bounded to the observed horizon.'}
    with (args.root/'physical-analysis.json').open('x') as out:
        json.dump(report,out,indent=2); out.write('\n')
    print(json.dumps({'root':str(args.root),'paired_pushes':len(pairs),'summary':summary}),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    analyze(p.parse_args())
