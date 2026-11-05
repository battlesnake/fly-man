"""Replay calm upper-body commands while retaining the controller's leg feedback."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import load_components, record_episode, sha256, source_manifest
from human_fly.imitation import Student


class UpperReplay:
    controller_type = 'teacher_upper_replay'

    def __init__(self, teacher, actions, upper, region='upper'):
        self.teacher,self.actions,self.upper = teacher,actions,upper
        self.balance_feature_version=getattr(teacher,'balance_feature_version',None)
        self.controller_type=f'teacher_{region}_replay'
        if getattr(teacher,'controller_type',None)=='graph':
            self.controller_type=f'graph_{region}_replay'
            self.training_steps=teacher.training_steps
            self.algorithm=teacher.algorithm
        self.index = 0
        self.exhausted_at_step = None

    def predict(self, observation, deterministic=True):
        action,state = self.teacher.predict(observation,deterministic=deterministic)
        action = action.copy()
        if self.index >= len(self.actions) and self.exhausted_at_step is None:
            self.exhausted_at_step = self.index
        action[self.upper] = self.actions[min(self.index,len(self.actions)-1),self.upper]
        self.index += 1
        return action,state


def main(args):
    torch.set_num_threads(2)
    env,norm,teacher,config = load_components('zero' if args.checkpoint else 'teacher',False,args.cycles,'full')
    if args.checkpoint:
        teacher=Student(args.checkpoint,backend='compiled')
        baseline_manifest=json.loads((args.baseline/'calm/manifest.json').read_text())
        if baseline_manifest['checkpoint_sha256']!=sha256(args.checkpoint):
            raise ValueError('Calm replay baseline differs from the intervention checkpoint')
    grouping = json.loads((ROOT/'configs/fullbody-actuator-groups.json').read_text())
    names=[env.unwrapped.model.actuator(i).name for i in range(700)]
    assert names==grouping['actuator_names']
    selected = grouping['arm_indices'] if args.region=='arms' else sorted(set(range(700))-set(grouping['leg_indices']))
    upper=np.zeros(700,dtype=bool); upper[selected]=True
    assert upper.sum()==(122 if args.region=='arms' else 600)
    region_label='shoulder/arm' if args.region=='arms' else 'torso/arm'
    scenarios = [s for s in json.loads(args.scenarios.read_text()) if s['name'] in args.only]
    if len(scenarios)!=len(args.only):
        raise ValueError('Unknown or repeated scenario')
    args.output.mkdir(parents=True,exist_ok=False)
    manifest = source_manifest('full')
    manifest.update(created_at=datetime.now(ZONE).isoformat(),config=config,torch_threads=2,
                    script_sha256=sha256(Path(__file__)),seeds=args.seeds,scenarios=args.only,
                    checkpoint=str(args.checkpoint) if args.checkpoint else None,
                    checkpoint_sha256=sha256(args.checkpoint) if args.checkpoint else None,
                    intervention=f'{int(upper.sum())} {region_label} commands replayed from the matched calm controller; the remaining {700-int(upper.sum())} muscle commands retain the same feedback law',
                    region=args.region,replayed_actuator_indices=selected,replayed_actuator_names=[names[i] for i in selected],
                    interpretation='Retained feedback commands can diverge because body states change. Measures a net closed-loop intervention, not an isolated arm-momentum mechanism.',
                    scope='Fly controller diagnostic; no new learning' if args.checkpoint else 'Teacher diagnostic only; not fly learning')
    shutil.copy2(__file__,args.output/Path(__file__).name)
    rows = []
    try:
        for scenario in scenarios:
            out = args.output/scenario['name']; out.mkdir()
            (out/'manifest.json').write_text(json.dumps({**manifest,'disturbances':scenario['config']},indent=2)+'\n')
            for seed in args.seeds:
                calm_file = args.baseline/f'calm/seed-{seed}/traces.npz'
                normal_file = args.baseline/scenario['name']/f'seed-{seed}/traces.npz'
                calm_metrics=json.loads((calm_file.parent/'metrics.json').read_text())
                if calm_metrics['physical_fall'] or calm_metrics.get('invalid_transition'):
                    raise ValueError('Use a calm source that remains valid and does not fall through the intervention horizon')
                with np.load(calm_file) as archive:
                    actions = archive['policy_action'].copy()
                controller = UpperReplay(teacher,actions,upper,args.region)
                # Mark this as a diagnostic controller, never as teacher training labels.
                row = record_episode(env,norm,controller,'student',seed,out/f'seed-{seed}',args.max_steps,0,False,
                                     cycle_frame=1,disturbance_config=scenario['config'],continue_after_failure=True)
                row['intervention'] = {k:manifest[k] for k in ('intervention','interpretation','scope','region')}
                row['intervention'].update(calm_trace=str(calm_file),calm_trace_sha256=sha256(calm_file),
                                           replay_exhausted_at_step=controller.exhausted_at_step,
                                           exhaustion_behavior='hold final calm command; may occur only during fall aftermath')
                if controller.exhausted_at_step is not None:
                    assert row['physical_fall'] and row['physical_fall']['time'] <= len(actions)*.02+1e-9
                with np.load(normal_file) as normal, np.load(out/f'seed-{seed}/traces.npz') as changed:
                    # Wind may start before the first pulse. Use actual recorded
                    # forcing, including sequences, to delimit the common prefix.
                    forced=np.flatnonzero(np.linalg.norm(normal['external_force'],axis=(1,2))>0)
                    count=int(forced[0])+1 if len(forced) else min(len(normal['qpos']),len(changed['qpos']))
                    for key in ('qpos','qvel','act'):
                        np.testing.assert_array_equal(normal[key][:count],changed[key][:count])
                    row['intervention']['matched_prefix_bit_identical'] = True
                    if not len(forced):
                        np.testing.assert_array_equal(normal['policy_action'],changed['policy_action'])
                (out/f'seed-{seed}/metrics.json').write_text(json.dumps(row,indent=2)+'\n')
                normal_metrics = json.loads((normal_file.parent/'metrics.json').read_text())
                rows.append({'scenario':scenario['name'],'seed':seed,'feedback_fall':normal_metrics['physical_fall'],
                             'replayed_upper_fall':row['physical_fall'],'feedback_recovery':normal_metrics['recovery'],
                             'replayed_upper_recovery':row['recovery'],'intervention':row['intervention'],
                             'replayed_region_fall':row['physical_fall'],'replayed_region_recovery':row['recovery'],
                             'legacy_key_note':'replayed_upper_* aliases refer to the selected region; consult intervention.region'})
                (args.output/'comparisons.json').write_text(json.dumps(rows,indent=2)+'\n')
                print(json.dumps(rows[-1]),flush=True)
    finally:
        norm.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,default=ROOT/'artifacts/fullbody/teacher-diagnostics-20261030')
    p.add_argument('--checkpoint',type=Path,help='Optional fly checkpoint; otherwise intervene on the released teacher')
    p.add_argument('--region',choices=('upper','arms'),default='upper')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[100,101,102,103])
    p.add_argument('--only',nargs='+',default=['calm','shoulder-right-jab','shoulder-left-jab','back-shove','chest-backward-jab'])
    p.add_argument('--scenarios',type=Path,default=ROOT/'configs/fullbody-diagnostics.json')
    p.add_argument('--cycles',type=int,default=10)
    p.add_argument('--max-steps',type=int,default=600)
    main(p.parse_args())
