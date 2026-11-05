"""Regional teacher takeovers on the successful training-state rescue example."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from human_fly.balance import stable
from human_fly.imitation import Student
from human_fly.stage0 import load_components,record_episode,source_manifest,sha256
from human_fly.teacher_rescue import TeacherRescue


class RegionalRescue(TeacherRescue):
    def __init__(self,base,student,teacher,indices,region):
        super().__init__(base,student,teacher,True)
        self.indices=indices;self.controller_type=f'graph_teacher_{region}_rescue'

    def predict(self,observation,deterministic=True):
        action,state=super().predict(observation,deterministic)
        if self.teacher_selected[-1]:
            candidate,_=self.student.predict(observation,deterministic=True)
            candidate=candidate.copy();candidate[self.indices]=action[self.indices]
            return candidate,state
        return action,state


root=Path('artifacts/fullbody/teacher-rescue-20261031')
output=root/'regional';output.mkdir(exist_ok=False)
torch.set_num_threads(2)
checkpoint=Path('artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt')
student=Student(checkpoint,backend='compiled')
env,norm,teacher,config=load_components('teacher',False,20,'full')
groups=json.loads(Path('configs/fullbody-actuator-groups.json').read_text())
assert groups['actuator_names']==[env.unwrapped.model.actuator(i).name for i in range(700)]
regions={'legs':groups['leg_indices'],'upper':sorted(set(range(700))-set(groups['leg_indices'])),'arms':groups['arm_indices']}
scenarios=[s for s in json.loads((root/'scenarios.json').read_text()) if s['name'] in ('calm','sequence-0.1')]
manifest=source_manifest('full');manifest.update(config=config,checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
    script_sha256=sha256(Path(__file__)),scope='Teacher-region intervention on one training seed, not new fly learning or isolated arm-momentum attribution')
comparisons=[]
try:
    for region,indices in regions.items():
        for scenario in scenarios:
            folder=output/region/scenario['name'];folder.mkdir(parents=True)
            (folder/'manifest.json').write_text(json.dumps({**manifest,'disturbances':scenario['config'],'teacher_region':region,'teacher_actuator_indices':indices},indent=2)+'\n')
            controller=RegionalRescue(env.unwrapped,student,teacher,indices,region)
            path=folder/'seed-406'
            m=record_episode(env,norm,controller,'student',406,path,800,0,False,cycle_frame=1,
                disturbance_config=scenario['config'],continue_after_failure=True)
            rows=json.loads((path/'telemetry.json').read_text());start=rows[-1]['time']
            for row in reversed(rows):
                if not stable(row['balance']): break
                start=row['time']
            full=root/'rescue'/scenario['name']/'seed-406'
            full_metrics=json.loads((full/'metrics.json').read_text())
            assert abs(controller.trigger.time-full_metrics['rescue']['takeover_time'])<1e-9
            count=controller.takeover_step
            with np.load(root/'baseline'/scenario['name']/'seed-406/traces.npz') as baseline,np.load(full/'traces.npz') as complete,np.load(path/'traces.npz') as changed:
                for key in ('qpos','qvel','act'): np.testing.assert_array_equal(baseline[key][:count+1],changed[key][:count+1])
                np.testing.assert_array_equal(baseline['policy_action'][:count],changed['policy_action'][:count])
                other=sorted(set(range(700))-set(indices))
                np.testing.assert_array_equal(changed['policy_action'][count,indices],complete['policy_action'][count,indices])
                np.testing.assert_array_equal(changed['policy_action'][count,other],baseline['policy_action'][count,other])
            m['rescue']={'takeover_time':controller.trigger.time,'takeover_step':count,'teacher_region':region,
                'teacher_controlled_muscles':len(indices),'final_stable_dwell_seconds':rows[-1]['time']-start,
                'common_prefix_steps_bit_identical':count,'first_takeover_action_partition_verified':True,
                'scope':'Selected muscles switch to teacher feedback; remaining muscles retain graph feedback. Both can diverge later as body states change.'}
            (path/'metrics.json').write_text(json.dumps(m,indent=2)+'\n')
            item={'region':region,'scenario':scenario['name'],'fall':m['physical_fall'],'invalid':m['invalid_transition'],'rescue':m['rescue']}
            comparisons.append(item);(output/'comparisons.json').write_text(json.dumps(comparisons,indent=2)+'\n');print(json.dumps(item),flush=True)
finally: norm.close()
# Release native models before validation/rendering children load theirs.
os.execv(sys.executable,[sys.executable,'-u','-B','-m','scripts.finish_teacher_rescue'])
