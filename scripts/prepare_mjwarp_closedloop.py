"""Native controls and exact float32 observation-bridge prerequisites."""
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from human_fly.imitation import Student
from human_fly.observations import CycleFrame
from human_fly.stage0 import load_components,record_episode,sha256,source_manifest
from human_fly.warp_bridge import FIELDS,CAPACITIES,JAB,native_clock,reference,mirror,observation
from scripts.mjwarp_tools import load_warp,put_pinned_model,array_bytes


def main():
    root=Path('artifacts/verification/mjwarp-closedloop-20261102')
    root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    selected=json.loads(Path('configs/retained-controller.json').read_text())
    checkpoint=Path(selected['checkpoint']); assert sha256(checkpoint)==selected['checkpoint_sha256']
    wp,mjw,versions=load_warp('cpu')
    env,norm,teacher,config=load_components('teacher',False,20,'full')
    base=env.unwrapped; frame=CycleFrame(base,1)
    student=Student(checkpoint,backend='compiled')
    wm,conversion=put_pinned_model(base.model,mjw,wp)
    manifest={**source_manifest('full'),'config':config,'checkpoint':str(checkpoint),
        'checkpoint_sha256':sha256(checkpoint),'versions_warp':versions,'conversion':conversion,
        'capacities':CAPACITIES,'scope':'Training-only native/float32-bridge compatibility; no fitting or final-test exposure.'}
    audits=[];cases=[]
    try:
        for seed in (650,651):
            env.reset(seed=seed)
            original={k:getattr(base.data,k).copy() for k in FIELDS}
            native_raw,native_obs=observation(base,norm,frame)
            native_actions={name:actor.predict(native_obs,deterministic=True)[0] for name,actor in (('teacher',teacher),('graph',student))}
            wd=mjw.put_data(base.model,base.data,nworld=1,**CAPACITIES)
            size=array_bytes(wm,wp)+array_bytes(wd,wp);assert size<100_000_000
            for key,value in original.items():getattr(base.data,key)[:]=value.astype(np.float32).astype(np.float64)
            expected_raw,expected_obs=observation(base,norm,frame)
            expected_actions={name:actor.predict(expected_obs,deterministic=True)[0] for name,actor in (('teacher',teacher),('graph',student))}
            mirror(base,wd)
            for key,value in original.items():np.testing.assert_array_equal(getattr(base.data,key),value.astype(np.float32).astype(np.float64))
            actual_raw,actual_obs=observation(base,norm,frame)
            np.testing.assert_array_equal(actual_raw,expected_raw);np.testing.assert_array_equal(actual_obs,expected_obs)
            errors={}
            for name,actor in (('teacher',teacher),('graph',student)):
                a=actor.predict(actual_obs,deterministic=True)[0]
                np.testing.assert_array_equal(a,expected_actions[name])
                errors[name]=float(np.max(np.abs(a-native_actions[name])))
                assert errors[name]<.001
            audits.append({'seed':seed,'float32_roundtrip_exact':True,'normalized_roundtrip_exact':True,'actions_roundtrip_exact':True,
                'native_vs_float32_raw_max':float(np.max(np.abs(native_raw-actual_raw))),
                'native_vs_float32_normalized_max':float(np.max(np.abs(native_obs-actual_obs))),
                'native_vs_float32_action_max':errors,'model_data_array_bytes':size})
        for mode,actor in (('teacher',teacher),('graph',student)):
            for scenario,disturbance in (('calm',{}),('right-jab',JAB)):
                parent=root/'native'/mode/scenario;parent.mkdir(parents=True)
                (parent/'manifest.json').write_text(json.dumps({**manifest,'mode':mode,'disturbances':disturbance,'seeds':[650,651]},indent=2)+'\n')
                for seed in (650,651):
                    folder=parent/f'seed-{seed}'
                    metrics=record_episode(env,norm,actor,mode if mode=='teacher' else 'student',seed,folder,400,0,False,
                        cycle_frame=1,disturbance_config=disturbance,continue_after_failure=True,aligned_balance=True)
                    with np.load(folder/'traces.npz') as trace:
                        times=native_clock(len(trace['state_time'])-1)
                        np.testing.assert_array_equal(times,trace['state_time'])
                        for i,target in enumerate(trace['reference_target']):
                            np.testing.assert_array_equal(reference(base,times[i])[0],target)
                    row={'mode':mode,'scenario':scenario,'seed':seed,'episode':str(folder),'trace_sha256':sha256(folder/'traces.npz'),
                         'fall':metrics['physical_fall'],'invalid':metrics['invalid_transition'],'recorded_seconds':metrics['simulation_seconds']}
                    cases.append(row);print(json.dumps(row),flush=True)
        report={**manifest,'passed':True,'bridge_audits':audits,'native_cases':cases}
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        for file in (__file__,'human_fly/warp_bridge.py','ops/mjwarp-closedloop-20261102.md'):
            shutil.copy2(file,root/Path(file).name)
        print(json.dumps({'passed':True,'bridge_audits':audits,'native_cases':len(cases)}),flush=True)
    finally:norm.close()


if __name__=='__main__':main()
