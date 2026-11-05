"""Pinned native model audit and exact two-second physical-input replay fixture."""
import json
from pathlib import Path
import shutil
import time
import mujoco
import numpy as np
from human_fly.stage0 import load_components, sha256, source_manifest


def main():
    source=Path('artifacts/fullbody/early-correction-20261102/baseline/right-jab-10Ns/seed-640')
    root=Path('artifacts/verification/mjwarp-native-fixture-20261102')
    root.mkdir(parents=True,exist_ok=False)
    metrics=json.loads((source/'metrics.json').read_text())
    env,norm,_,config=load_components('zero',False,20,'full')
    model=env.unwrapped.model
    data=mujoco.MjData(model)
    metadata=source_manifest('full')
    original=json.loads((source.parent/'manifest.json').read_text())
    assert metadata['files']==original['files'] and config==original['config']
    ncontrol=100;substeps=int(round(metrics['control_dt']/model.opt.timestep))
    assert substeps==10 and model.nu==700 and model.nq==model.nv==85
    collected={k:[] for k in ('qpos','qvel','act','time','ncon','nefc')}
    def record():
        for key in collected:
            value=getattr(data,key)
            collected[key].append(value.copy() if hasattr(value,'copy') else value)
    try:
        with np.load(source/'traces.npz') as trace:
            initial=trace['integration_state'][0].copy()
            mujoco.mj_setState(model,data,initial,metrics['state_spec'])
            record()
            ctrl=trace['applied_action'][:ncontrol].copy()
            wrench=np.zeros((ncontrol,model.nbody,6))
            started=time.perf_counter()
            for i in range(ncontrol):
                data.ctrl[:]=ctrl[i]
                for body,value in zip(trace['external_body_ids'][i],trace['external_wrench'][i]):
                    wrench[i,int(body)]+=value
                data.xfrc_applied[:]=wrench[i]
                for _ in range(substeps):
                    mujoco.mj_step(model,data);record()
                for key in ('qpos','qvel','act'):
                    np.testing.assert_array_equal(getattr(data,key),trace[key][i+1])
            elapsed=time.perf_counter()-started
        mjb=root/'model.mjb';mujoco.mj_saveModel(model,str(mjb))
        fixture=root/'fixture.npz'
        np.savez_compressed(fixture,initial_state=initial,ctrl=ctrl,xfrc_applied=wrench,
            **{k:np.asarray(v) for k,v in collected.items()})
        nconmax=max(64,2**int(np.ceil(np.log2(max(1,max(collected['ncon']))))+1))
        njmax=max(256,2**int(np.ceil(np.log2(max(1,max(collected['nefc']))))+1))
        assert nconmax<=512 and njmax<=4096,'Observed capacity exceeds declared small-batch envelope'
        def counts(values,enum):
            values,n=np.unique(values,return_counts=True)
            return {enum(int(v)).name:int(count) for v,count in zip(values,n)}
        report={**metadata,'source_episode':str(source),'source_trace_sha256':sha256(source/'traces.npz'),
            'model':str(mjb),'model_sha256':sha256(mjb),'fixture':str(fixture),'fixture_sha256':sha256(fixture),
            'state_spec':metrics['state_spec'],'physics_dt':model.opt.timestep,'control_dt':metrics['control_dt'],
            'native_replay_exact':True,'control_intervals':ncontrol,'physics_steps':ncontrol*substeps,
            'native_replay_seconds':elapsed,'native_physics_steps_per_second':ncontrol*substeps/elapsed,
            'sizes':{k:int(getattr(model,k)) for k in ('nq','nv','nu','na','nbody','ngeom','ntendon','nwrap','nsensor','nplugin','nflex')},
            'mass_kg':float(model.body_mass.sum()),'integrator':mujoco.mjtIntegrator(int(model.opt.integrator)).name,
            'solver':mujoco.mjtSolver(int(model.opt.solver)).name,'solver_iterations':int(model.opt.iterations),
            'solver_tolerance':model.opt.tolerance,'noslip_iterations':int(model.opt.noslip_iterations),
            'actuator_dynamics':counts(model.actuator_dyntype,mujoco.mjtDyn),
            'actuator_transmission':counts(model.actuator_trntype,mujoco.mjtTrn),
            'tendon_wrap_types':counts(model.wrap_type,mujoco.mjtWrap),
            'peak_native_contacts':max(collected['ncon']),'peak_native_constraints':max(collected['nefc']),
            'warp_capacities':{'nconmax':nconmax,'njmax':njmax},
            'scope':'Exact native open-loop replay of recorded physical inputs on one training start. No Warp or GPU execution, actor inference or learning result.'}
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        shutil.copy2(__file__,root/Path(__file__).name)
        print(json.dumps(report),flush=True)
    finally:norm.close()


if __name__=='__main__':main()
