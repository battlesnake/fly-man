"""Native full-body timing/isolation verification on a training start, without learning."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import mujoco
import numpy as np

from human_fly.balance import sample_balance
from human_fly.measurements import AlignedBalanceSampler
from human_fly.runtime import ZONE
from human_fly.stage0 import load_components,sha256,source_manifest


def main():
    output=Path(sys.argv[1]);output.mkdir(parents=True,exist_ok=False)
    with (output/'tests.log').open('x') as log:
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_measurements.py','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
    source=Path('artifacts/fullbody/teacher-rescue-20261031/teacher/calm/seed-400/traces.npz')
    with np.load(source) as trace:actions=trace['policy_action'][:150].copy()
    env,norm,_,config=load_components('zero',False,20,'full')
    base=env.unwrapped;m,d=base.model,base.data
    env.reset(seed=400)
    sampler=AlignedBalanceSampler(base)
    twin=mujoco.MjData(m);prelast=mujoco.MjData(m)
    mujoco.mj_copyData(twin,m,d)
    state_spec=mujoco.mjtState.mjSTATE_INTEGRATION
    state_a=np.empty(mujoco.mj_stateSize(m,state_spec));state_b=np.empty_like(state_a)
    rows=[];differences=[];timings=[];started=time.perf_counter()
    try:
        for action in actions:
            d.ctrl[:]=twin.ctrl[:]=env.action(action)
            d.xfrc_applied[:]=0;d.xfrc_applied[m.body('humerus_r').id,1]=50. if 1.<=d.time<1.12 else 0.
            twin.xfrc_applied[:]=d.xfrc_applied
            mujoco.mj_step(m,d,nstep=base.frame_skip)
            for j in range(base.frame_skip):
                if j==base.frame_skip-1:mujoco.mj_copyData(prelast,m,twin)
                mujoco.mj_step(m,twin)
            mujoco.mj_rnePostConstraint(m,d);mujoco.mj_rnePostConstraint(m,twin)
            legacy=sample_balance(base)
            before=time.perf_counter();row=sampler.sample();timings.append(time.perf_counter()-before)
            # The sampler must not alter even the cached native policy fields.
            mujoco.mj_getState(m,d,state_a,state_spec);mujoco.mj_getState(m,twin,state_b,state_spec)
            np.testing.assert_array_equal(state_a,state_b)
            for key in ('xpos','xmat','xipos','qacc','qacc_warmstart','cvel','qfrc_constraint','actuator_force','ctrl'):
                np.testing.assert_array_equal(getattr(d,key),getattr(twin,key))
            # Independently recompute at the saved state before the final substep.
            mujoco.mj_kinematics(m,prelast);mujoco.mj_comPos(m,prelast)
            mujoco.mj_comVel(m,prelast);mujoco.mj_subtreeVel(m,prelast)
            np.testing.assert_allclose(row['solver_state']['com_world'],prelast.subtree_com[base.pelvis_id],atol=1e-12)
            np.testing.assert_allclose(row['solver_state']['linear_momentum_kg_m_s'],sampler.mass*prelast.subtree_linvel[base.pelvis_id],atol=1e-10)
            np.testing.assert_allclose(row['solver_state']['angular_momentum_kg_m2_s'],prelast.subtree_angmom[base.pelvis_id],atol=1e-10)
            np.testing.assert_allclose(legacy['com_velocity_world'],prelast.subtree_linvel[base.pelvis_id],atol=1e-12)
            np.testing.assert_allclose(np.sum(list(row['angular_by_region_kg_m2_s'].values()),axis=0),row['whole_body_angular_momentum'],atol=1e-12)
            differences.append([np.max(np.abs(np.asarray(row[key])-legacy[key])) for key in
                                ('com_world','com_velocity_world','whole_body_angular_momentum')])
            rows.append(row)
        report={'created_at':datetime.now(ZONE).isoformat(),'source':str(source),'source_sha256':sha256(source),
                'seed':400,'frames':len(rows),'physics_steps':len(rows)*base.frame_skip,
                'integrator':int(m.opt.integrator),'physics_dt':float(m.opt.timestep),'control_dt':float(base.dt),
                'bit_identical_integration_and_policy_caches':True,
                'legacy_values_match_last_preintegration_state':True,
                'max_current_vs_legacy_com_m_velocity_m_s_L_kg_m2_s':np.max(differences,axis=0).tolist(),
                'last_substep_momentum_residual_Ns_max_abs':float(np.max(np.abs([r['last_substep_momentum_residual_Ns'] for r in rows]))),
                'sampler_seconds_mean':float(np.mean(timings)),'sampler_seconds_max':float(max(timings)),
                'elapsed_loop_seconds':time.perf_counter()-started,'assets':source_manifest('full'),
                'scope':'Training-start physics diagnostic with replayed actions, not closed-loop recovery or controller evaluation. Current kinematics are aligned; forces are explicitly one native substep earlier. Momentum residual includes integration discretization.'}
        (output/'measurements.json').write_text(json.dumps(rows)+'\n')
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        for p in [Path(__file__),Path('human_fly/measurements.py'),Path('tests/test_measurements.py')]:shutil.copy2(p,output/p.name)
        print(json.dumps({k:v for k,v in report.items() if k!='assets'}),flush=True)
    finally:norm.close()


if __name__=='__main__':main()
