"""Diagnostic-only constraint acceleration shift; never used by live control."""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from human_fly.free_root import transfer,spatial_jacobian
from human_fly.free_teacher import Measurement,ScalarTeacherAdapter


def main():
    root=Path('artifacts/verification/free-teacher-feedback-20261105')
    prerequisite=json.loads((root/'force-terms-audit.json').read_text())
    assert prerequisite['force_terms']['covariant_bias']['maximum_error']<1e-7
    assert prerequisite['force_terms']['qfrc_actuator']['maximum_error']<1e-7
    assert prerequisite['force_terms']['qfrc_passive']['maximum_error']<1e-7
    output=root/'constraint-covariance-audit.json';assert not output.exists()
    old=mujoco.MjModel.from_xml_path('/home/mark/tmp/human-fly/sources/msgym/msgym/MS-Human-700/MS-Human-700.xml')
    new=mujoco.MjModel.from_binary_path('artifacts/verification/free-root-20261104/model.mjb')
    a,b=mujoco.MjData(old),mujoco.MjData(new);adapter=ScalarTeacherAdapter(old,new)
    rows=[]
    report=dict(completed=False,cases=rows,physical_substeps=0,teacher_calls=0,learned_updates=0,
                scope='Diagnostic intervention in constraint reference acceleration only; not a model change, teacher observation or controller.')
    try:
        for seed in (14,15):
            with np.load(f'artifacts/imitation/fullbody-teacher-train/seed-{seed}/traces.npz') as archive:
                states=archive['integration_state'][[40,120,220,300]].copy()
            for index,saved in zip((40,120,220,300),states):
                old.opt.disableflags=0;new.opt.disableflags=0
                mujoco.mj_resetData(old,a);mujoco.mj_setState(old,a,saved,mujoco.mjtState.mjSTATE_INTEGRATION);mujoco.mj_forward(old,a)
                transfer(old,a,new,b);mujoco.mj_forward(new,b)
                def mapped():return adapter.acceleration(Measurement.capture(b,[old.body('sternum').id],old.body('pelvis').id))
                original=mapped();expected=a.qacc.copy()
                transform=np.eye(old.nv)
                transform[:6,:6]=np.linalg.solve(spatial_jacobian(old,a,old.body('pelvis').id)[:,:6],spatial_jacobian(new,b,new.body('pelvis').id)[:,:6])
                convective=original-transform@b.qacc
                projected=np.zeros(a.nefc);mujoco.mj_mulJacVec(old,a,projected,convective)
                actual_shift=a.efc_b-b.efc_b
                shift_error=float(np.abs(projected-actual_shift).max())
                uncorrected=float(np.abs(expected-original).max())
                # Analytic counterfactual only. These changed native fields are
                # never saved as a model or passed into the physical teacher run.
                b.efc_aref[:]-=projected
                mujoco.mj_fwdConstraint(new,b)
                corrected=float(np.abs(expected-mapped()).max())
                old.opt.disableflags=int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
                new.opt.disableflags=int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
                mujoco.mj_forward(old,a);mujoco.mj_forward(new,b)
                unconstrained=float(np.abs(a.qacc-mapped()).max())
                item=dict(seed=seed,index=index,uncorrected_acceleration_error=uncorrected,
                          predicted_constraint_shift_error=shift_error,
                          diagnostic_shifted_acceleration_error=corrected,
                          no_constraint_acceleration_error=unconstrained)
                rows.append(item);print(json.dumps(item),flush=True)
        report['completed']=True
    finally:
        with Path(__file__).open('rb') as stream:report['code_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
        output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
