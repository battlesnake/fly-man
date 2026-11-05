"""Analytic initial foot reactions on a private copy; no integration or control."""
from pathlib import Path
import hashlib
import mujoco
import numpy as np
from human_fly.measurements import ground_contacts,capsule_floor_clearance

BODY=Path('artifacts/verification/free-root-20261104/model.mjb')
BODY_SHA='66068bdc0ef98c2cd774b307ff3c124c78d40ca18b16b5597c5223b568fcb106'


class InitialSupport:
    def __init__(self):
        assert hashlib.sha256(BODY.read_bytes()).hexdigest()==BODY_SHA
        self.model=m=mujoco.MjModel.from_binary_path(str(BODY));self.data=mujoco.MjData(m)
        self.root=m.body('pelvis').id;self.floor=m.geom('floor').id
        self.weight=float(m.body_mass.sum()*np.linalg.norm(m.opt.gravity))
        self.feet={s:{m.body(f'{name}_{s}').id for name in ('talus','calcn','toes')} for s in ('r','l')}
        self.geoms={s:[i for i in range(m.ngeom) if m.geom_bodyid[i] in bodies and
            ((m.geom_contype[i]&m.geom_conaffinity[self.floor]) or (m.geom_contype[self.floor]&m.geom_conaffinity[i]))] for s,bodies in self.feet.items()}
        assert m.npair==0 and int(m.geom_type[self.floor])==int(mujoco.mjtGeom.mjGEOM_PLANE)
        assert all(ids and all(int(m.geom_type[i])==int(mujoco.mjtGeom.mjGEOM_CAPSULE) for i in ids) for ids in self.geoms.values())

    def evaluate(self,qpos,qvel,act,force,force_body,*,integration=None,controls=None):
        m,d=self.model,self.data;mujoco.mj_resetData(m,d)
        if integration is not None:
            mujoco.mj_setState(m,d,integration,mujoco.mjtState.mjSTATE_INTEGRATION)
            for name,value in zip(('qpos','qvel','act'),(qpos,qvel,act)):np.testing.assert_array_equal(getattr(d,name),value)
        else:d.qpos[:]=qpos;d.qvel[:]=qvel;d.act[:]=act;d.qacc_warmstart[:]=0
        d.ctrl[:]=0 if controls is None else controls
        assert not np.any(d.qfrc_applied)
        d.xfrc_applied[:]=0;d.xfrc_applied[int(force_body),:3]=force
        before=[d.qpos.copy(),d.qvel.copy(),d.act.copy()];t=float(d.time);warnings=d.warning.number.copy()
        mujoco.mj_forward(m,d)
        assert float(d.time)==t and np.array_equal(d.warning.number,warnings)
        for name,value in zip(('qpos','qvel','act'),before):np.testing.assert_array_equal(getattr(d,name),value)
        assert np.isfinite(d.qacc).all()
        contact=ground_contacts(m,d,d.subtree_com[self.root],self.feet,t)
        loads=np.array([contact['feet_normal_force_newtons'][s] for s in ('r','l')]);assert np.isfinite(loads).all()
        gap=np.array([min(capsule_floor_clearance(d.geom_xpos[i],d.geom_xmat[i],m.geom_size[i,0],m.geom_size[i,1],d.geom_xpos[self.floor,2]) for i in self.geoms[s]) for s in ('r','l')])
        iterations=int(np.max(d.solver_niter))
        return loads,gap,dict(time=t,solver_iterations=iterations,solver_iteration_limit=int(m.opt.iterations),
            solver_limit_hit=iterations>=int(m.opt.iterations),contacts=contact['contacts'])
