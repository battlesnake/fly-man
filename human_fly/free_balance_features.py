"""Sixteen current-state balance features; no clock, reference or applied load."""
import mujoco
import numpy as np
from human_fly.steps import capsule_floor_clearance

NAMES=tuple([f'com_velocity_{axis}' for axis in 'xyz']+
            [f'angular_momentum_scaled_{axis}' for axis in 'xyz']+
            [f'{side}_heel_minus_com_{axis}' for side in ('r','l') for axis in 'xyz']+
            ['right_clearance_scaled','left_clearance_scaled','upright_cosine','pelvis_height'])
VERSION='free-body-current-balance16-v1'


class BalanceFeatures:
    def __init__(self,model):
        self.model=model;self.data=mujoco.MjData(model)
        self.root=model.body('pelvis').id;self.upper=model.body('thoracic1').id
        self.floor=model.geom('floor').id;self.mass=float(model.body_subtreemass[self.root])
        non_arena_mass = sum(
            float(model.body_mass[i]) for i in range(model.nbody)
            if not str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith('arena_')
        )
        assert np.isclose(self.mass, non_arena_mass) and model.npair == 0
        assert model.geom_type[self.floor]==mujoco.mjtGeom.mjGEOM_PLANE
        self.heel={side:model.body(f'calcn_{side}').id for side in ('r','l')}
        self.geoms={}
        for side in ('r','l'):
            bodies={model.body(f'{name}_{side}').id for name in ('talus','calcn','toes')}
            self.geoms[side]=[i for i in range(model.ngeom) if model.geom_bodyid[i] in bodies and
                ((model.geom_contype[i]&model.geom_conaffinity[self.floor]) or
                 (model.geom_contype[self.floor]&model.geom_conaffinity[i]))]
        assert all(ids and all(model.geom_type[i]==mujoco.mjtGeom.mjGEOM_CAPSULE for i in ids) for ids in self.geoms.values())
        # One-metre characteristic length, matching the centroidal dimensional
        # scaling; final standardization uses qualified TRAINING rows only.
        self.angular_scale=self.mass*np.sqrt(-float(model.opt.gravity[2]))
        assert self.angular_scale>0

    def sample(self,source):
        m,d=self.model,self.data
        mujoco.mj_copyData(d,m,source)
        mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d);mujoco.mj_comVel(m,d);mujoco.mj_subtreeVel(m,d)
        np.testing.assert_allclose(d.geom_xmat[self.floor].reshape(3,3)[:,2],[0,0,1],rtol=0,atol=1e-10)
        com=d.subtree_com[self.root];floor=float(d.geom_xpos[self.floor,2]);axis=d.xpos[self.upper]-d.xpos[self.root]
        raw=np.r_[
            d.subtree_linvel[self.root],
            d.subtree_angmom[self.root]/self.angular_scale,
            d.xpos[self.heel['r']]-com,
            d.xpos[self.heel['l']]-com,
            min(capsule_floor_clearance(d.geom_xpos[g],d.geom_xmat[g],m.geom_size[g,0],m.geom_size[g,1],floor)
                for g in self.geoms['r'])/.1,
            min(capsule_floor_clearance(d.geom_xpos[g],d.geom_xmat[g],m.geom_size[g,0],m.geom_size[g,1],floor)
                for g in self.geoms['l'])/.1,
            axis[2]/max(np.linalg.norm(axis),1e-12),
            d.xpos[self.root,2]-floor,
        ]
        assert raw.shape==(16,) and np.isfinite(raw).all()
        return raw.astype(np.float32)
