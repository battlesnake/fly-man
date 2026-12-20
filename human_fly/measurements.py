"""Read-only, explicitly timed centroidal and ground-contact measurements.

Native mj_step advances integration state after calculating derived fields.
Keep the last solver's forces at their own timestamp, then refresh current
kinematics on a separate MjData. Never mj_forward the live policy environment.
"""
import mujoco
import numpy as np

from human_fly.centroidal import centroidal_targets
from human_fly.steps import capsule_floor_clearance


def measured_centroidal_targets(com, velocity, angular, mass, height, desired_velocity, gravity):
    """Preserve fallen-state telemetry when the pendulum approximation is undefined.

    Never clamp height to invent capture/placement targets below the ground.
    Nonfinite measurements still fail; finite below-floor states are explicitly
    flagged, retaining their measured momentum and the physical fall detector.
    """
    if not np.isfinite([*com, *velocity, *angular, mass, height, *desired_velocity, gravity]).all() or mass <= 0 or gravity <= 0:
        raise ValueError('Invalid measured centroidal state')
    if height > 0:
        return {**centroidal_targets(com, velocity, angular, mass, height,
                                    desired_velocity=desired_velocity, gravity=gravity),
                'pendulum_approximation_valid': True}
    error = np.asarray(velocity)[:2] - desired_velocity
    return {'mass_kg': float(mass), 'height_m': float(height),
            'linear_momentum_world_kg_m_s': (mass * np.asarray(velocity)).tolist(),
            'horizontal_momentum_error_kg_m_s': (mass * error).tolist(),
            'velocity_error_xy_m_s': error.tolist(), 'angular_momentum_com_kg_m2_s': np.asarray(angular).tolist(),
            'pendulum_approximation_valid': False, 'unavailable_reason': 'COM is not above the ground plane',
            **{key: None for key in ('angular_momentum_dimensionless', 'omega_per_second',
                'velocity_gain_per_second', 'stop_capture_world_xy_m', 'requested_horizontal_acceleration_m_s2',
                'braking_cmp_offset_from_com_xy_m', 'braking_cmp_world_xy_m')}}


def convex_hull_xy(points):
    points = sorted(set(tuple(map(float, p[:2])) for p in points))
    if len(points) <= 1:
        return points
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def chain(sequence):
        result = []
        for point in sequence:
            while len(result) >= 2 and cross(result[-2], result[-1], point) <= 0:
                result.pop()
            result.append(point)
        return result
    return chain(points)[:-1] + chain(reversed(points))[:-1]


def support_distance_xy(point, hull):
    """Unsigned distance to the closed hull, zero inside; None without support."""
    p = np.asarray(point, dtype=float)
    h = np.asarray(hull, dtype=float)
    if not len(h):
        return None
    if len(h) == 1:
        return float(np.linalg.norm(p-h[0]))
    edge = np.roll(h, -1, axis=0)-h
    delta = p-h
    cross = edge[:,0]*delta[:,1]-edge[:,1]*delta[:,0]
    if len(h) >= 3 and np.all(cross >= -1e-12):
        return 0.
    fraction = np.clip(np.sum(delta*edge,axis=1)/np.sum(edge*edge,axis=1),0,1)
    return float(np.min(np.linalg.norm(delta-fraction[:,None]*edge,axis=1)))


def ground_contacts(model, data, com, foot_bodies, solver_time):
    """Solver contact forces on the human; force-frame normal points geom1→geom2."""
    floor = model.geom('floor').id
    floor_z = float(data.geom_xpos[floor,2])
    origin = np.array([0.,0.,floor_z])
    force = np.zeros(3); moment = np.zeros(3); plane_moment = np.zeros(3)
    foot_force = {side:0. for side in foot_bodies}
    support = []; records = []; local = np.zeros(6)
    for index, contact in enumerate(data.contact[:data.ncon]):
        # geom1/geom2 are deprecated separate fields, not reliable aliases.
        # Warp get_data_into populates canonical geom, leaving old fields stale.
        geom1,geom2=map(int,contact.geom)
        if floor not in (geom1,geom2):
            continue
        other = geom2 if geom1 == floor else geom1
        body = int(model.geom_bodyid[other])
        if body == 0:
            continue
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ''
        if body_name.startswith('arena_'):
            continue
        mujoco.mj_contactForce(model,data,index,local)
        if not np.all(np.isfinite(local)):
            continue
        sign = 1. if geom1 == floor else -1.
        rotation = contact.frame.reshape(3,3).T
        f = sign*(rotation@local[:3]); torque = sign*(rotation@local[3:])
        position = contact.pos.copy()
        force += f
        moment += np.cross(position-com,f)+torque
        plane_moment += np.cross(position-origin,f)+torque
        side = next((s for s, bodies in foot_bodies.items() if body in bodies),None)
        normal = max(0.,float(local[0]))
        if side is not None:
            foot_force[side] += normal
            if normal > 2.:
                support.append(position[:2])
        records.append({'body':body,'geom':int(other),'foot':side,
                        'position_world_m':position.tolist(),'force_world_newtons':f.tolist(),
                        'torque_world_newton_metres':torque.tolist(),'normal_force_newtons':normal})
    cop = None
    if force[2] > 1e-6:
        cop = [-float(plane_moment[1])/force[2],float(plane_moment[0])/force[2],floor_z]
    return {'time':float(solver_time),'ground_force_world_newtons':force.tolist(),
            'ground_moment_about_com_newton_metres':moment.tolist(),
            'moment_origin_com_world_m':np.asarray(com).tolist(),
            'centre_of_pressure_world_m':cop,'feet_normal_force_newtons':foot_force,
            'support_hull_xy_m':convex_hull_xy(support),'contacts':records,
            'support_contact_threshold_newtons':2.,
            'scope':'Last native solver forces, without recomputation. Hull uses loaded foot contacts only; CoP includes all human-floor contacts. Friction/reach feasibility is not implied.'}


class AlignedBalanceSampler:
    """Use after reset/forward at t=0 or after mj_step with a supported integrator.

    Kinematics and momenta are current. Contact/solver state is one physics tick
    earlier after mj_step. Copying live MjData preserves solver caches and policy
    observation fields; all derived-field refreshes happen on the private copy.
    """
    def __init__(self, base):
        self.base = base
        self.model = m = base.model
        if int(m.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_RK4):
            raise ValueError('RK4 solver sample time is not supported by this sampler')
        self.root = base.pelvis_id
        self.data = mujoco.MjData(m)
        self.mass = float(m.body_subtreemass[self.root])
        non_arena_mass = sum(
            float(m.body_mass[i]) for i in range(m.nbody)
            if not str(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith('arena_')
        )
        if not np.isclose(self.mass, non_arena_mass):
            raise ValueError('Expected all dynamic mass inside the human root')
        self.foot_bodies = {side:{m.body(f'{name}_{side}').id for name in ('talus','calcn','toes')}
                            for side in ('r','l')}
        self.floor = m.geom('floor').id
        if int(m.geom_type[self.floor]) != int(mujoco.mjtGeom.mjGEOM_PLANE) or m.npair:
            raise ValueError('Expected a plane floor with no contact-pair overrides')
        self.foot_geoms = {side:[i for i in range(m.ngeom) if int(m.geom_bodyid[i]) in bodies and
            ((m.geom_contype[i]&m.geom_conaffinity[self.floor]) or
             (m.geom_contype[self.floor]&m.geom_conaffinity[i]))] for side,bodies in self.foot_bodies.items()}
        if any(not ids or any(int(m.geom_type[i]) != int(mujoco.mjtGeom.mjGEOM_CAPSULE) for i in ids)
               for ids in self.foot_geoms.values()):
            raise ValueError('Expected enabled foot capsule contact geometry')
        self.regions = {name:m.body(body).id for name,body in
                        [('right-arm','clavicle_r'),('left-arm','clavicle_l'),
                         ('right-leg','femur_r'),('left-leg','femur_l')]}

    def sample(self, desired_velocity=(1.,0.), include_contacts=True):
        m, source, d = self.model, self.base.data, self.data
        mujoco.mj_copyData(d,m,source)
        mujoco.mj_subtreeVel(m,d)
        solver_time = max(0.,float(source.time)-float(m.opt.timestep))
        solver_com = d.subtree_com[self.root].copy()
        solver_velocity = d.subtree_linvel[self.root].copy()
        solver_L = d.subtree_angmom[self.root].copy()
        contact = ground_contacts(m,d,solver_com,self.foot_bodies,solver_time) if include_contacts else None
        applied_force = d.xfrc_applied[1:,:3].sum(axis=0)
        applied_moment = (d.xfrc_applied[1:,3:]+np.cross(d.xipos[1:]-solver_com,d.xfrc_applied[1:,:3])).sum(axis=0)
        mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)
        mujoco.mj_comVel(m,d);mujoco.mj_subtreeVel(m,d)
        np.testing.assert_allclose(d.geom_xmat[self.floor].reshape(3,3)[:,2],[0,0,1],atol=1e-10)
        com = d.subtree_com[self.root].copy();velocity = d.subtree_linvel[self.root].copy()
        angular = d.subtree_angmom[self.root].copy()
        axis = d.xpos[m.body('thoracic1').id]-d.xpos[self.root]
        root_velocity = np.empty(6)
        mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,self.root,root_velocity,0)
        forward = d.xmat[self.root].reshape(3,3)[:,0]
        regions = {}
        for name,body in self.regions.items():
            orbital = np.cross(d.subtree_com[body]-com,
                               m.body_subtreemass[body]*(d.subtree_linvel[body]-velocity))
            regions[name] = (d.subtree_angmom[body]+orbital).tolist()
        regions['trunk-head-pelvis'] = (angular-np.sum(list(regions.values()),axis=0)).tolist()
        floor_z = float(d.geom_xpos[self.floor,2])
        targets = measured_centroidal_targets(com,velocity,angular,self.mass,float(com[2]-floor_z),
                                     desired_velocity=desired_velocity,gravity=float(-m.opt.gravity[2]))
        state = {'measurement_version':'aligned-centroidal-v1','time':float(d.time),
                 'com_world':com.tolist(),'com_velocity_world':velocity.tolist(),
                 'whole_body_angular_momentum':angular.tolist(),
                 'angular_by_region_kg_m2_s':regions,
                 'pelvis_angular_velocity_world':root_velocity[:3].tolist(),
                 'pelvis_height':float(d.xpos[self.root,2]),
                 'upright_cosine':float(axis[2]/max(np.linalg.norm(axis),1e-12)),
                 'heading_radians':float(np.arctan2(forward[1],forward[0])),
                 'hands_relative_com_m':{s:(d.xpos[m.body(f'hand_{s}').id]-com).tolist() for s in ('r','l')},
                 'feet':{s:{'position_world':d.xpos[m.body(f'calcn_{s}').id].tolist(),
                             'clearance_m':min(capsule_floor_clearance(d.geom_xpos[i],d.geom_xmat[i],
                                 m.geom_size[i,0],m.geom_size[i,1],floor_z) for i in ids)}
                         for s,ids in self.foot_geoms.items()},
                 'targets':targets,'solver_state':{'time':solver_time,'com_world':solver_com.tolist(),
                     'linear_momentum_kg_m_s':(self.mass*solver_velocity).tolist(),
                     'angular_momentum_kg_m2_s':solver_L.tolist()},
                 'native_integrator':int(m.opt.integrator),'physics_dt':float(m.opt.timestep)}
        if contact is not None:
            state['contact_solver'] = contact
            state['expected_external_force_newtons'] = (applied_force+self.mass*m.opt.gravity+contact['ground_force_world_newtons']).tolist()
            state['expected_external_moment_newton_metres'] = (applied_moment+contact['ground_moment_about_com_newton_metres']).tolist()
            state['last_substep_momentum_residual_Ns'] = (self.mass*(velocity-solver_velocity)-
                m.opt.timestep*np.asarray(state['expected_external_force_newtons'])).tolist()
            for side in self.foot_bodies:
                state['feet'][side].update(normal_force_newtons=contact['feet_normal_force_newtons'][side],
                    normal_force_time=solver_time,contact=contact['feet_normal_force_newtons'][side]>2.)
            state['targets']['braking_distance_to_last_contact_hull_m'] = (support_distance_xy(
                targets['braking_cmp_world_xy_m'],contact['support_hull_xy_m'])
                if targets['pendulum_approximation_valid'] else None)
        return state
