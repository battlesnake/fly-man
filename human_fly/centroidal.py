"""Offline centroidal diagnostics and explicit reduced-model targets.

These do not command muscles, change the reward, or establish capturability of
the articulated body. World axes are Z-up; horizontal vectors have two entries.
"""
import numpy as np


def _vector(value, size, name):
    result=np.asarray(value,dtype=float)
    if result.shape!=(size,) or not np.isfinite(result).all():
        raise ValueError(f'{name} must be a finite {size}-vector')
    return result


def centroidal_targets(com, velocity, angular_momentum, mass, height,
                       desired_velocity=(1.,0.), desired_acceleration=(0.,0.),
                       velocity_gain=None, gravity=9.81):
    """Momentum and LIPM targets under constant-height, negligible-Ldot assumptions.

    stop_capture is for stopping in the inertial world frame, not tracking a
    moving velocity command. braking_cmp is an instantaneous desired ground-force
    reference point for a_des - k*(v-v_des), not a reachable foot landing or CoP.
    It equals a CoP target only when the required centroidal angular-momentum
    rate is negligible. Reach, contact, friction and landing delay are unmodeled.
    """
    c=_vector(com,3,'COM');v=_vector(velocity,3,'Velocity')
    angular=_vector(angular_momentum,3,'Angular momentum about COM')
    target=_vector(desired_velocity,2,'Desired horizontal velocity')
    acceleration=_vector(desired_acceleration,2,'Desired horizontal acceleration')
    if not all(np.isfinite(x) and x>0 for x in (mass,height,gravity)):
        raise ValueError('Mass, height and gravity must be finite and positive')
    omega=float(np.sqrt(gravity/height))
    gain=omega if velocity_gain is None else velocity_gain
    if not np.isfinite(gain) or gain<=0:raise ValueError('Velocity gain must be finite and positive')
    error=v[:2]-target
    requested_acceleration=acceleration-gain*error
    offset=-requested_acceleration/(omega**2)
    return {'linear_momentum_world_kg_m_s':(mass*v).tolist(),
        'horizontal_momentum_error_kg_m_s':(mass*error).tolist(),
        'velocity_error_xy_m_s':error.tolist(),
        'angular_momentum_com_kg_m2_s':angular.tolist(),
        'angular_momentum_dimensionless':(angular/(mass*height*np.sqrt(gravity*height))).tolist(),
        'omega_per_second':omega,'velocity_gain_per_second':float(gain),
        'stop_capture_world_xy_m':(c[:2]+v[:2]/omega).tolist(),
        'requested_horizontal_acceleration_m_s2':requested_acceleration.tolist(),
        'braking_cmp_offset_from_com_xy_m':offset.tolist(),
        'braking_cmp_world_xy_m':(c[:2]+offset).tolist(),
        'mass_kg':float(mass),'height_m':float(height)}


def segment_momentum(masses, positions, velocities, angular_velocities, inertias_world):
    """Rigid-segment spin + orbital angular momentum about the WHOLE-BODY COM.

    Positions/velocities refer to each segment's own COM, in world coordinates.
    Arm-subtree angular momentum about the arm's own COM is not an additive
    contribution about the whole-body COM; the orbital term is necessary.
    """
    masses=np.asarray(masses,dtype=float)
    if masses.ndim!=1 or not len(masses) or not np.isfinite(masses).all() or np.any(masses<=0):
        raise ValueError('Positive finite segment masses required')
    count=len(masses)
    arrays=[np.asarray(value,dtype=float) for value in (positions,velocities,angular_velocities,inertias_world)]
    if any(a.shape!=shape or not np.isfinite(a).all() for a,shape in
           zip(arrays,[(count,3)]*3+[(count,3,3)])):
        raise ValueError('Finite segment vectors and world inertia tensors required')
    positions,velocities,angular_velocities,inertias_world=arrays
    mass=float(masses.sum());com=(masses[:,None]*positions).sum(axis=0)/mass
    velocity=(masses[:,None]*velocities).sum(axis=0)/mass
    linear=masses[:,None]*velocities
    spin=np.einsum('nij,nj->ni',inertias_world,angular_velocities)
    orbital=np.cross(positions-com,masses[:,None]*(velocities-velocity))
    offset=positions-com
    inertia=(inertias_world+masses[:,None,None]*(
        (offset**2).sum(axis=1)[:,None,None]*np.eye(3)-np.einsum('ni,nj->nij',offset,offset))).sum(axis=0)
    return {'com':com,'velocity':velocity,'linear_momentum':linear.sum(axis=0),
        'spin_by_segment':spin,'orbital_by_segment':orbital,'angular_by_segment':spin+orbital,
        'angular_momentum':(spin+orbital).sum(axis=0),'inertia_about_com':inertia}
