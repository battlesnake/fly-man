"""Opt-in centroidal critic and physical recovery objective, version 1.

These features feed the critic; the separately versioned sensory module can also
expose them through the fly graph's input neurons. The original actor path remains
the default. No hand-coded muscle or foot controller.
"""
import numpy as np

FEATURE_VERSION='centroidal-critic-v1'
FEATURE_SIZE=35
REWARD_VERSION='centroidal-recovery-v1'


def critic_features(state):
    """Fixed scales; current kinematics and explicitly lagged solver contacts."""
    c=np.asarray(state['com_world'])
    feet=state['feet'];contact=state['contact_solver'];targets=state['targets']
    cop=contact['centre_of_pressure_world_m']
    distance=targets['braking_distance_to_last_contact_hull_m']
    braking_offset=targets['braking_cmp_offset_from_com_xy_m']
    regions=state['angular_by_region_kg_m2_s']
    arms=np.asarray(regions['right-arm'])+regions['left-arm']
    result=np.concatenate([
        np.asarray(state['com_velocity_world'])-[1.,0.,0.],
        np.asarray(state['whole_body_angular_momentum'])/10.,
        np.asarray(state['pelvis_angular_velocity_world'])/3.,
        [state['upright_cosine'],state['pelvis_height']-1.,np.sin(state['heading_radians']),np.cos(state['heading_radians'])],
        *[(np.asarray(feet[s]['position_world'])-c) for s in ('r','l')],
        [feet[s]['clearance_m']/.1 for s in ('r','l')],
        [feet[s]['normal_force_newtons']/(targets['mass_kg']*9.81) for s in ('r','l')],
        np.asarray(braking_offset)/.3 if braking_offset is not None else [0.,0.],
        arms/5.,np.asarray(regions['trunk-head-pelvis'])/10.,
        (np.asarray(cop)[:2]-c[:2])/.3 if cop is not None else [0.,0.],
        [float(cop is not None),0. if distance is None else distance/.3]])
    if result.shape!=(FEATURE_SIZE,) or not np.isfinite(result).all():
        raise ValueError('Invalid aligned centroidal critic features')
    return np.clip(result,-10.,10.).astype(np.float32)


def huber(value):
    magnitude=np.abs(value)
    return np.where(magnitude<=1.,.5*magnitude**2,magnitude-.5)


def centroidal_reward(state,control,previous_control,pose_mae,fallen):
    """Walking task with non-saturating speed cost and a soft net-L envelope.

No penalty on individual segment momentum, arm motion or instantaneous support
hull exit. Temporary counter-rotation and multiple stepping remain available.
Only the net-L excess above a fixed 10 kg m²/s envelope is penalized. The scales
are a declared pilot hypothesis, not a biologically validated optimal reward.
"""
    error=np.asarray(state['com_velocity_world'])[:2]-[1.,0.]
    angular=np.linalg.norm(state['whole_body_angular_momentum'])
    terms={
        'alive':.2 if not fallen else -10.,
        'velocity':.8-.4*float(np.minimum(huber(error/.5).sum(),10.)),
        'upright':.3*float(np.clip(state['upright_cosine'],0.,1.)),
        'height':.2*float(np.clip((state['pelvis_height']-.5)/.4,0.,1.)),
        'soft_pose':.02*float(np.exp(-(pose_mae/.3)**2)),
        'effort':-.005*float(np.mean(np.square(control))),
        'action_rate':-.005*float(np.mean(np.square(control-previous_control))),
        'excess_net_angular_momentum':-.04*float(min(25.,max(angular/10.-1.,0.)**2)),
    }
    if not np.isfinite(list(terms.values())).all():raise ValueError('Nonfinite centroidal reward')
    return float(sum(terms.values())),terms
