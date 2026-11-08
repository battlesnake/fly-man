"""Current-state centroidal measurements for the batched task component.

Caller must refresh kinematics/COM velocity caches after integration, before reset.
Contact loads remain separate, lagged solver measurements; none are fabricated here.
"""
import torch


def measurements(values, *, pelvis, upper, floor, mass):
    positions=values['xpos']
    if positions.ndim!=3 or positions.shape[-1]!=3 or not len(positions) or mass<=0:
        raise ValueError('Invalid mechanics body batch')
    n=len(positions)
    for name in ('subtree_com','subtree_linvel','subtree_angmom'):
        if values[name].shape!=positions.shape or values[name].device!=positions.device:
            raise ValueError('Misaligned subtree fields')
    if values['geom_xpos'].ndim!=3 or values['geom_xpos'].shape[0]!=n or values['geom_xpos'].shape[-1]!=3:
        raise ValueError('Invalid floor positions')
    axis=positions[:,upper]-positions[:,pelvis]
    floor_z=values['geom_xpos'][:,floor,2]
    return dict(com=values['subtree_com'][:,pelvis].clone(),
                com_velocity=values['subtree_linvel'][:,pelvis].clone(),
                linear_momentum=mass*values['subtree_linvel'][:,pelvis],
                angular_momentum=values['subtree_angmom'][:,pelvis].clone(),
                upright=axis[:,2]/torch.linalg.vector_norm(axis,dim=1).clamp_min(1e-12),
                pelvis_height=positions[:,pelvis,2]-floor_z)


def refreshed_warp_measurements(wp,mjw,model,data,*,pelvis,upper,floor,mass):
    """Experimental GPU adapter; no integration, contacts, policy, or admission.

    Calls match the native BalanceFeatures refresh sequence. A supervised caller
    must pace these kernels and verify native/GPU parity before production use.
    """
    mjw.kinematics(model,data)
    mjw.com_pos(model,data)
    mjw.com_vel(model,data)
    mjw.subtree_vel(model,data)
    wp.synchronize()
    values={k:wp.to_torch(getattr(data,k)) for k in
            ('xpos','geom_xpos','subtree_com','subtree_linvel','subtree_angmom')}
    return measurements(values,pelvis=pelvis,upper=upper,floor=floor,mass=mass)
