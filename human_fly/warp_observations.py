"""Batched physical-only observations; no teacher/reference state or policy.

The tensor builder requires geometry/tendon caches aligned to qpos/qvel. The Warp
entry point refreshes them explicitly after integration. This is new engineering,
not production GPU or daytime pacing admission.
"""
import torch


def physical_batch(values, key_ids, pelvis_id):
    q, v, act = (values[k] for k in ('qpos','qvel','act'))
    n = len(q)
    if len(q.shape) != 2 or q.shape[0] != n or q.shape[1] < 86 or len(v.shape) != 2 or v.shape[0] != n or v.shape[1] < 85 or act.shape != (n, 700):
        raise ValueError('Expected the current quaternion-root 700-muscle body')
    q = q[:, :86]
    v = v[:, :85]
    if len(key_ids) != 6:
        raise ValueError('Expected six physical landmark bodies')
    rotation = values['xmat'].reshape(n,-1,3,3)[:,pelvis_id]
    positions = values['xpos']
    # Free-joint translation is world-frame; angular velocity is body-local.
    # Its body-origin Cartesian Jacobian rotates only the angular component.
    angular = torch.bmm(rotation,v[:,3:6,None]).squeeze(-1)
    spatial = torch.cat((v[:,:3],angular),dim=1)
    output = torch.cat((positions[:,pelvis_id,2,None],rotation[:,:,:2].reshape(n,6),
        q[:,7:],spatial,v[:,6:],act,values['actuator_length'],
        values['actuator_velocity'].clamp(-100,100),
        (positions[:,key_ids]-positions[:,pelvis_id,None]).reshape(n,18)),dim=1)
    if output.shape != (n,2289):
        raise ValueError('Wrong physical observation shape')
    return output


def normalized_batch(values, key_ids, pelvis_id, mean, variance, commands):
    raw = physical_batch(values,key_ids,pelvis_id)
    if mean.shape != (2289,) or variance.shape != (2289,) or commands.shape != (len(raw),15):
        raise ValueError('Wrong normalization or command shape')
    physical = ((raw-mean)/torch.sqrt(variance+1e-8)).clamp(-10,10)
    return torch.cat((physical,commands),dim=1)


def refreshed_warp_batch(wp, mjw, model, data, key_ids, pelvis_id, mean, variance, commands):
    """GPU cache refresh followed by zero-copy views and batched tensor features.

    This intentionally pays for position/velocity refresh. Skipping it would change
    observation time. No simulation step, reward, termination, reset or learning here.
    A supervised caller owns memory limits, synchronization/pacing and CUDA admission.
    """
    mjw.fwd_position(model,data)
    mjw.fwd_velocity(model,data)
    wp.synchronize()
    values={k:wp.to_torch(getattr(data,k)) for k in
            ('qpos','qvel','act','xpos','xmat','actuator_length','actuator_velocity')}
    return normalized_batch(values,key_ids,pelvis_id,mean,variance,commands)
