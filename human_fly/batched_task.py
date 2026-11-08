"""Tensor task terms and PPO boundaries for a future batched collector.

The reward matches task_objective v1; it is a component, not a new reward claim.
Mechanics must come from the actual next state. Never bootstrap from reset data.
No simulator, teacher, policy or optimizer is called here.
"""
import torch


def reward(mechanics, controls, velocity, fallen):
    n=len(controls)
    shapes={'com_velocity':(n,3),'angular_momentum':(n,3),
            'upright':(n,),'pelvis_height':(n,)}
    if (controls.shape!=(n,700) or velocity.shape!=(n,2) or fallen.shape!=(n,)
            or fallen.dtype!=torch.bool or n==0
            or any(mechanics[k].shape!=s for k,s in shapes.items())):
        raise ValueError('Malformed batched task input')
    values=[controls,velocity,*[mechanics[k] for k in shapes]]
    if any(not x.is_floating_point() or x.device!=controls.device or not torch.isfinite(x).all() for x in values):
        raise ValueError('Nonfinite or mismatched task measurement')
    if fallen.device!=controls.device or ((controls<0)|(controls>1)).any() or (torch.linalg.vector_norm(velocity,dim=1)>2).any():
        raise ValueError('Invalid controls or velocity command')
    # Native commands are stored as float32 even when measurement math is float64.
    goal=velocity.to(torch.float32).to(controls.dtype)
    scaled=((mechanics['com_velocity'][:,:2]-goal)/.5).abs()
    huber=torch.where(scaled<=1,.5*scaled.square(),scaled-.5).sum(1)
    excess=(torch.linalg.vector_norm(mechanics['angular_momentum'],dim=1)/10-1).clamp_min(0)
    terms=dict(alive=torch.where(fallen,controls.new_tensor(-10.),controls.new_tensor(.2)),
        velocity=.8-.4*huber.clamp_max(10),upright=.3*mechanics['upright'].clamp(0,1),
        height=.2*((mechanics['pelvis_height']-.5)/.4).clamp(0,1),
        effort=-.005*controls.square().mean(1),excess_net_angular_momentum=-.04*excess.square().clamp_max(25))
    return sum(terms.values()),terms


def boundaries(fallen,ticks,horizons):
    if (fallen.ndim!=1 or not len(fallen) or fallen.dtype!=torch.bool
            or ticks.shape!=fallen.shape or horizons.shape!=fallen.shape
            or ticks.dtype!=torch.int64 or horizons.dtype!=torch.int64
            or ticks.device!=fallen.device or horizons.device!=fallen.device
            or ((ticks<1)|(ticks>horizons)).any()):
        raise ValueError('Invalid batched episode boundary')
    return fallen.clone(),(ticks==horizons)&~fallen


def advantages(rewards,values,next_values,terminated,truncated,gamma=.99,lam=.95):
    """GAE for [time, world]; truncations bootstrap but never cross an episode."""
    tensors=(values,next_values,terminated,truncated)
    if (rewards.ndim!=2 or not all(rewards.shape) or any(x.shape!=rewards.shape or x.device!=rewards.device for x in tensors)
            or terminated.dtype!=torch.bool or truncated.dtype!=torch.bool
            or (terminated&truncated).any() or not 0<=gamma<=1 or not 0<=lam<=1
            or any(not x.is_floating_point() or not torch.isfinite(x).all() for x in (rewards,values,next_values))):
        raise ValueError('Invalid batched rollout')
    result=torch.empty_like(rewards);carry=torch.zeros_like(rewards[0])
    for t in range(len(rewards)-1,-1,-1):
        delta=rewards[t]+gamma*next_values[t]*(~terminated[t])-values[t]
        carry=delta+gamma*lam*(~(terminated[t]|truncated[t]))*carry
        result[t]=carry
    return result,result+values
