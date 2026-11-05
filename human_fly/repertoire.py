"""Versioned physical-state/skill interface with no reference or clock input."""
import numpy as np
import torch
from human_fly.graph_policy import ConnectomePolicy

VERSION='graph-physical-repertoire-v1'
SKILLS=('walk_forward','step_left','step_right','run_forward','sport_shuffle',
        'dance_side','dance_pivot','jab_left','jab_right','martial_stance','weight_shift','crouch')
SIZES={'qpos':85,'qvel':85,'qacc':85,'act':700,'actuator_forces':700,
       'actuator_length':700,'actuator_velocity':700,'key_xpos':18,
       'qpos_ref':85,'qpos_ref_future':425,'key_xpos_ref':18}
KEEP=('qpos','qvel','act','actuator_length','actuator_velocity','key_xpos')


def physical_columns():
    result=[];offset=0
    for name,count in SIZES.items():
        if name in KEEP:result.extend(offset+i for i in range(count) if name!='qpos' or i not in (0,2))
        offset+=count
    assert offset==3601 and len(result)==2286
    return np.asarray(result)


def physical_state(model,data,key_body_ids):
    """Caller refreshes position/velocity caches, never a teacher observation."""
    if model.nq!=85 or model.nv!=85 or model.nu!=700 or len(key_body_ids)!=6:
        raise ValueError('Physical repertoire schema requires the pinned full body')
    if tuple(int(model.joint(n).qposadr[0]) for n in ('pelvis_tz','pelvis_tx'))!=(0,2):
        raise ValueError('Unexpected horizontal root coordinates')
    pelvis=data.xpos[model.body('pelvis').id]
    result=np.concatenate([np.delete(data.qpos,[0,2]),data.qvel,data.act,
        data.actuator_length,np.clip(data.actuator_velocity,-100,100),
        (data.xpos[key_body_ids]-pelvis).reshape(-1)]).astype(np.float32)
    if result.shape!=(2286,) or not np.isfinite(result).all():raise ValueError('Invalid physical state')
    return result


def command(skill='walk_forward',velocity=(1.,0.)):
    if skill not in SKILLS:raise ValueError('Unknown repertoire skill')
    v=np.asarray(velocity,dtype=np.float32)
    if v.shape!=(2,) or not np.isfinite(v).all() or np.linalg.norm(v)>5:raise ValueError('Invalid velocity command')
    result=np.zeros(len(SKILLS)+2,dtype=np.float32);result[SKILLS.index(skill)]=1;result[-2:]=v
    return result


def normalize(raw,mean,var,clip=10.,epsilon=1e-8):
    if np.asarray(raw).shape[-1]!=2286 or np.asarray(mean).shape!=(2286,) or np.asarray(var).shape!=(2286,):
        raise ValueError('Wrong physical normalizer schema')
    if np.any(np.asarray(var)<0) or not all(np.isfinite(a).all() for a in (raw,mean,var)):
        raise ValueError('Invalid physical normalizer')
    return np.clip((raw-mean)/np.sqrt(var+epsilon),-clip,clip).astype(np.float32)


def initialize(parent,matrix):
    """Transfer compatible graph/gait weights; no original gait branch remains."""
    if parent.config.get('balance_feature_version') is not None:raise ValueError('Use the retained original grouped actor')
    config={**parent.config,'observation_dim':2286+len(SKILLS)+2,
            'input_nodes':parent.input_nodes.cpu().numpy(),'output_nodes':parent.output_nodes.cpu().numpy(),
            'backend':'compiled'}
    actor=ConnectomePolicy(matrix,**config)
    state={k:v.clone() for k,v in parent.state_dict().items() if k!='encoder.weight'}
    weight=torch.zeros_like(actor.encoder.weight)
    weight[:,:2286]=parent.encoder.weight[:,physical_columns()]
    state['encoder.weight']=weight;actor.load_state_dict(state)
    # All grouped commands may adapt; every one still passes through the graph.
    for name,p in actor.named_parameters():p.requires_grad_(name.startswith(('encoder.','decoder.')))
    return actor
