"""Experimental current-foot sensing and a separate shared-graph sensory pass.

No motor policy uses this module until separately qualified. The graph pass is
another computation through the fixed connectome, not recurrent neural dynamics.
"""
import math
import mujoco
import numpy as np
from human_fly.biomechanics import critic_features
from human_fly.steps import capsule_floor_clearance

FOOT_FEATURE_VERSION = 'current-foot-capsule-v1'
MECHANICAL_FEATURE_VERSION = 'foot-centroidal-input-v1'
FOOT_SCALES = np.asarray([.1,.1,2.,1.]*2,dtype=np.float64)
PROJECTION_SEED = 27110401


class FootFeedbackSampler:
    """Read already refreshed private kinematics; never refresh live MjData here."""
    def __init__(self, model):
        self.model = model
        self.floor = model.geom('floor').id
        self.geoms = {s:([model.geom(f'toes_skin_{i}_{s}').id for i in (1,2)],
                        model.geom(f'calcn_skin_1_{s}').id) for s in ('r','l')}
        self.jacobian = np.empty((3,model.nv))
        if model.geom_type[self.floor] != mujoco.mjtGeom.mjGEOM_PLANE:
            raise ValueError('Foot sensing requires the qualified horizontal floor')
        for toes,heel in self.geoms.values():
            if any(model.geom_type[g] != mujoco.mjtGeom.mjGEOM_CAPSULE for g in [*toes,heel]):
                raise ValueError('Foot sensing requires the qualified capsule geometry')

    def physical(self, data, *, expected_time):
        if not np.isfinite(expected_time) or abs(float(data.time)-expected_time)>1e-12:
            raise ValueError('Foot sensing requires current, aligned kinematics')
        m=self.model
        if not np.allclose(data.geom_xmat[self.floor].reshape(3,3)[:,2],[0,0,1],rtol=0,atol=1e-10):
            raise ValueError('Foot sensing requires a horizontal floor')
        floor_z=data.geom_xpos[self.floor,2]
        def gap(g):
            return capsule_floor_clearance(data.geom_xpos[g],data.geom_xmat[g],
                                           m.geom_size[g,0],m.geom_size[g,1],floor_z)
        values=[]
        for side in ('r','l'):
            toes,heel=self.geoms[side]
            mujoco.mj_jacGeom(m,data,self.jacobian,None,toes[1])
            velocity=self.jacobian@data.qvel
            values.extend([min(map(gap,toes)),gap(heel),velocity[0],velocity[2]])
        values=np.asarray(values)
        if values.shape!=(8,) or not np.isfinite(values).all():
            raise ValueError('Invalid current foot measurements')
        return values


def mechanical_features(aligned_state, foot_physical):
    foot=np.asarray(foot_physical,dtype=np.float64)
    if foot.shape!=(8,) or not np.isfinite(foot).all():
        raise ValueError('Eight finite current foot measurements required')
    if aligned_state.get('measurement_version')!='aligned-centroidal-v1':
        raise ValueError('Current aligned mechanical measurements required')
    features=np.concatenate([foot/FOOT_SCALES,critic_features(aligned_state)])
    return np.clip(features,-5.,5.).astype(np.float32)


def fixed_projection(inputs=1024):
    if not isinstance(inputs,int) or inputs<1:
        raise ValueError('Positive input-neuron count required')
    rng=np.random.default_rng(PROJECTION_SEED)
    return rng.normal(0,.25/math.sqrt(43),(inputs,43)).astype(np.float32)


def graph_feedback_features(policy, features, projection, *, silence=False):
    """No hook and no legacy encoder: send measured state through the same graph.

The caller must keep this separate from the original gait pass. This function
does not produce commands, sample actions, own parameters or change graph state.
"""
    import torch
    from torch.nn import functional as F
    from human_fly.graph_policy import FixedSparseMultiply
    if features.ndim!=2 or features.shape[1]!=43 or not torch.isfinite(features).all():
        raise ValueError('Expected finite batch-by-43 mechanical features')
    if torch.any(features.abs()>5.):
        raise ValueError('Mechanical features must use the versioned clipping')
    if projection.shape!=(len(policy.input_nodes),43) or not torch.isfinite(projection).all():
        raise ValueError('Projection must bind every mechanical feature to input neurons')
    if features.dtype!=projection.dtype or features.device!=projection.device:
        raise ValueError('Feature/projection arithmetic must match')
    encoded=torch.tanh(F.linear(features,projection))
    if policy.backend=='full':
        state=features.new_zeros((policy.neurons,len(features)))
        state=state.index_copy(0,policy.input_nodes,encoded.T)
        for _ in range(policy.rounds):
            message=FixedSparseMultiply.apply(state,policy.incoming,policy.transposed)
            state=torch.tanh((F.softplus(policy.raw_gain)+.1)*message+policy.bias)
        readout=state[policy.output_nodes].T
    else:
        state=encoded.T
        for level in range(policy.rounds):
            nodes=getattr(policy,f'nodes_{level}')
            message=FixedSparseMultiply.apply(state,getattr(policy,f'operator_{level}'),getattr(policy,f'transpose_{level}'))
            state=torch.tanh((F.softplus(policy.raw_gain[nodes])+.1)*message+policy.bias[nodes])
        readout=state.T
    if silence:readout=torch.zeros_like(readout)
    return F.layer_norm(readout,(len(policy.output_nodes),))
