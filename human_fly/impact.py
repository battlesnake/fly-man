"""Causal trace of measured external forces, not a scheduled-push oracle."""
import numpy as np

IMPACT_CUE_VERSION='external-load-trace-v1'


class ImpactTrace:
    def __init__(self):self.value=0.

    def reset(self):self.value=0.

    def advance(self,forces,dt):
        forces=np.asarray(forces,dtype=float)
        if forces.ndim!=2 or forces.shape[1]!=3 or not len(forces) or not np.isfinite(forces).all():
            raise ValueError('Expected finite actually applied force vectors')
        if not np.isfinite(dt) or dt<=0:raise ValueError('Expected a positive valid physical interval')
        cue=min(1.,float(np.linalg.norm(forces,axis=1).max())/50.)
        self.value=float(max(self.value*np.exp(-dt/.5),cue))
        if self.value<1e-6:self.value=0.
        return self.value
