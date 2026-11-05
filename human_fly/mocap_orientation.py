"""Anatomical segment orientation constraints for BVH retargeting.

Native bone axes are calibrated against BVH zero-rotation bone directions.
Unobservable twist calibration uses the minimum rotation; it is not a measured
anatomical joint coordinate. All output remains kinematic reference data.
"""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from numpy.polynomial import Polynomial
from human_fly.retarget import MarkerIK,JointCoordinates

SEGMENTS=(('pelvis','sternum'),('sternum','head_neck'),
          ('femur_r','tibia_r'),('tibia_r','talus_r'),('femur_l','tibia_l'),('tibia_l','talus_l'),
          ('humerus_r','ulna_r'),('ulna_r','proximal_row_r'),('humerus_l','ulna_l'),('ulna_l','proximal_row_l'),
          ('talus_r','toes_r'),('talus_l','toes_l'))


def constrain_dependent_limits(coordinates):
    """Restrict each driver to a connected feasible polynomial interval.

    Multiple disconnected ranges cannot be represented by a box-constrained IK
    solver. Choose the feasible component nearest the native key pose, explicitly
    recording the restriction; never soften or clip a dependent joint itself.
    """
    c=coordinates;m=c.model;polys={i:(i,Polynomial([0.,1.])) for i in c.independent}
    remaining=list(c.constraints)
    while remaining:
        progress=False
        for row in list(remaining):
            first,second,coef=row
            if second is not None and second not in polys:continue
            root,p=(None,Polynomial([0.])) if second is None else polys[second]
            x=p-(m.qpos0[second] if second is not None else 0.)
            polys[first]=(root,Polynomial([m.qpos0[first]])+Polynomial(coef)(x))
            remaining.remove(row);progress=True
        if not progress:raise ValueError('Cannot resolve polynomial limits')
    grouped={}
    for address,lo,hi in c.limited:
        if address in c.independent:continue
        root,p=polys[address]
        if root is None:
            if not lo<=p(0)<=hi:raise ValueError('Infeasible constant joint equality')
        else:grouped.setdefault(root,[]).append((p,lo,hi))
    changes=[]
    for root,requirements in grouped.items():
        index=int(np.flatnonzero(c.independent==root)[0]);low,high=c.low[index],c.high[index]
        boundaries=[low,high]
        for p,lo,hi in requirements:
            for bound in (lo,hi):
                for z in (p-bound).roots():
                    if abs(z.imag)<1e-7*(1+abs(z.real)) and low<z.real<high:boundaries.append(float(z.real))
        boundaries=sorted(set(boundaries));allowed=[]
        for a,b in zip(boundaries[:-1],boundaries[1:]):
            if b-a<1e-10:continue
            t=(a+b)/2 if np.isfinite(a+b) else b-1 if np.isfinite(b) else a+1 if np.isfinite(a) else 0.
            if all(lo-1e-10<=p(t)<=hi+1e-10 for p,lo,hi in requirements):
                if allowed and abs(allowed[-1][1]-a)<1e-10:allowed[-1]=(allowed[-1][0],b)
                else:allowed.append((a,b))
        if not allowed:raise ValueError('No feasible driver interval for '+str(root))
        preferred=float(m.key_qpos[0,root] if m.nkey else m.qpos0[root])
        chosen=min(allowed,key=lambda interval:abs(preferred-np.clip(preferred,*interval)))
        c.low[index],c.high[index]=chosen
        if chosen!=(low,high):changes.append({'driver_address':int(root),'before':[float(low),float(high)],'after':list(chosen),'feasible_components':allowed})
    return changes


def skew(v):
    x,y,z=v;return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def align_direction(before,after):
    a=before/np.linalg.norm(before);b=after/np.linalg.norm(after)
    cross=np.cross(a,b);cos=float(np.dot(a,b))
    if cos < -1.+1e-10:
        axis=np.eye(3)[np.argmin(np.abs(a))];axis=np.cross(a,axis);axis/=np.linalg.norm(axis)
        return Rotation.from_rotvec(axis*np.pi).as_matrix()
    s=skew(cross);return np.eye(3)+s+s@s/max(1.+cos,1e-10)


def orientation_targets(motion,model,mapping):
    index={n:i for i,n in enumerate(motion.names)};matched=mapping['mapping']
    yaw=mapping['initial_heading_rotation_radians']
    heading=np.array([[np.cos(yaw),np.sin(yaw),0.],[-np.sin(yaw),np.cos(yaw),0.],[0.,0.,1.]])
    axes=heading@np.asarray(mapping['source_axis_transform'])
    rest=np.empty_like(motion.offsets)
    for j,p in enumerate(motion.parents):rest[j]=motion.offsets[j]+(rest[p] if p>=0 else 0.)
    _,world=motion.world();data=mujoco.MjData(model);c=JointCoordinates(model)
    data.qpos[:]=c.expand(model.key_qpos[0,c.independent])[0];mujoco.mj_kinematics(model,data)
    result=[]
    for body,child in SEGMENTS:
        bid,cid=model.body(body).id,model.body(child).id
        src=index[matched[body]];dst=index[matched[child]]
        calibration=align_direction(data.xpos[cid]-data.xpos[bid],axes@(rest[dst]-rest[src]))
        result.append((axes@world[:,src]@axes.T)@calibration@data.xmat[bid].reshape(3,3))
    return [b for b,_ in SEGMENTS],np.stack(result,axis=1)


class SegmentIK(MarkerIK):
    def __init__(self,model,names,rotation_names,weights=None):
        super().__init__(model,names,weights)
        self.limit_restrictions=constrain_dependent_limits(self.coordinates)
        self.rotation_ids=[model.body(n).id for n in rotation_names]
        self.rotation_targets=None;self.rotation_weight=.04

    def residual_jacobian(self,values,targets,prior,regularization=.015):
        residual,jac=super().residual_jacobian(values,targets,prior,regularization)
        if self.rotation_targets is None:raise ValueError('Set orientation constraints before fitting')
        _,chain=self.coordinates.expand(values);errors=[];rows=[]
        for bid,target in zip(self.rotation_ids,self.rotation_targets):
            r=self.data.xmat[bid].reshape(3,3);errors.append(self.rotation_weight*(r-target).ravel())
            angular=np.zeros((3,self.model.nv));mujoco.mj_jacBody(self.model,self.data,None,angular,bid)
            omega=angular@chain
            derivative=np.stack([skew(omega[:,j])@r for j in range(len(values))],axis=-1).reshape(9,len(values))
            rows.append(self.rotation_weight*derivative)
        return np.r_[residual,np.concatenate(errors)],np.vstack([jac,*rows])
