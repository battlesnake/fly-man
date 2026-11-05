"""Offline teaching interventions; never a learned graph policy."""
import numpy as np

KNOT_TIMES=np.asarray([1.4,1.6,2.2,2.8,3.4,3.6])
PLAN_SHAPE=(4,8)


def validate_plan(plan):
    plan=np.asarray(plan,dtype=float)
    if plan.shape!=PLAN_SHAPE or not np.isfinite(plan).all() or np.max(np.abs(plan))>.080000001:
        raise ValueError('Expected four bounded eight-mode command knots')
    return plan


def command_offset(plan,basis,time):
    plan=validate_plan(plan);basis=np.asarray(basis)
    if basis.shape!=(138,8) or not np.isfinite(basis).all() or not np.isfinite(time):
        raise ValueError('Invalid coordination basis or clock')
    if time<=KNOT_TIMES[0] or time>=KNOT_TIMES[-1]:return np.zeros(138,dtype=np.float32)
    knots=np.vstack((np.zeros(8),plan,np.zeros(8)))
    index=int(np.searchsorted(KNOT_TIMES,time,side='right')-1)
    fraction=(time-KNOT_TIMES[index])/(KNOT_TIMES[index+1]-KNOT_TIMES[index])
    modes=(1.-fraction)*knots[index]+fraction*knots[index+1]
    return np.clip(basis@modes,-.1,.1).astype(np.float32)


class BoundedCEM:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed)
        self.mean=np.zeros(PLAN_SHAPE);self.std=np.full(PLAN_SHAPE,.025)
        self.best=np.zeros(PLAN_SHAPE);self.best_score=-np.inf
        self.generation=0

    def propose(self):
        candidates=np.clip(self.rng.normal(self.mean,self.std,size=(24,*PLAN_SHAPE)),-.08,.08)
        candidates[0]=0.;candidates[1]=self.best
        return candidates

    def update(self,candidates,scores):
        candidates=np.asarray(candidates);scores=np.asarray(scores)
        if candidates.shape!=(24,*PLAN_SHAPE) or scores.shape!=(24,) or not np.isfinite(scores).all():
            raise ValueError('A complete finite generation is required')
        for plan in candidates:validate_plan(plan)
        indices=np.argsort(-scores,kind='stable')[:6];elite=candidates[indices]
        if scores[indices[0]]>self.best_score:
            self.best_score=float(scores[indices[0]]);self.best=elite[0].copy()
        self.mean=.5*self.mean+.5*elite.mean(axis=0)
        self.std=np.maximum(.003,.5*self.std+.5*elite.std(axis=0))
        self.generation+=1

    def state(self):
        return {'generation':self.generation,'mean':self.mean.tolist(),'std':self.std.tolist(),
                'best':self.best.tolist(),'best_score':self.best_score,'rng':self.rng.bit_generator.state}


class PlannedStudent:
    def __init__(self,student,plan,basis):
        self.student=student;self.plan=validate_plan(plan);self.basis=np.asarray(basis)
        self.balance_feature_version=student.balance_feature_version
        self.training_steps=student.training_steps;self.algorithm=student.algorithm
        self.controller_type='graph_planner_teaching';self.steps=0;self.rows=[]

    def predict(self,observation,deterministic=True):
        import torch
        if not deterministic:raise ValueError('Teaching plans require deterministic graph feedback')
        with torch.no_grad():
            mean=self.student.policy.latent_actions(torch.as_tensor(observation,dtype=torch.float32)[None])
            offset=command_offset(self.plan,self.basis,self.steps*.02)
            raw=mean+torch.from_numpy(offset)[None]
            # RecoveryEnv clips commands; record_episode uses the upstream
            # sigmoid directly. Make the teaching intervention identical in both.
            action=self.student.policy.expand_actions(raw.clamp(-1.,1.))[0].numpy()
        self.rows.append({'mean':mean[0].numpy().copy(),'offset':offset,'raw':raw[0].numpy().copy()})
        self.steps+=1
        return action,None
