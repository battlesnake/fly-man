"""Causal teacher-takeover diagnostic; never a pure fly-controller evaluation."""
from human_fly.balance import sample_balance, stable


class InstabilityTrigger:
    def __init__(self, dt, earliest=.6, dwell=.12):
        if dt<=0 or earliest<0 or dwell<=0: raise ValueError('Invalid takeover trigger')
        self.dt,self.earliest,self.dwell=dt,earliest,dwell
        self.bad_since=None
        self.time=None

    def observe(self, time, is_stable):
        if self.time is not None: return True
        if time>=self.earliest-1e-9 and not is_stable:
            if self.bad_since is None: self.bad_since=time
        else: self.bad_since=None
        if self.bad_since is not None and time-self.bad_since>=self.dwell-1e-9: self.time=time
        return self.time is not None


class TeacherRescue:
    def __init__(self, base, student, teacher, allow_takeover):
        self.base,self.student,self.teacher=base,student,teacher
        self.balance_feature_version=getattr(student,'balance_feature_version',None)
        self.allow_takeover=allow_takeover
        self.controller_type='graph_teacher_rescue' if allow_takeover else 'graph'
        self.training_steps=student.training_steps;self.algorithm=student.algorithm
        self.trigger=InstabilityTrigger(base.dt)
        self.targets=[];self.teacher_selected=[]
        self.takeover_step=None

    def predict(self, observation, deterministic=True):
        if not deterministic: raise ValueError('Takeover diagnostics are deterministic')
        teacher_observation=observation[:self.student.policy.base_observation_dim] if self.balance_feature_version else observation
        target,_=self.teacher.predict(teacher_observation,deterministic=True)
        use_teacher=self.allow_takeover and self.trigger.observe(float(self.base.data.time),stable(sample_balance(self.base)))
        if use_teacher and self.takeover_step is None: self.takeover_step=len(self.targets)
        self.targets.append(target.copy());self.teacher_selected.append(bool(use_teacher))
        if use_teacher: return target.copy(),None
        return self.student.predict(observation,deterministic=True)
