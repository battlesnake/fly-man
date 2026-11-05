"""Scripted reference timing for diagnosis; never alters the physics clock."""
import numpy as np


class ReferenceTiming:
    def __init__(self,rate=1.,start=1.4,duration=.4):
        if not .75<=rate<=1.25 or start<0 or duration<=0:
            raise ValueError('Timing diagnostic outside declared bounds')
        self.rate=float(rate);self.start=float(start);self.duration=float(duration)

    def times(self,base):
        t=float(base.data.time);dt=base.dt
        elapsed=np.clip(t-self.start,0.,self.duration)
        active=self.start<=t+1e-9<self.start+self.duration
        rate=self.rate if active else 1.
        # Project the present rate, rather than revealing a future intervention
        # through lookahead references before its actual start.
        current=base.init_time+t+(self.rate-1.)*elapsed+(rate*dt if t>0 else 0.)
        return current+np.arange(base.future_traj_steps+1)*dt*rate

    def transform(self,observation,base,frame):
        times=self.times(base)
        saved={name:getattr(base,name) for name in
               ('qpos_ref','xpos_ref','qpos_ref_future','key_xpos_ref')}
        physical=[base.data.qpos.copy(),base.data.qvel.copy(),base.data.act.copy(),base.data.time]
        try:
            q,x,_=base.trajectory.query_batch(times,base.current_traj_index)
            base.qpos_ref=q[0];base.xpos_ref=x[0];base.qpos_ref_future=q[1:]
            raw,_=base._get_obs()
            transformed,translation,cycles=frame.transform(raw,base,reference_time=times[0])
            if self.rate==1. or base.data.time+1e-9<self.start:
                np.testing.assert_array_equal(raw,observation)
                expected,old_translation,old_cycles=frame.transform(observation,base)
                np.testing.assert_array_equal(transformed,expected)
                np.testing.assert_array_equal(translation,old_translation);assert cycles==old_cycles
            return transformed,translation,cycles,q[0].copy(),float(times[0])
        finally:
            for name,value in saved.items():setattr(base,name,value)
            for actual,expected in zip((base.data.qpos,base.data.qvel,base.data.act,base.data.time),physical):
                np.testing.assert_array_equal(actual,expected)
