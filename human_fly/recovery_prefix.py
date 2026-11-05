"""Replay qualified training initialization; no planner after actor takeover."""
import numpy as np
from human_fly.local_plan import PlannedStudent


def replay_prefix(env, template, student, basis, observer=None):
    steps=template['prefix_steps']
    if type(steps) is not int or steps not in (100,140,180,250):
        raise ValueError('Only declared recovery prefix lengths are admitted')
    if template['seed'] not in (761,762) or template['case'] not in (0,1,2):
        raise ValueError('Recovery initialization is restricted to admitted training cases')
    env.disturbance_config=template['disturbances']
    observation=env.reset(template['seed'])
    teacher=PlannedStudent(student,np.asarray(template['plan']),basis)
    for step in range(steps):
        action,_=teacher.predict(observation)
        if observer:observer(step,observation,action,env)
        observation,_,terminal,truncated,info=env.step(action)
        if terminal or truncated or info['invalid_transition']:
            raise RuntimeError('Qualified training prefix terminated unexpectedly')
    if observer:observer(steps,observation,None,env)
    assert abs(env.base.data.time-steps*.02)<1e-9
    return observation,{'initialization_decisions':steps,'policy_start_time':float(env.base.data.time),
        'impact_gate':float(env.impact.value),'source_case':template['case'],
        'source_seed':template['seed'],'prefix_return':float(env.episode_return),
        'scope':'Planner-assisted initialization only. No continuation plan is returned to the learning actor.'}
