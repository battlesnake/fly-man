import json
import mujoco
import numpy as np
import torch
from human_fly.stage0 import load_components

torch.set_num_threads(1)
env,norm,_,_=load_components("zero",False)
env.reset(seed=102)
m,d=env.unwrapped.model,env.unwrapped.data
with np.load('artifacts/stage0/candidate-graph-dev-endurance/seed-102/traces.npz') as trace:
 for frame in [0,600,1217]:
  mujoco.mj_setState(m,d,trace['integration_state'][frame],16383)
  mujoco.mj_forward(m,d)
  errors=[]
  for gid in range(m.ngeom):
   bid=m.geom_bodyid[gid]; rotation=np.empty(9);mujoco.mju_quat2Mat(rotation,m.geom_quat[gid])
   world=d.xmat[bid].reshape(3,3)@rotation.reshape(3,3)
   centre=d.xpos[bid]+d.xmat[bid].reshape(3,3)@m.geom_pos[gid]
   errors.append({'geom':gid,'name':m.geom(gid).name,'position_error':float(np.abs(centre-d.geom_xpos[gid]).max()),'rotation_error':float(np.abs(world-d.geom_xmat[gid].reshape(3,3)).max()),'quat_norm':float(np.linalg.norm(m.geom_quat[gid]))})
  print(json.dumps({'frame':frame,'largest':sorted(errors,key=lambda x:max(x['position_error'],x['rotation_error']),reverse=True)[:5]}))
norm.close()
