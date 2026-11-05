"""Fixed quaternion-root repertoire pilot with bounded graph-policy updates."""
from collections import deque
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from human_fly.free_mocap import MotionEnv, VERSION, PREPARED, BODY
from human_fly.mocap_learning import InvalidPhysics, VERSION as LEGACY_VERSION
from human_fly.ppo import advantages, gaussian_log_prob
from human_fly.stage0 import sha256
from scripts.train_mocap_repertoire_guarded import GuardedLearner
import scripts.train_mocap_repertoire as base

QUAL=Path('artifacts/verification/free-mocap-learning-20261104')
_load_anchors = base.load_anchors


class RecordedEnv:
    def __init__(self,output=None):
        self.env=MotionEnv();self.output=Path(output) if output else None;self.recent=deque(maxlen=64)
    def __getattr__(self,name):return getattr(self.env,name)
    def reset(self,*args,**kwargs):
        x=self.env.reset(*args,**kwargs);self.recent.clear();return x
    def step(self,action):
        self.recent.append((self.env.snapshot(),np.asarray(action).copy()))
        try:return self.env.step(action)
        except InvalidPhysics as exc:
            if self.output:
                np.savez_compressed(self.output/'failure-prefix.npz',integration_state=np.asarray([x for x,_ in self.recent]),
                                     muscle_action=np.asarray([a for _,a in self.recent]))
                metadata={**self.env.stats,'phase':self.env.phase,'last_valid_time':float(self.env.data.time),
                          'reference':self.env.reference.item,'body_variant':'quaternion-root-v1','body_sha256':sha256(BODY),'reason':str(exc)}
                (self.output/'failure-episode.json').write_text(json.dumps(metadata,indent=2)+'\n')
            raise


class Learner(GuardedLearner):
    output=None
    def __init__(self,saved,anchors,seed=811):
        assert saved['algorithm']==VERSION and saved['body_sha256']==sha256(BODY)
        super().__init__(saved,anchors,seed)
        self.critic=nn.Sequential(nn.Linear(2477,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,1))
        self.vopt=torch.optim.Adam(self.critic.parameters(),lr=3e-4)

    def collect(self,count=512):
        if self.env is None:self.env=RecordedEnv(self.output)
        if self.observation is None:self.reset()
        first=len(self.episode_rows)
        rows={k:[] for k in ('x','cx','raw','logp','reward','value','next_value','terminal','ended')}
        try:
            for _ in range(count):
                x=self.observation.copy();cx=self.env.critic_observe(x)
                assert x.shape==(2304,) and cx.shape==(2477,)
                with torch.no_grad():
                    mean=self.actor.latent_actions(torch.from_numpy(x)[None])
                    raw=mean+self.std*torch.randn(mean.shape,generator=self.generator)
                    logp=gaussian_log_prob(raw,mean,self.std)
                    action=self.actor.expand_actions(raw.clamp(-1,1))[0].numpy()
                    value=self.critic(torch.from_numpy(cx)[None])[0,0]
                next_x,reward,failed,finished=self.env.step(action);ended=failed or finished
                with torch.no_grad():next_value=0. if ended else float(self.critic(torch.from_numpy(self.env.critic_observe(next_x))[None])[0,0])
                for k,v in dict(x=x,cx=cx,raw=raw[0].numpy(),logp=float(logp),reward=reward,value=float(value),
                                next_value=next_value,terminal=ended,ended=ended).items():rows[k].append(v)
                self.returned+=1;self.observation=next_x
                if ended:
                    self.episode_rows.append({**self.env.stats,'failed':failed,'finished':finished,
                                              'seconds':float(self.env.data.time),**self.env.last_terms});self.reset()
        finally:
            if self.output:
                with (Path(self.output)/'episodes.jsonl').open('a') as stream:
                    for row in self.episode_rows[first:]:stream.write(json.dumps(row)+'\n')
        batch={k:np.asarray(v,np.float32) for k,v in rows.items()}
        adv,targets=advantages(batch['reward'],batch['value'],batch['next_value'],batch['terminal'],batch['ended'],gamma=.99,lam=.95)
        batch['advantage']=(adv-adv.mean())/(adv.std()+1e-8);batch['target']=targets
        return {k:torch.from_numpy(v) for k,v in batch.items()}

    def checkpoint(self):
        return {**super().checkpoint(),'algorithm':VERSION,'body_variant':'quaternion-root-v1','body_sha256':sha256(BODY)}

    def restore(self,saved):
        assert saved['algorithm']==VERSION and saved['body_sha256']==sha256(BODY)
        super().restore({**saved,'algorithm':LEGACY_VERSION})


def configure(output):
    Learner.output=Path(output)
    base.QUAL=QUAL;base.Learner=Learner
    base.load_anchors=lambda:_load_anchors(QUAL)


def main():
    configure(Path(sys.argv[sys.argv.index('--output')+1]));base.main()


if __name__=='__main__':main()
