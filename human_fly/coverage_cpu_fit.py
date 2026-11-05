"""Separate CPU execution of the fixed physical-error coverage fit."""
import torch

from human_fly.coverage_fit import data,DATA,TARGET,cpu_copy
from human_fly.feedback_fit import FeedbackFit,INITIAL_SHA,ROOT as ORIGINAL
from human_fly.imitation import losses
from human_fly.stage0 import sha256
from pathlib import Path

VERSION='free-body-noise-coverage-cpu-v1'
ROOT=Path('artifacts/repertoire/noise-coverage-fit-cpu-20261105')
QUAL=Path('artifacts/verification/noise-coverage-fit-cpu-20261105')


class CoverageCPUFit(FeedbackFit):
    def __init__(self,bank,coverage,coverage_sha):
        if torch.__version__!='2.10.0+cpu' or torch.version.cuda is not None:
            raise RuntimeError('This method uses the pinned CPU .venv interpreter')
        super().__init__(bank)
        self.coverage=coverage;self.coverage_sha=coverage_sha

    def update(self):
        if self.updates>=TARGET:raise ValueError('Fixed endpoint already complete')
        count=128 if self.updates<2048 else 64
        index=torch.randint(len(self.bank[0]),(count,),generator=self.generator)
        x,y=self.bank[0][index],self.bank[1][index]
        if count==64:
            index=torch.randint(len(self.coverage[0]),(64,),generator=self.generator)
            x=torch.cat((x,self.coverage[0][index]));y=torch.cat((y,self.coverage[1][index]))
        action,activation=losses(self.actor(x),y,self.weights);loss=action+activation
        if not torch.isfinite(loss):raise ValueError('Nonfinite supervised objective')
        self.optimizer.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_([p for p in self.actor.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        self.optimizer.step();self.updates+=1
        return dict(update=self.updates,action_mse=float(action.detach()),excitation_mse=float(activation.detach()),
                    gradient_norm=float(norm),coverage_rows=128-count)

    def checkpoint(self):
        return {**self.initial,'algorithm':VERSION,'initial_sha256':INITIAL_SHA,'config':self.actor.config,
                'state_dict':cpu_copy(self.actor.state_dict()),'optimizer':cpu_copy(self.optimizer.state_dict()),
                'generator':self.generator.get_state().clone(),'torch_rng':torch.get_rng_state().clone(),
                'supervised_updates':self.updates,'bank_report_sha256':sha256(ORIGINAL/'teacher-bank.json'),
                'coverage_report_sha256':self.coverage_sha,'target_updates':TARGET,'fit_device':'cpu'}

    def restore(self,saved):
        if (saved['algorithm']!=VERSION or saved['initial_sha256']!=INITIAL_SHA or
            saved['coverage_report_sha256']!=self.coverage_sha or saved['target_updates']!=TARGET or
            saved['fit_device']!='cpu' or saved['bank_report_sha256']!=sha256(ORIGINAL/'teacher-bank.json')):
            raise ValueError('Changed coverage fitting method/data/device')
        if not 0<=saved['supervised_updates']<=TARGET:raise ValueError('Invalid update count')
        self.actor.load_state_dict(saved['state_dict']);self.optimizer.load_state_dict(saved['optimizer'])
        self.generator.set_state(saved['generator']);torch.set_rng_state(saved['torch_rng'])
        self.updates=saved['supervised_updates']
