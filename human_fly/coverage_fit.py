"""Night-only CUDA fitting on qualified physical-error continuations."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from human_fly.feedback_fit import FeedbackFit,INITIAL_SHA,load_teacher_bank,ROOT as ORIGINAL
from human_fly.imitation import losses
from human_fly.pacing import CudaPacer
from human_fly.cuda import configure_allocator
from human_fly.stage0 import sha256

VERSION='free-body-noise-coverage-v1'
TARGET=16384
ROOT=Path('artifacts/repertoire/noise-coverage-fit-20261105')
QUAL=Path('artifacts/verification/noise-coverage-fit-20261105')
DATA=Path('artifacts/verification/noisy-teacher-control-20261105')


def cpu_copy(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_copy(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_copy(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


def data():
    bank,provenance=load_teacher_bank();report=json.loads((DATA/'report.json').read_text())
    assert report['completed'] and report['admission_passed'] and not (DATA/'failure.json').exists()
    assert json.loads((DATA/'pipeline-complete.json').read_text())['completed']
    assert sha256(DATA/'admitted.npz')==report['data_sha256']
    for p,h in report['source_sha256'].items():assert sha256(Path(p))==h,p
    with np.load(DATA/'admitted.npz') as a:x,y=a['x'].copy(),a['y'].copy()
    assert x.shape==(4800,2304) and y.shape==(4800,700)
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.abs(y).max()<=1.000001
    return bank,(torch.from_numpy(x),torch.from_numpy(y)),sha256(DATA/'report.json'),provenance


class CoverageFit(FeedbackFit):
    def __init__(self,bank,coverage,coverage_sha):
        if torch.__version__!='2.10.0+cu128' or torch.version.cuda!='12.8':
            raise RuntimeError('Use the pinned /home/mark/tmp/human-fly/venv-cuda interpreter')
        self.device='cuda:0';self.pacer=CudaPacer(torch,self.device)
        self.cuda_budget=configure_allocator(torch,limit_bytes=2_000_000_000)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        super().__init__(bank)
        self.actor.to(self.device);self.weights=self.weights.to(self.device)
        self.optimizer=torch.optim.Adam([p for p in self.actor.parameters() if p.requires_grad],lr=3e-5)
        self.coverage=coverage;self.coverage_sha=coverage_sha

    def update(self):
        if self.updates>=TARGET:raise ValueError('Fixed endpoint already complete')
        count=128 if self.updates<2048 else 64
        index=torch.randint(len(self.bank[0]),(count,),generator=self.generator)
        x,y=self.bank[0][index],self.bank[1][index]
        if count==64:
            index=torch.randint(len(self.coverage[0]),(64,),generator=self.generator)
            x=torch.cat((x,self.coverage[0][index]));y=torch.cat((y,self.coverage[1][index]))
        with self.pacer.block():
            action,activation=losses(self.actor(x.to(self.device)),y.to(self.device),self.weights)
            loss=action+activation
            if not torch.isfinite(loss):raise ValueError('Nonfinite supervised objective')
            self.optimizer.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_([p for p in self.actor.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
            self.optimizer.step();self.updates+=1
        return dict(update=self.updates,action_mse=float(action.detach()),excitation_mse=float(activation.detach()),gradient_norm=float(norm),coverage_rows=128-count)

    def checkpoint(self):
        return {**self.initial,'algorithm':VERSION,'initial_sha256':INITIAL_SHA,'config':self.actor.config,
                'state_dict':cpu_copy(self.actor.state_dict()),'optimizer':cpu_copy(self.optimizer.state_dict()),
                'generator':self.generator.get_state().clone(),'torch_rng':torch.get_rng_state().clone(),
                'cuda_rng':torch.cuda.get_rng_state(0).clone(),'supervised_updates':self.updates,
                'bank_report_sha256':sha256(ORIGINAL/'teacher-bank.json'),'coverage_report_sha256':self.coverage_sha,
                'target_updates':TARGET,'fit_device':self.device}

    def restore(self,saved):
        if (saved['algorithm']!=VERSION or saved['initial_sha256']!=INITIAL_SHA or
            saved['coverage_report_sha256']!=self.coverage_sha or saved['target_updates']!=TARGET or
            saved['fit_device']!=self.device or saved['bank_report_sha256']!=sha256(ORIGINAL/'teacher-bank.json')):
            raise ValueError('Changed coverage fitting method/data/device')
        if not 0<=saved['supervised_updates']<=TARGET:raise ValueError('Invalid update count')
        self.actor.load_state_dict(saved['state_dict']);self.optimizer.load_state_dict(saved['optimizer'])
        self.generator.set_state(saved['generator']);torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state(saved['cuda_rng'],0)
        self.updates=saved['supervised_updates']
