"""Fresh intrinsic-graph fit with qualified student-state teacher continuations."""
import json
from pathlib import Path

import numpy as np
import torch

from human_fly.intrinsic_graph_fit import IntrinsicGraphFit, VERSION as BASE_VERSION, TARGET
from human_fly.intrinsic_graph_fit import data as base_data
from human_fly.imitation import losses
from human_fly.stage0 import sha256

VERSION='free-body-student-coverage-cpu-v1'
MIXTURE='original128-first2048-then-original64-noisy32-student32-v1'
ROOT=Path('artifacts/repertoire/student-coverage-fit-20261105')
QUAL=Path('artifacts/verification/student-coverage-fit-20261105')
DATA=Path('artifacts/teaching/current-student-coverage-20261105')


def data():
    bank,noise,noise_sha,provenance=base_data()
    report=json.loads((DATA/'report.json').read_text());digest=sha256(DATA/'report.json')
    assert report['completed'] and report['admission_passed'] and not (DATA/'failure.json').exists()
    assert report['actor_unchanged'] and report['optimizer_updates']==0 and report['invalid_trials']==0
    assert report['admitted_branches']==32 and report['admitted_rows']==6400
    audit=json.loads((DATA/'data-audit.json').read_text())
    assert audit['completed'] and audit['all_row_provenance_verified'] and audit['admitted_rows_exact']==6400
    assert audit['report_sha256']==digest
    pipeline=json.loads((DATA/'pipeline-complete.json').read_text())
    assert pipeline['completed'] and pipeline['report_sha256']==digest
    assert pipeline['data_audit_sha256']==sha256(DATA/'data-audit.json')
    assert sha256(DATA/'admitted.npz')==report['data_sha256']
    for path,h in report['source_sha256'].items():assert sha256(Path(path))==h,path
    with np.load(DATA/'admitted.npz') as a:x,y=a['x'].copy(),a['y'].copy()
    assert x.shape==(6400,2304) and y.shape==(6400,700)
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.abs(y).max()<=1.000001
    return bank,noise,noise_sha,(torch.from_numpy(x),torch.from_numpy(y)),digest,provenance


class StudentCoverageFit(IntrinsicGraphFit):
    def __init__(self,bank,noise,noise_sha,student,student_sha):
        super().__init__(bank,noise,noise_sha)
        self.student=student;self.student_sha=student_sha

    def sample(self):
        counts=(128,0,0) if self.updates<2048 else (64,32,32)
        xs=[];ys=[];indices=[]
        for source,count in zip((self.bank,self.coverage,self.student),counts):
            if not count:indices.append(torch.empty(0,dtype=torch.int64));continue
            index=torch.randint(len(source[0]),(count,),generator=self.generator)
            xs.append(source[0][index]);ys.append(source[1][index]);indices.append(index)
        return torch.cat(xs),torch.cat(ys),counts,indices

    def update(self):
        if self.updates>=TARGET:raise ValueError('Fixed endpoint already complete')
        x,y,counts,_=self.sample()
        action,activation=losses(self.actor(x),y,self.weights);loss=action+activation
        if not torch.isfinite(loss):raise ValueError('Nonfinite supervised objective')
        self.optimizer.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_([p for p in self.actor.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        self.optimizer.step();self.updates+=1
        return dict(update=self.updates,action_mse=float(action.detach()),excitation_mse=float(activation.detach()),
                    gradient_norm=float(norm),mixture_counts=list(counts))

    def checkpoint(self):
        return {**super().checkpoint(),'algorithm':VERSION,'mixture_rule':MIXTURE,
                'student_report_sha256':self.student_sha,
                'scope':'Fixed16384 fresh student-state coverage fit; no intermediate selection.'}

    def restore(self,saved):
        if (saved.get('algorithm')!=VERSION or saved.get('mixture_rule')!=MIXTURE or
            saved.get('student_report_sha256')!=self.student_sha):
            raise ValueError('Changed student coverage method/data/sampler')
        super().restore({**saved,'algorithm':BASE_VERSION})
