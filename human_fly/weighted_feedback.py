"""Fresh fixed fit emphasizing the first physically validated takeover command."""
from pathlib import Path
import json

import torch

from human_fly.feedback_fit import FeedbackFit,ROOT as DATA_ROOT,VERSION as BASE_VERSION,load_teacher_bank,load_corrections
from human_fly.imitation import losses

VERSION='free-body-correction-weighted-v1'
ROOT=Path('artifacts/repertoire/correction-weighted-fit-20261105')
QUAL=Path('artifacts/verification/correction-weighted-fit-20261105')
MIXTURE=[64,32,32]


def data():
    bank,provenance=load_teacher_bank();corrections,digest=load_corrections()
    report=json.loads((DATA_ROOT/'corrections/report.json').read_text())
    assert len(corrections[0])==75*report['admitted_branches']==3825
    return bank,corrections,digest,provenance


class WeightedFeedbackFit(FeedbackFit):
    def __init__(self,bank,corrections,corrections_sha256):
        super().__init__(bank,corrections,corrections_sha256=corrections_sha256)
        self.first=tuple(x[::75].contiguous() for x in corrections)
        self.later=tuple(x.reshape(-1,75,x.shape[1])[:,1:].reshape(-1,x.shape[1]).contiguous() for x in corrections)
        assert len(self.first[0])==51 and len(self.later[0])==3774

    def update(self):
        if self.updates<2048:return super().update()
        if self.updates>=4096:raise ValueError('Fixed endpoint complete')
        xs=[];ys=[]
        for count,source in zip(MIXTURE,(self.bank,self.first,self.later)):
            index=torch.randint(len(source[0]),(count,),generator=self.generator)
            xs.append(source[0][index]);ys.append(source[1][index])
        predicted=self.actor(torch.cat(xs));action,activation=losses(predicted,torch.cat(ys),self.weights)
        loss=action+activation
        if not torch.isfinite(loss):raise ValueError('Nonfinite supervised objective')
        self.optimizer.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_([p for p in self.actor.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        self.optimizer.step();self.updates+=1
        return dict(update=self.updates,action_mse=float(action.detach()),excitation_mse=float(activation.detach()),
                    gradient_norm=float(norm),mixture_counts=MIXTURE)

    def checkpoint(self):return {**super().checkpoint(),'algorithm':VERSION,'mixture_counts':MIXTURE}

    def restore(self,saved):
        if saved['algorithm']!=VERSION or saved.get('mixture_counts')!=MIXTURE:raise ValueError('Wrong weighted-feedback method')
        super().restore({**saved,'algorithm':BASE_VERSION})
