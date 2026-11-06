"""Pinned CPU-wheel inference only on the new CUDA engineering snapshot."""
import copy
import os
from pathlib import Path
import torch
from scipy import sparse
from human_fly.connectome import PROCESSED
from human_fly.task_graph_actor import TaskGraphActor


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and torch.version.cuda is None
    torch.set_num_threads(1)
    root=Path('artifacts/verification/task-sac-cuda-20261107')
    saved=torch.load(root/'cpu-inference-input.pt',map_location='cpu',weights_only=True)
    assert saved['engineering_only']
    c=copy.deepcopy(saved['config']);f=c['features'];f['graph_arithmetic']='sparse'
    actor=TaskGraphActor(f['groups'],saved['normalization_mean'],saved['normalization_variance'],
        matrix=sparse.load_npz(PROCESSED/'incoming_l2.npz'),seed=f['seed'],
        graph_inputs=f['graph_inputs'],graph_outputs=f['graph_outputs'],graph_interface_seed=f['graph_interface_seed'],
        log_std_bounds=c['log_std_bounds'],initial_log_std=c['initial_log_std'])
    actor.load_checked(dict(config=c,state_dict=saved['state_dict']))
    with torch.inference_mode():actions=actor.deterministic(saved['raw'])
    torch.save(dict(actions=actions,torch=torch.__version__,cuda=torch.version.cuda),root/'cpu-actions.pt')


if __name__=='__main__':main()
