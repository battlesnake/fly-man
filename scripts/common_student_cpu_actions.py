"""Pinned CPU-wheel inference check of an engineering common-student snapshot."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from human_fly.common_students import CommonStudent, VERSION
from human_fly.connectome import PROCESSED
from human_fly.sequence_bank import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--fixture',type=Path,required=True)
    parser.add_argument('--normalization',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(1)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    config=dict(saved['config']);assert config.pop('version')==VERSION
    graph_sha=config.pop('wiring_sha256');config['graph_arithmetic']='sparse'
    matrix=sparse.load_npz(PROCESSED/'incoming_l2.npz') if config['kind']=='graph' else None
    with np.load(args.normalization) as norm:
        actor=CommonStudent(mean=norm['mean'],variance=norm['variance'],matrix=matrix,**config)
    assert actor.config['wiring_sha256']==graph_sha
    actor.load_state_dict(saved['state_dict'])
    with np.load(args.fixture) as data:raw=torch.from_numpy(data['raw_x'][:2,:16].copy())
    with torch.inference_mode():actions,state=actor.sequence(raw)
    torch.save(dict(actions=actions,state=state),args.output)
    args.output.with_suffix('.json').write_text(json.dumps(dict(torch=torch.__version__,
        checkpoint_sha256=digest(args.checkpoint),output_sha256=digest(args.output),
        graph_arithmetic='sparse',physical_decisions=0))+'\n')


if __name__=='__main__':main()
