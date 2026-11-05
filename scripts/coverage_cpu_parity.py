"""Load a discarded CUDA engineering checkpoint in the actual CPU review env."""
import argparse
import json
from pathlib import Path

import torch

from human_fly.imitation import checkpoint_policy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','inputs','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    assert torch.__version__=='2.10.0+cpu' and torch.version.cuda is None
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    actor=checkpoint_policy(saved,backend='compiled').eval()
    x=torch.load(a.inputs,map_location='cpu',weights_only=True)
    with torch.inference_mode():out=actor(x)
    torch.save(out,a.output)
    print(json.dumps(dict(torch_version=torch.__version__,rows=len(out),physical_decisions=0)))


if __name__=='__main__':main()
