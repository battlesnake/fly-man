"""Complete the command-bound-corrected frozen diagnostic and physical review."""
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import torch
from human_fly.runtime import seconds_available,ZONE


def main():
    assert torch.version.cuda is None and not torch.cuda.is_available()
    assert seconds_available(datetime.now(ZONE),1200.)>=1190.
    root=Path('artifacts/verification/temporal-exploration-clipped-20261103')
    for name,command in (
        ('probe',[sys.executable,'-u','-B','-m','scripts.probe_temporal_exploration','--output',str(root),'--clip-commands']),
        ('review',[sys.executable,'-u','-B','-m','scripts.review_temporal_exploration','--root',str(root),'--slug','temporal-exploration-clipped-20261103'])):
        print(name,flush=True)
        with root.with_name(root.name+'-'+name+'.log').open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':main()
