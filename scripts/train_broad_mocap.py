"""Fresh, versioned broader-exploration pilot; no rejected actor continuation."""
from pathlib import Path
import sys

from human_fly.free_mocap import VERSION as PARENT_VERSION
from scripts.train_free_mocap import Learner as ParentLearner
import scripts.train_mocap_repertoire as base

VERSION = 'free-root-public-mocap-broad-v1'
QUAL = Path('artifacts/verification/broad-mocap-learning-20261104')
STEPS = 262144
STD = .20
_load_anchors = base.load_anchors


class Learner(ParentLearner):
    def __init__(self, saved, anchors, seed=811):
        if saved['algorithm'] != VERSION or saved.get('exploration_std') != STD:
            raise ValueError('Wrong broader-exploration initializer')
        super().__init__({**saved, 'algorithm':PARENT_VERSION}, anchors, seed)
        self.std = STD

    def checkpoint(self):
        return {**super().checkpoint(), 'algorithm':VERSION, 'exploration_std':STD}

    def restore(self, saved):
        if saved['algorithm'] != VERSION or saved.get('exploration_std') != STD:
            raise ValueError('Cannot restore a different exploration method')
        super().restore({**saved, 'algorithm':PARENT_VERSION})


def configure(output):
    Learner.output = Path(output)
    base.QUAL, base.STEPS, base.Learner = QUAL, STEPS, Learner
    base.load_anchors = lambda:_load_anchors(QUAL)


def main():
    configure(Path(sys.argv[sys.argv.index('--output')+1]))
    base.main()


if __name__ == '__main__':
    main()
