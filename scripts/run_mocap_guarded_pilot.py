"""Versioned launcher wiring and failure evidence around the qualified optimizer."""
from collections import deque
import json
from pathlib import Path
import sys

import numpy as np

from human_fly.mocap_learning import MotionEnv, InvalidPhysics
import scripts.train_mocap_repertoire as base
from scripts.train_mocap_repertoire_guarded import GuardedLearner, QUAL


class RecordingEnv(MotionEnv):
    def __init__(self, output):
        super().__init__();self.output=Path(output);self.recent=deque(maxlen=64)

    def reset(self, *args, **kwargs):
        observation=super().reset(*args,**kwargs);self.recent.clear();return observation

    def step(self, action, *args, **kwargs):
        self.recent.append((self.snapshot(),np.asarray(action).copy()))
        try:return super().step(action,*args,**kwargs)
        except InvalidPhysics as exc:
            self.output.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(self.output/'failure-prefix.npz',
                integration_state=np.asarray([x for x,_ in self.recent]),
                muscle_action=np.asarray([a for _,a in self.recent]))
            metadata={**self.stats,'phase':self.phase,'initial_phase':self.initial_phase,
                      'reference':self.reference.item,'last_valid_time':float(self.data.time),
                      'reason':str(exc),'scope':'Read-only last64 pre-action states/commands and actual episode metadata.'}
            (self.output/'failure-episode.json').write_text(json.dumps(metadata,indent=2)+'\n')
            raise


class RecordingLearner(GuardedLearner):
    output=None

    def collect(self, *args, **kwargs):
        if self.env is None:self.env=RecordingEnv(self.output)
        first=len(self.episode_rows)
        try:return super().collect(*args,**kwargs)
        finally:
            with (Path(self.output)/'episodes.jsonl').open('a') as stream:
                for row in self.episode_rows[first:]:stream.write(json.dumps(row)+'\n')


def configure(output):
    RecordingLearner.output=Path(output)
    base.Learner=RecordingLearner
    base.QUAL=QUAL
    # The original default argument was bound to v1's directory at definition.
    # Route explicitly to the guarded qualification, even though bytes agree.
    original_loader=base.load_anchors
    base.load_anchors=lambda:original_loader(QUAL)


def main():
    index=sys.argv.index('--output');configure(Path(sys.argv[index+1]))
    base.main()


if __name__=='__main__':main()
