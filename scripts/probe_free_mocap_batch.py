"""One full production-size engineering batch, discarded before fresh training."""
import json
from pathlib import Path
import time

import torch

from human_fly.stage0 import sha256
from scripts.train_free_mocap import Learner, QUAL
from scripts.train_mocap_repertoire import load_anchors


def main():
    torch.set_num_threads(2)
    path = QUAL/'full-batch-report.json'
    assert not path.exists()
    report = json.loads((QUAL/'report.json').read_text())
    assert report['passed'] and json.loads((QUAL/'launcher-report.json').read_text())['passed']
    for name, digest in report['source_sha256'].items():
        assert sha256(Path(name)) == digest, name
    saved = torch.load(QUAL/'initializer.pt', map_location='cpu', weights_only=True)
    learner = Learner(saved, load_anchors(QUAL))
    for _ in range(4):
        learner.warmup()
    started = time.monotonic()
    batch = learner.collect(512)
    collection_seconds = time.monotonic()-started
    metrics = learner.optimize(batch)
    assert learner.step == learner.returned == 512 and metrics['distance'] <= .02
    result = dict(passed=True, decisions=512, metrics=metrics, collection_seconds=collection_seconds,
                  total_seconds=time.monotonic()-started, qualification_sha256=sha256(QUAL/'report.json'),
                  engineering_weights_discarded=True, scope='Full-size memory/optimizer smoke, no policy evaluation.')
    path.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
