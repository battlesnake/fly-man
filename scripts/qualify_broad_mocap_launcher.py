"""Exercise real zero-update launch/resume and exact review entrypoint routing."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path('artifacts/verification/broad-mocap-learning-20261104')
    assert json.loads((root/'report.json').read_text())['passed']
    first, second = root/'launcher-zero', root/'launcher-zero-resume'
    subprocess.run([sys.executable, '-m', 'scripts.train_broad_mocap', '--output', str(first),
                    '--seconds', '0'], check=True, timeout=60)
    a = json.loads((first/'result.json').read_text())
    subprocess.run([sys.executable, '-m', 'scripts.train_broad_mocap', '--output', str(second),
                    '--seconds', '0', '--resume', a['checkpoint']], check=True, timeout=60)
    b = json.loads((second/'result.json').read_text())
    import torch
    from scripts.qualify_mocap_learning import exact
    from scripts.train_broad_mocap import QUAL, VERSION, STD, STEPS
    from human_fly.free_mocap import MotionEnv, BODY
    import scripts.review_broad_mocap as review
    saved = [torch.load(x['checkpoint'], map_location='cpu', weights_only=True) for x in (a,b)]
    exact(*saved)
    assert saved[0]['algorithm'] == VERSION and saved[0]['exploration_std'] == STD
    assert saved[0]['qualification_sha256'] == digest(root/'report.json')
    assert saved[0]['body_sha256'] == digest(BODY)
    for x in (a,b):
        assert not x['completed_endpoint'] and x['steps'] == x['returned'] == x['warmup_steps'] == 0
        assert digest(Path(x['checkpoint'])) == x['checkpoint_sha256']
    assert not saved[0]['optimizer']['state'] and not saved[0]['value_optimizer']['state']
    checked = []
    def check_review():
        assert review.review.QUAL == QUAL and review.review.VERSION == VERSION
        assert review.review.MotionEnv is MotionEnv and review.review.STEPS == STEPS == 262144
        checked.append(True)
    review.review.main = check_review
    review.main()
    assert checked == [True]
    result = dict(passed=True, launch_resume_exact=True, review_routing_checked=True,
                  physical_decisions=0, optimizer_updates=0, qualification_sha256=digest(root/'report.json'),
                  first=a, resumed=b, scope='Actual launch/resume and review routing only; engineering checkpoints excluded.')
    (root/'launcher-report.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('first','resumed')}))


if __name__ == '__main__':
    main()
