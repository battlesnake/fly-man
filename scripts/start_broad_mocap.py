"""Fresh broad-exploration fixed endpoint, with sealed qualification and pins."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

QUAL = Path('artifacts/verification/broad-mocap-learning-20261104')
RUN = Path('artifacts/repertoire/broad-mocap-20261104')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report = json.loads((QUAL/'report.json').read_text())
    launcher = json.loads((QUAL/'launcher-report.json').read_text())
    assert report['passed'] and launcher['passed'] and report['full_batch_checked']
    assert launcher['qualification_sha256'] == digest(QUAL/'report.json')
    for name, value in report['source_sha256'].items():
        assert digest(Path(name)) == value, name
    for name, value in report['artifacts'].items():
        assert digest(QUAL/name) == value, name
    pins = []
    for name in ('retained-controller', 'readout-recovery-candidate'):
        pin = json.loads(Path(f'configs/{name}.json').read_text())
        actual = digest(Path(pin['checkpoint']))
        assert actual == pin['checkpoint_sha256']
        pins.append(dict(name=name, checkpoint=pin['checkpoint'], sha256=actual))
    RUN.mkdir(parents=True, exist_ok=False)
    receipt = dict(created_at=datetime.now(ZoneInfo('Europe/Tallinn')).isoformat(),
                   qualification_sha256=digest(QUAL/'report.json'), pins=pins,
                   initializer_sha256=digest(QUAL/'initializer.pt'), source_sha256=report['source_sha256'],
                   target_warmup=4096, target_optimized_decisions=262144, exploration_std=.20,
                   cpu_only=True, learner_seconds=1620, supervisor_seconds=1680,
                   scope='Fresh initializer, engineering/failed weights excluded; physical admission pending.')
    (RUN/'prerequisites.json').write_text(json.dumps(receipt, indent=2)+'\n')
    command = [sys.executable, '-m', 'human_fly.runtime', '--seconds', '1680', '--',
               sys.executable, '-m', 'scripts.train_broad_mocap', '--output', str(RUN/'training'),
               '--seconds', '1620']
    raise SystemExit(subprocess.run(command).returncode)


if __name__ == '__main__':
    main()
