"""Exercise the real command-line launch and deadline resume with zero updates."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path('artifacts/verification/free-mocap-learning-20261104')
    assert json.loads((root/'report.json').read_text())['passed']
    first, second = root/'launcher-zero', root/'launcher-zero-resume'
    subprocess.run([sys.executable, '-m', 'scripts.train_free_mocap', '--output', str(first),
                    '--seconds', '0'], check=True, timeout=60)
    initial_result = json.loads((first/'result.json').read_text())
    subprocess.run([sys.executable, '-m', 'scripts.train_free_mocap', '--output', str(second),
                    '--seconds', '0', '--resume', initial_result['checkpoint']], check=True, timeout=60)
    final_result = json.loads((second/'result.json').read_text())
    # Import the numerical stack after children exit, keeping host memory bounded.
    import torch
    from scripts.qualify_mocap_learning import exact
    from human_fly.free_mocap import VERSION, BODY
    from scripts.train_mocap_repertoire_guarded import METHOD
    first_saved = torch.load(initial_result['checkpoint'], map_location='cpu', weights_only=True)
    second_saved = torch.load(final_result['checkpoint'], map_location='cpu', weights_only=True)
    exact(first_saved, second_saved)
    for result in (initial_result, final_result):
        assert not result['completed_endpoint'] and result['steps'] == result['returned'] == result['warmup_steps'] == 0
        assert digest(Path(result['checkpoint'])) == result['checkpoint_sha256']
    assert first_saved['algorithm'] == VERSION and first_saved['optimizer_method'] == METHOD
    assert first_saved['body_sha256'] == digest(BODY)
    assert first_saved['qualification_sha256'] == digest(root/'report.json')
    assert first_saved['state_dict']['encoder.weight'].shape[1] == 2304
    assert first_saved['critic']['0.weight'].shape[1] == 2477
    assert not first_saved['optimizer']['state'] and not first_saved['value_optimizer']['state']
    report = dict(passed=True, launch_resume_exact=True, physical_decisions=0, optimizer_updates=0,
                  qualification_sha256=digest(root/'report.json'), first=initial_result, resumed=final_result,
                  scope='Actual launcher/qualification/anchor/checkpoint routing only. Engineering checkpoint excluded from production.')
    (root/'launcher-report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('first','resumed')}))


if __name__ == '__main__':
    main()
