"""Bounded lock admission for the shared CUDA check; never overlaps runtime jobs."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time


def main():
    started=time.monotonic();wait_limit=360.
    preflight=json.loads(Path('artifacts/runtime/common-student-gpu-preflight-20261106.json').read_text())
    def check_pause():
        for path,expected in preflight['pause_marker_sha256'].items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
                raise RuntimeError('Pause/hold marker changed while queued; no CUDA launched')
    check_pause()
    with Path('artifacts/runtime/compute.lock').open('a') as lock:
        while True:
            check_pause()
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                fcntl.flock(lock,fcntl.LOCK_UN)
                break
            except BlockingIOError:
                if time.monotonic()-started>=wait_limit:
                    raise TimeoutError('Existing runtime did not release its lock; no CUDA launched')
                time.sleep(1)
    # The runtime reacquires nonblocking and fails closed if another job raced us.
    check_pause()
    remaining=max(60.,480.-(time.monotonic()-started))
    receipt=Path('artifacts/runtime/common-student-qualification-lock-20261106.json')
    receipt.write_text(json.dumps(dict(waited_seconds=time.monotonic()-started,
        runtime_seconds=remaining,qualification_started=True))+'\n')
    subprocess.run(['.venv/bin/python','-m','human_fly.runtime','--gpu','--seconds',str(remaining),'--',
        '/home/mark/tmp/human-fly/venv-cuda/bin/python','-m','scripts.qualify_common_students'],check=True)


if __name__=='__main__':main()
