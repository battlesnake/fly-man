"""Live CPU-only checks of telemetry and owned process-group cleanup, under AIRA."""

import argparse
import os
from pathlib import Path
import sys

from human_fly.runtime import ROOT, own_cgroup, read_vram, run


def main():
    cgroup = own_cgroup()
    print("Current scope GPU usage:", read_vram(cgroup), "bytes", flush=True)
    marker = ROOT / "artifacts/runtime/timeout-child.pid"
    code = (
        "import subprocess,sys,time; from pathlib import Path; "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
        f"Path({str(marker)!r}).write_text(str(p.pid)); time.sleep(30)"
    )
    args = argparse.Namespace(seconds=1, gpu=False, verify_cpu=True, command=[sys.executable, "-c", code])
    result = run(args)
    if result != 124:
        raise AssertionError(f"Expected timeout, got {result}")
    child = int(marker.read_text())
    stat = Path(f"/proc/{child}/stat")
    if stat.exists() and stat.read_text().split(")", 1)[1].split()[0] != "Z":
        raise AssertionError("Owned child survived timeout cleanup")
    print("Timeout returned 124 and owned parent/child processes stopped.", flush=True)


if __name__ == "__main__":
    main()
