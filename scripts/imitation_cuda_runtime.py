"""One fixed engineering module under unchanged daytime watchdog and cleanup."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
from human_fly import runtime
from human_fly.common_data_packing import digest

MODULE='scripts.probe_imitation_cuda'
RECEIPT=Path('artifacts/verification/imitation-pacing-routing-20261108/report.json')


def arguments():
    return argparse.Namespace(gpu=False,gpu_daytime=True,gpu_telemetry='cli',gpu_work_ms=5.,gpu_pause_ms=10.,
        overnight=False,verify_cpu=False,verify_cpu_selective=False,seconds=120.,
        command=['/home/mark/tmp/human-fly/venv-cuda/bin/python','-m',MODULE])


def main():
    import sys
    if len(sys.argv)!=1: raise ValueError('Fixed engineering module only')
    receipt=json.loads(RECEIPT.read_text())
    if not receipt['passed']: raise ValueError('Unverified pacing routing')
    for path, expected in receipt['source_sha256'].items():
        if digest(path)!=expected: raise ValueError('Changed source or pause marker: '+path)
    if Path('artifacts/verification/imitation-baseline-cuda-20261108').exists():
        raise ValueError('Preserve prior attempt; no automatic repeat')
    with patch.object(runtime,'PACED_MODULES',runtime.PACED_MODULES|{MODULE}):
        raise SystemExit(runtime.run(arguments()))


if __name__=='__main__': main()
