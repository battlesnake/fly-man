"""Render the requested long failures and successful pushed walks from saved states."""
import json
from pathlib import Path
import subprocess
import sys

from human_fly.stage0 import sha256

for run, seeds in (("candidate-graph-dev-endurance", [102, 104]), ("candidate-graph-dev-push", [104, 103, 102])):
    for seed in seeds:
        source = Path(f"artifacts/stage0/{run}/seed-{seed}")
        output = Path(f"artifacts/replays/{run}-seed-{seed}-annotated")
        if (output / "manifest.json").exists():
            assert json.loads((output / "manifest.json").read_text())["source_trace_sha256"] == sha256(source / "traces.npz")
            continue
        subprocess.run([sys.executable, "-m", "human_fly.replay", "--episode", str(source),
                        "--output", str(output), "--camera", "oblique", "--quality", "fast", "--annotate"], check=True)
subprocess.run([sys.executable, "-m", "human_fly.review"], check=True)
subprocess.run([sys.executable, "-m", "scripts.validate_stage0"], check=True)
