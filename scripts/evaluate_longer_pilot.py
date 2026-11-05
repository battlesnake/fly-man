"""Evaluate immutable graph checkpoints and verify the new collection/replay tools."""

import argparse
from pathlib import Path
import subprocess
import sys


def run(*arguments):
    subprocess.run([sys.executable, *arguments], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    run("-m", "scripts.benchmark_compiled", "--checkpoint", args.checkpoint,
        "--output", "artifacts/connectome/compiled-benchmark.json")
    seeds = ["0", "5", *map(str, range(100, 110))]
    for name, checkpoint, silenced in (
        ("graph-longer-headless", args.checkpoint, False),
        ("graph-longer-silenced", args.checkpoint, True),
    ):
        run("-m", "human_fly.stage0", "--mode", "student", "--checkpoint", checkpoint,
            "--torch-threads", "2", "--seeds", *seeds, "--render-stride", "0",
            "--output", f"artifacts/stage0/{name}", *(["--silence-readout"] if silenced else []))
    run("-m", "human_fly.stage0", "--mode", "student", "--checkpoint",
        args.checkpoint, "--graph-backend", "compiled",
        "--torch-threads", "2", "--seeds", *seeds, "--render-stride", "0",
        "--output", "artifacts/stage0/graph-longer-compiled")
    run("scripts/check_queries.py")
    run("-m", "human_fly.replay", "--episode", "artifacts/stage0/graph-pilot-headless/seed-0",
        "--camera", "oblique", "--stride", "1", "--output", "artifacts/replays/graph-pilot-seed0-oblique")
    run("scripts/render_selections.py", "--run", "artifacts/stage0/graph-longer-headless",
        "--seeds", *map(str, range(100, 110)))
    run("scripts/render_selections.py", "--run", "artifacts/stage0/mlp-pilot-headless",
        "--seeds", *map(str, range(100, 110)))
    alias = Path("artifacts/stage0/teacher-validation")
    alias.symlink_to("../imitation/teacher-validation", target_is_directory=True)
    # Fixed same-seed comparison, independent of return-based selection.
    for name in ("teacher-validation", "graph-longer-headless", "mlp-pilot-headless"):
        output = Path(f"artifacts/replays/{name}-seed-100-oblique")
        if not output.exists():
            run("-m", "human_fly.replay", "--episode", f"artifacts/stage0/{name}/seed-100",
                "--camera", "oblique", "--output", str(output))
    run("scripts/validate_stage0.py")
    run("-m", "human_fly.review")
