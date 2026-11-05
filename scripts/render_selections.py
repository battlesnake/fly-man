"""Save typical, best, and worst evaluations as alternate-camera state replays."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--camera", choices=("side", "front", "oblique", "top"), default="oblique")
    parser.add_argument("--seeds", type=int, nargs="+", help="Restrict the selection pool, e.g. held-out validation seeds")
    args = parser.parse_args()
    metrics = json.loads((args.run / "metrics.json").read_text())
    pool = [m for m in metrics if args.seeds is None or m["seed"] in args.seeds]
    if not pool:
        raise ValueError("Empty selection pool")
    median = statistics.median(m["return"] for m in pool)
    selected = {}
    for role, episode in (("best return", max(pool, key=lambda m: m["return"])),
                          ("typical return", min(pool, key=lambda m: abs(m["return"] - median))),
                          ("worst return", min(pool, key=lambda m: m["return"]))):
        selected.setdefault(episode["seed"], []).append(role)
    output = args.run.parent.parent / "replays"
    selection = {"rule": "best, nearest median, and worst episode return; retain all evaluation metrics",
                 "pool_seeds": [m["seed"] for m in pool],
                 "selected": [{"seed": seed, "reasons": roles} for seed, roles in selected.items()]}
    selection_file = args.run / f"selection-{args.camera}.json"
    if selection_file.exists():
        raise FileExistsError(selection_file)
    selection_file.write_text(json.dumps(selection, indent=2) + "\n")
    for seed in selected:
        subprocess.run([sys.executable, "-m", "human_fly.replay",
                        "--episode", str(args.run / f"seed-{seed}"), "--camera", args.camera,
                        "--output", str(output / f"{args.run.name}-seed-{seed}-{args.camera}")], check=True)


if __name__ == "__main__":
    main()
