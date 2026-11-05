"""Freeze the development-selected walking candidate before a fresh-seed test."""

from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import sys

from human_fly.runtime import ZONE
from human_fly.stage0 import sha256


def main():
    checkpoint = Path("artifacts/imitation/graph-continuous-1/checkpoint-100000.pt")
    output = Path("artifacts/evaluation/walking-candidate-100k")
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "created_at": datetime.now(ZONE).isoformat(),
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "selection": "Higher ten-cycle development completion than 120k (6/10 vs 5/10); tied short completion (8/10).",
        "fresh_seeds": list(range(1000, 1020)),
        "fresh_seed_caveat": "New PRNG seeds; reset samples the same finite reference trajectory, not new motions or bodies.",
        "primary": "10 cycles, cycle-frame 1, original tracking threshold, no assistance",
        "secondary": "30 cycles and a 20 N lateral force for 0.10 s on development seeds 100–105",
        "no_tuning": "No candidate changes will be selected using these final-test outcomes tonight.",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    reports = []
    conditions = [
        ("test-long", list(range(1000, 1020)), ["--cycles", "10"]),
        ("dev-endurance", list(range(100, 106)), ["--cycles", "30"]),
        ("dev-push", list(range(100, 106)), ["--cycles", "10", "--push-y", "20"]),
    ]
    for condition, seeds, options in conditions:
        for controller in ("teacher", "graph"):
            destination = Path(f"artifacts/stage0/candidate-{controller}-{condition}")
            args = [sys.executable, "-m", "human_fly.stage0", "--mode",
                    "student" if controller == "graph" else "teacher",
                    "--seeds", *map(str, seeds), "--torch-threads", "2", "--cycle-frame", "1",
                    "--render-stride", "0", "--max-steps", "2000", "--output", str(destination), *options]
            if controller == "graph":
                args += ["--checkpoint", str(checkpoint)]
            subprocess.run(args, check=True)
            rows = json.loads((destination / "metrics.json").read_text())
            report = {
                "condition": condition, "controller": controller, "episodes": len(rows),
                "completed": sum(r["termination_reason"] == "horizon" for r in rows),
                "mean_duration_seconds": statistics.mean(r["simulation_seconds"] for r in rows),
                "durations": {r["seed"]: r["simulation_seconds"] for r in rows},
                "displacements_x_metres": {r["seed"]: r["pelvis_displacement"][0] for r in rows},
                "output": str(destination),
            }
            reports.append(report)
            (output / "results.json").write_text(json.dumps(reports, indent=2) + "\n")
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
