"""Bootstrap longer tracking using explicit cycle-relative actor observations."""

import subprocess
import sys


def run(*arguments):
    subprocess.run([sys.executable, *map(str, arguments)], check=True)


if __name__ == "__main__":
    run("-m", "scripts.check_cycle_frame")
    run("-m", "human_fly.dagger", "--checkpoint", "artifacts/imitation/graph-dagger-3/checkpoint-070000.pt",
        "--cycles", 10, "--cycle-frame", 1, "--expert-probability", .5, "--seeds", *range(400, 440),
        "--output", "artifacts/imitation/graph-continuous-1-data")
    run("-m", "human_fly.imitation", "--kind", "graph", "--resume", "artifacts/imitation/graph-dagger-3/checkpoint-070000.pt",
        "--steps", 100000, "--batch", 8, "--report-every", 5000, "--train-data",
        "artifacts/imitation/teacher-train", "artifacts/imitation/graph-dagger-1-data",
        "artifacts/imitation/graph-dagger-2-data", "artifacts/imitation/graph-dagger-3-data",
        "artifacts/imitation/graph-continuous-1-data", "--output", "artifacts/imitation/graph-continuous-1")
    for name, options in (("graph-continuous-1-short", []), ("graph-continuous-1-long", ["--cycles", 10, "--cycle-frame", 1])):
        run("-m", "human_fly.stage0", "--mode", "student", "--checkpoint",
            "artifacts/imitation/graph-continuous-1/checkpoint-100000.pt", "--torch-threads", 2,
            "--seeds", 0, 5, *range(100, 110), "--render-stride", 0, "--output", f"artifacts/stage0/{name}", *options)
