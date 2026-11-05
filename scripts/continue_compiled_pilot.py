"""Measure cheaper preview settings, then continue the verified graph controller."""

import subprocess
import sys


def run(*arguments):
    subprocess.run([sys.executable, *arguments], check=True)


if __name__ == "__main__":
    run("-m", "scripts.benchmark_render")
    run("-m", "human_fly.imitation", "--kind", "graph", "--graph-backend", "compiled",
        "--resume", "artifacts/imitation/graph-longer/checkpoint-007000.pt", "--steps", "40000",
        "--batch", "8", "--learning-rate", "0.0001", "--report-every", "5000",
        "--output", "artifacts/imitation/graph-compiled-40k")
    run("-m", "human_fly.stage0", "--mode", "student", "--checkpoint",
        "artifacts/imitation/graph-compiled-40k/checkpoint-040000.pt", "--torch-threads", "2",
        "--seeds", "0", "5", *map(str, range(100, 110)), "--render-stride", "0",
        "--output", "artifacts/stage0/graph-compiled-40k-headless")
