"""Record matched baseline/failure examples and check upstream sampling mode."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    jobs = [
        ["--mode", "teacher", "--seeds", "5", "--render-stride", "1",
         "--output", "artifacts/stage0/teacher-failure"],
        ["--mode", "zero", "--seeds", "0", "--render-stride", "1",
         "--output", "artifacts/stage0/passive-rendered"],
        ["--mode", "reference", "--seeds", "0", "--render-stride", "2",
         "--output", "artifacts/stage0/reference-rendered"],
        ["--mode", "teacher", "--seeds", *map(str, range(10)), "--render-stride", "0",
         "--stochastic", "--output", "artifacts/stage0/teacher-stochastic"],
    ]
    for args in jobs:
        subprocess.run([sys.executable, "-m", "human_fly.stage0", *args], check=True, cwd=ROOT)
    subprocess.run([sys.executable, "-m", "human_fly.review"], check=True, cwd=ROOT)
