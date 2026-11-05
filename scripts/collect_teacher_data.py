"""Collect disjoint training/validation episode seeds using the reproduced teacher."""

import argparse
import subprocess
import sys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", choices=("legs", "full"), default="legs")
    args = parser.parse_args()
    prefix = "teacher" if args.body == "legs" else "fullbody-teacher"
    for name, seeds in (("train", range(10, 50)), ("validation", range(100, 110))):
        subprocess.run([
            sys.executable, "-m", "human_fly.stage0", "--mode", "teacher",
            "--body", args.body,
            "--seeds", *map(str, seeds), "--render-stride", "0",
            "--output", f"artifacts/imitation/{prefix}-{name}",
        ], check=True)
