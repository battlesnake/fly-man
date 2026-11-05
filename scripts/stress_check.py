"""Compare the teacher and graph student under explicitly changed task conditions."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()
    reports = []
    for condition, options in (("push", ["--push-y", "20"]), ("long", ["--cycles", "10"])):
        for mode in ("teacher", "student"):
            output = Path(f"artifacts/stage0/{args.prefix}-{mode}-{condition}")
            subprocess.run([sys.executable, "-m", "human_fly.stage0", "--mode", mode,
                            *(["--checkpoint", str(args.checkpoint)] if mode == "student" else []),
                            "--torch-threads", "2", "--seeds", *map(str, range(100, 106)),
                            "--render-stride", "0", "--output", str(output), *options], check=True)
            rows = json.loads((output / "metrics.json").read_text())
            reports.append({"condition": condition, "controller": mode, "episodes": len(rows),
                            "completed": sum(r["termination_reason"] == "horizon" for r in rows),
                            "durations": [r["simulation_seconds"] for r in rows],
                            "applied_push_impulses_Ns": [r["perturbation"]["applied_impulse_y_newton_seconds"] for r in rows],
                            "output": str(output)})
    path = Path(f"artifacts/stage0/{args.prefix}-stress-summary.json")
    path.write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps(reports), flush=True)


if __name__ == "__main__":
    main()
