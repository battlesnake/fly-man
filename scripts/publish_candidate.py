"""Publish rule-selected candidate replays and compare them with the teacher."""

import json
from pathlib import Path
import statistics
import subprocess
import sys


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True)


def main():
    batch = Path("artifacts/stage0/candidate-graph-test-long")
    rows = json.loads((batch / "metrics.json").read_text())
    median = statistics.median(r["return"] for r in rows)
    chosen = [("best return", max(rows, key=lambda r: r["return"])),
              ("nearest median return", min(rows, key=lambda r: abs(r["return"] - median))),
              ("worst return", min(rows, key=lambda r: r["return"]))]
    selection = {"pool": [r["seed"] for r in rows],
                 "selected": [{"reason": reason, "seed": r["seed"]} for reason, r in chosen]}
    path = batch / "selection-final.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(selection, indent=2) + "\n")
    episodes = [batch / f"seed-{r['seed']}" for _, r in chosen]
    # Pair the worst graph outcome with its teacher under identical initial conditions.
    episodes.append(Path("artifacts/stage0/candidate-teacher-test-long") / f"seed-{chosen[-1][1]['seed']}")
    for episode in episodes:
        run("-m", "human_fly.replay", "--episode", episode, "--quality", "fast", "--camera", "oblique",
            "--output", Path("artifacts/replays") / f"{episode.parent.name}-{episode.name}-oblique")
    run("-m", "human_fly.inspector", "--episodes", *episodes,
        "--output", "artifacts/inspector-walking-candidate")
    run("-m", "scripts.summarize_experiments")
    run("-m", "human_fly.review")
    run("-m", "scripts.validate_stage0")
    run("-m", "unittest", "discover", "-s", "tests", "-v")
    subprocess.run(["node", "scripts/check_review.mjs", "artifacts/inspector-walking-candidate"], check=True)


if __name__ == "__main__":
    main()
