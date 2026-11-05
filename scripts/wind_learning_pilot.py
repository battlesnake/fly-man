"""Small CPU teacher-query refinement; retain all baselines and report paired dev scores."""
import json
from pathlib import Path
import subprocess
import sys


def run(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True)


checkpoint = Path("artifacts/imitation/graph-continuous-1/checkpoint-100000.pt")
run("scripts.validate_balance")
output = Path("artifacts/imitation/graph-wind-pilot")
data = Path("artifacts/imitation/graph-wind-data")
seeds = list(range(600, 624))
run("human_fly.dagger", "--checkpoint", checkpoint, "--seeds", *seeds,
    "--expert-probability", .5, "--cycles", 10, "--cycle-frame", 1,
    "--disturbances", "configs/balance-training.json", "--output", data)
prior = json.loads(Path("artifacts/imitation/graph-continuous-1/manifest.json").read_text())
roots = sorted({str(Path(row["path"]).parent.parent) for row in prior["train_episodes"]})
run("human_fly.imitation", "--kind", "graph", "--graph-backend", "compiled",
    "--resume", checkpoint, "--train-data", *roots, data,
    "--steps", 105000, "--batch", 8, "--learning-rate", .00005, "--report-every", 5000,
    "--output", output)
rows = []
for label, candidate in (("baseline", checkpoint), ("wind-pilot", output / "checkpoint-105000.pt")):
    for condition in ("calm", "wind"):
        target = Path(f"artifacts/stage0/{label}-wind-dev-{condition}")
        extra = ["--disturbances", "configs/wind-training.json"] if condition == "wind" else []
        run("human_fly.stage0", "--mode", "student", "--checkpoint", candidate,
            "--cycles", 10, "--cycle-frame", 1, "--render-stride", 0, "--torch-threads", 2,
            "--seeds", *range(100, 110), "--output", target, *extra)
        results = json.loads((target / "metrics.json").read_text())
        rows.append({"candidate":label, "condition":condition, "path":str(target),
                     "completed":sum(r["termination_reason"] == "horizon" for r in results),
                     "episodes":len(results), "mean_seconds":sum(r["simulation_seconds"] for r in results)/len(results)})
(output / "paired-development-results.json").write_text(json.dumps(rows, indent=2)+"\n")
print(json.dumps(rows), flush=True)
