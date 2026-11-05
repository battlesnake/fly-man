"""One bounded, auditable round of expert-query aggregation and student evaluation."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch


def run(*arguments):
    subprocess.run([sys.executable, *map(str, arguments)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--expert-probability", type=float, default=.5)
    parser.add_argument("--updates", type=int, default=10000)
    parser.add_argument("--prior-data", type=Path, nargs="+", default=[Path("artifacts/imitation/teacher-train")])
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    if not args.name.replace("-", "").isalnum() or args.episodes < 1 or args.updates < 1:
        raise ValueError("Require a simple run name and positive work sizes")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    step = checkpoint["step"] + args.updates
    data = Path(f"artifacts/imitation/{args.name}-data")
    output = Path(f"artifacts/imitation/{args.name}")
    evaluation = Path(f"artifacts/stage0/{args.name}-headless")
    run("-m", "human_fly.dagger", "--checkpoint", args.checkpoint, "--expert-probability", args.expert_probability,
        "--seeds", *range(args.seed_start, args.seed_start + args.episodes), "--output", data)
    run("-m", "human_fly.imitation", "--kind", checkpoint["kind"], "--resume", args.checkpoint,
        "--steps", step, "--batch", 8 if checkpoint["kind"] == "graph" else 64,
        "--report-every", 2000, "--train-data", *args.prior_data, data, "--output", output)
    trained = output / f"checkpoint-{step:06}.pt"
    run("-m", "human_fly.stage0", "--mode", "student", "--checkpoint", trained, "--torch-threads", 2,
        "--seeds", 0, 5, *range(100, 110), "--render-stride", 0, "--output", evaluation)
    metrics = json.loads((evaluation / "metrics.json").read_text())
    validation = [m for m in metrics if 100 <= m["seed"] < 110]
    summary = {"checkpoint": str(trained), "validation_completed": sum(m["termination_reason"] == "horizon" for m in validation),
               "validation_episodes": len(validation), "data": str(data),
               "scope": "pure-student validation after mixed-policy training collection"}
    (output / "closed-loop-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if args.capture:
        run("-m", "human_fly.replay", "--episode", evaluation / "seed-100", "--camera", "oblique",
            "--quality", "fast", "--output", f"artifacts/replays/{args.name}-seed100-oblique")
        run("-m", "human_fly.inspector", "--episodes", "artifacts/stage0/teacher-validation/seed-100",
            "artifacts/stage0/graph-longer-headless/seed-100", "artifacts/stage0/graph-compiled-40k-headless/seed-100",
            evaluation / "seed-100", evaluation / "seed-101", "--output", f"artifacts/inspector-{args.name}")
        run("-m", "human_fly.review")


if __name__ == "__main__":
    main()
