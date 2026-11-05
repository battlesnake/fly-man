"""Verify query collection at its two endpoints against independent saved runs."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    root = Path("artifacts/verification/queries")
    comparisons = (("teacher", 1., 10, Path("artifacts/imitation/teacher-train/seed-10")),
                   ("student", 0., 100, Path("artifacts/stage0/mlp-pilot-headless/seed-100")))
    checks = []
    for name, probability, seed, original in comparisons:
        output = root / name
        subprocess.run([sys.executable, "-m", "human_fly.dagger", "--checkpoint",
                        "artifacts/imitation/mlp-pilot/checkpoint-005000.pt",
                        "--seeds", str(seed), "--expert-probability", str(probability),
                        "--output", str(output)], check=True)
        with np.load(output / f"seed-{seed}/traces.npz") as query, np.load(original / "traces.npz") as prior:
            for key in ("observation", "policy_observation", "policy_action", "applied_action",
                        "qpos", "reward", "integration_state"):
                if not np.array_equal(query[key], prior[key]):
                    raise AssertionError(f"Query {name} endpoint changed {key}")
            chosen = query["teacher_selected"]
            assert np.all(chosen == bool(probability))
            expected = np.where(chosen[:, None], query["expert_action"], query["student_action"])
            assert np.array_equal(expected, query["policy_action"])
            checks.append({"endpoint": name, "identical_arrays": True, "seed": seed,
                           "steps": len(chosen), "student_teacher_action_mse":
                           float(np.square(query["student_action"] - query["expert_action"]).mean())})
    (root / "validation.json").write_text(json.dumps({"passed": True, "checks": checks}, indent=2) + "\n")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
