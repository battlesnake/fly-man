"""CPU development diagnostics: matched starts, point pushes, and full falls."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from human_fly.imitation import Student
from human_fly.runtime import ZONE
from human_fly.stage0 import load_components, record_episode, sha256, source_manifest


def main(args):
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_disturbances.py", "-v"], check=True)
    # Preserve the selected checkpoint's original evaluation numerics.
    torch.set_num_threads(2)
    scenarios = json.loads(Path("configs/balance-diagnostics.json").read_text())
    env, norm, _, config = load_components("zero", False, 30)
    student = Student(args.checkpoint)
    results = []
    try:
        for scenario in scenarios:
            directory = args.output / scenario["name"]
            directory.mkdir(parents=True, exist_ok=False)
            manifest = source_manifest()
            manifest.update(created_at=datetime.now(ZONE).isoformat(), config=config, mode="student",
                            task_changes={"diagnostic_continuation": True, "disturbances": scenario["config"]},
                            student={"checkpoint":str(args.checkpoint), "sha256":sha256(args.checkpoint)},
                            scope="development diagnostic; original tracking failure retained separately")
            (directory / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
            batch = []
            for seed in args.seeds:
                m = record_episode(env, norm, student, "student", seed, directory / f"seed-{seed}",
                                   1800 if scenario["name"] == "calm" else 600, 0, False, cycle_frame=1,
                                   disturbance_config=scenario["config"], continue_after_failure=True)
                m["scenario"] = scenario["name"]
                batch.append(m)
                results.append(m)
                print(json.dumps({k:m[k] for k in ("scenario","seed","simulation_seconds","first_tracking_failure_seconds","physical_fall","termination_reason")}), flush=True)
            (directory / "metrics.json").write_text(json.dumps(batch,indent=2)+"\n")
            (args.output / "results.json").write_text(json.dumps(results,indent=2)+"\n")
        # With zero disturbances, the continuation must reproduce the original prefix exactly.
        prefix = []
        original_checkpoint = Path("artifacts/imitation/graph-continuous-1/checkpoint-100000.pt")
        for seed in args.seeds if sha256(args.checkpoint) == sha256(original_checkpoint) else []:
            old = Path(f"artifacts/stage0/candidate-graph-dev-endurance/seed-{seed}")
            with np.load(old / "traces.npz") as a, np.load(args.output / f"calm/seed-{seed}/traces.npz") as b:
                for key in ("qpos", "qvel", "act", "policy_action", "pose_mae"):
                    np.testing.assert_array_equal(a[key], b[key][:len(a[key])])
            prefix.append({"seed":seed, "original_prefix":"bit-identical", "trace_sha256":sha256(old / "traces.npz")})
        (args.output / "prefix-check.json").write_text(json.dumps(prefix or {"scope":"New checkpoint; original-controller prefix equality is not applicable"},indent=2)+"\n")
    finally:
        norm.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=Path("artifacts/imitation/graph-continuous-1/checkpoint-100000.pt"))
    p.add_argument("--output",type=Path,default=Path("artifacts/balance/baseline"))
    p.add_argument("--seeds",type=int,nargs="+",default=[102,104])
    main(p.parse_args())
