"""Describe tracking failures without treating the stopping threshold as a fall."""

import json
from pathlib import Path

import numpy as np
import torch

from human_fly.stage0 import load_components, sha256


def main():
    torch.set_num_threads(1)
    env, normalizer, _, _ = load_components("zero", False)
    model = env.unwrapped.model
    names = [None] * model.nq
    for joint in range(model.njnt):
        start = int(model.jnt_qposadr[joint])
        end = int(model.jnt_qposadr[joint + 1]) if joint + 1 < model.njnt else model.nq
        for i in range(start, end):
            names[i] = model.joint(joint).name + (f"[{i - start}]" if end - start > 1 else "")
    normalizer.close()
    graph = Path("artifacts/stage0/candidate-graph-test-long")
    teacher = Path("artifacts/stage0/candidate-teacher-test-long")
    results, paired = [], []
    for metrics in json.loads((graph / "metrics.json").read_text()):
        seed = metrics["seed"]
        student_path = graph / f"seed-{seed}/traces.npz"
        teacher_path = teacher / f"seed-{seed}/traces.npz"
        with np.load(student_path) as student, np.load(teacher_path) as expert:
            for key in ("qpos", "qvel", "act"):
                np.testing.assert_array_equal(student[key][0], expert[key][0])
            paired.append(seed)
            if metrics["termination_reason"] == "horizon":
                continue
            end = metrics["steps"]
            error = np.abs(student["qpos"][-1] - student["reference_target"][-1])
            teacher_error = np.abs(expert["qpos"][end] - expert["reference_target"][end - 1])
            ranked = np.argsort(error[3:])[::-1][:5] + 3
            results.append({
                "seed": seed, "time_seconds": metrics["simulation_seconds"],
                "tracking_error": float(error[3:].mean()),
                "teacher_tracking_error_at_same_time": float(teacher_error[3:].mean()),
                "pelvis_height_range_m": [float(student["pelvis"][:, 2].min()), float(student["pelvis"][:, 2].max())],
                "initial_pelvis_height_m": float(student["pelvis"][0, 2]),
                "final_pelvis_height_m": float(student["pelvis"][-1, 2]),
                "policy_output_fraction_abs_above_0_99": float((np.abs(student["policy_action"]) > .99).mean()),
                "largest_final_coordinate_errors": [{"coordinate": names[i], "error_radians": float(error[i]),
                                                       "teacher_error_radians": float(teacher_error[i])} for i in ranked],
                "trace_sha256": sha256(student_path),
            })
    report = {"scope": "post-evaluation diagnosis; no model selection or training based on these results",
              "paired_initial_qpos_qvel_act_verified_seeds": paired,
              "failure_definition": "original mean absolute qpos[3:] tracking error exceeds 0.06; not a fall classifier",
              "failed_episodes": results}
    output = Path("artifacts/evaluation/walking-candidate-100k/failure-analysis.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
