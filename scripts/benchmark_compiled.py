"""Check full-graph vs dependency-compiled computation on a trained checkpoint."""

import argparse
import json
from pathlib import Path
import resource
import statistics
import time

import numpy as np
import torch

from human_fly.imitation import checkpoint_policy
from human_fly.stage0 import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(51)
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    full = checkpoint_policy(saved, "full")
    compiled = checkpoint_policy(saved, "compiled")
    with np.load("artifacts/imitation/teacher-validation/seed-100/traces.npz") as trace:
        observations = torch.from_numpy(trace["policy_observation"][:32].astype(np.float32))
        targets = torch.from_numpy(trace["policy_action"][:32].astype(np.float32))
    expected, actual = full(observations), compiled(observations)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=5e-6)
    (expected - targets).square().mean().backward()
    (actual - targets).square().mean().backward()
    gradient_errors = {}
    for (name, a), (_, b) in zip(full.named_parameters(), compiled.named_parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=5e-6, msg=name)
        gradient_errors[name] = float((a.grad - b.grad).abs().max())
    timings = []
    for name, model in (("full", full), ("compiled", compiled)):
        for batch in (1, 8, 32):
            forwards, backwards = [], []
            for _ in range(6):
                with torch.no_grad():
                    before = time.perf_counter()
                    model(observations[:batch])
                    forwards.append(time.perf_counter() - before)
                model.zero_grad(set_to_none=True)
                before = time.perf_counter()
                (model(observations[:batch]) - targets[:batch]).square().mean().backward()
                backwards.append(time.perf_counter() - before)
            timings.append({"backend": name, "batch": batch,
                            "forward_median_seconds": statistics.median(forwards[1:]),
                            "forward_backward_median_seconds": statistics.median(backwards[1:])})
    report = {"passed": True, "checkpoint_sha256": sha256(args.checkpoint),
              "action_max_abs_difference": float((actual - expected).detach().abs().max()),
              "gradient_max_abs_differences": gradient_errors,
              "operators": compiled.compiled_shapes, "timings": timings,
              "combined_benchmark_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "scope": "algebraically equivalent dependency reduction; float tolerance checked on real trained weights"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
