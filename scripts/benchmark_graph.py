"""Measure forward and learning steps on the full distributed graph, on CPU."""

import json
from pathlib import Path
import resource
import statistics
import time

from scipy import sparse
import torch

from human_fly.connectome import PROCESSED
from human_fly.graph_policy import ConnectomePolicy
from human_fly.runtime import ROOT


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    matrix = sparse.load_npz(PROCESSED / "incoming_l2.npz")
    model = ConnectomePolicy(matrix)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    results = []
    for batch in (1, 8, 32):
        obs = torch.randn(batch, 748)
        target = torch.tanh(torch.randn(batch, 100))
        inference, learning = [], []
        for step in range(4):
            before = time.perf_counter()
            with torch.no_grad():
                action = model(obs)
            elapsed = time.perf_counter() - before
            if step:
                inference.append(elapsed)
            before = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = (model(obs) - target).square().mean()
            loss.backward()
            optimizer.step()
            elapsed = time.perf_counter() - before
            if step:
                learning.append(elapsed)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite graph loss")
        record = {"batch": batch, "forward_median_seconds": statistics.median(inference),
                  "learning_step_median_seconds": statistics.median(learning),
                  "random_target_loss": float(loss.detach())}
        results.append(record)
        print(json.dumps(record), flush=True)
    output = ROOT / "artifacts/connectome/benchmark.json"
    report = {"device": "cpu", "torch_threads": 2, "neurons": matrix.shape[0],
              "edges": matrix.nnz, "parameters": sum(p.numel() for p in model.parameters()),
              "config": model.config, "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "measurements": results, "scope": "synthetic forward/backward benchmark, not trained locomotion"}
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
