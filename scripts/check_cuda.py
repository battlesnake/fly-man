"""Tiny CUDA allocation/sparse-gradient check; launch via runtime --gpu at night."""
import argparse
import json
from pathlib import Path

import torch

from human_fly.cuda import configure_allocator
from human_fly.imitation import checkpoint_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('artifacts/imitation/graph-wind-pilot/checkpoint-105000.pt'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/verification/cuda-preflight.json'))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve the previous CUDA preflight; choose a new output path')
    torch.set_num_threads(2)
    report = configure_allocator(torch)
    # CPU loads/compiles the dependency graph before any model data moves to CUDA.
    path = args.checkpoint
    saved = torch.load(path, map_location='cpu', weights_only=True)
    policy = checkpoint_policy(saved, backend='compiled')
    torch.manual_seed(41)
    x = torch.randn(2, policy.config['observation_dim'])
    with torch.no_grad():
        expected = policy(x)
    policy.to('cuda:0')
    predicted = policy(x.to('cuda:0'))
    torch.testing.assert_close(predicted.detach().cpu(), expected, atol=1e-4, rtol=1e-3)
    predicted.square().mean().backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters()):
        raise AssertionError('Non-finite sparse-path gradients')
    if not any(p.grad is not None and torch.count_nonzero(p.grad) for p in policy.parameters()):
        raise AssertionError('Missing policy gradients')
    # Verify allocator rejection without actually allocating more than the cap.
    rejected = False
    try:
        oversized = torch.empty(report['allocator_limit_bytes'] + 1, dtype=torch.uint8, device='cuda:0')
    except torch.OutOfMemoryError:
        rejected = True
    if not rejected:
        del oversized
        raise AssertionError('Allocator accepted an oversized request')
    torch.cuda.synchronize()
    report.update(torch_version=torch.__version__, cuda_build=torch.version.cuda,
                  max_action_difference=float((predicted.detach().cpu()-expected).abs().max()),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  oversized_allocation_rejected=rejected,
                  scope='Numerical/allocator smoke check only; no learning-speed or recovery claim')
    from human_fly.stage0 import sha256
    report.update(checkpoint=str(path), checkpoint_sha256=sha256(path))
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError('Preserve the previous CUDA preflight; choose a new output path')
    output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
