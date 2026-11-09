# Plan: GPU-batched baseline first, then the graph (review of 8 Nov 2026)

Purpose: find out whether ANY policy can learn calm walking plus push recovery on the
current 700-muscle body at useful scale, then swap in the fly graph under the same
budget. Replaces the 131k-transition CPU recurrent PPO endpoint (flat at ~1.1 s episodes).
Written by a reviewer who read docs and artifacts but not the training code; every number
marked "derived" is arithmetic from the repo's own measurements, "estimate" is untested.

## Constraints (from AGENTS.md; unchanged)
- Everything under `aira confine --name <unique> --`. Reserve from measured peak, not 8 GiB.
- GPU: 00:30-08:30 unthrottled, <=8 GB aggregate VRAM, aim <7 GB. Daytime: paced 5 ms/10 ms, <10 GB.
- Main research track: learned muscle commands go through the fly graph. The MLP/GRU in
  Phases 0-2 are labelled diagnostic baselines, not the deliverable.
- No sub-agents. Keep failed runs, full falls, and unopened final tests.

## Known facts to build on
| Fact | Source |
|---|---|
| 1 world 15.51 MB, 4 worlds 17.27 MB, 16 worlds 24.33 MB model+data arrays | docs/gpu-simulation.md |
| So about 0.59 MB per extra world (derived); 4096 worlds is roughly 2.4 GB for physics arrays | derived |
| 16 worlds: 7,321 physics steps/s warm = about 730 control decisions/s (10 substeps, derived) | docs/gpu-simulation.md |
| Measured end-to-end loop at 16 worlds only 124 decisions/s: host observation loop, CPU inference, transfers, 10 ms pacing | docs/gpu-simulation.md |
| `HostBatch.observations` builds observations in a Python loop, one world at a time, on the host | human_fly/warp_batch.py |
| GPU and native diverge: ~0.53 m mean pelvis disagreement by 2 s on fixed inputs | docs/gpu-simulation.md |
| Graph state costs 138,639 x 4 B = 0.554 MB per environment per step (derived) | derived |
| CSR operator is 121 MB (15.09M non-zeros) | docs/graph-pilot.md |

## Phase 0 - throughput benchmark (decision gate, about half a day)
Extend `scripts/benchmark_mjwarp.py` (do not write a new family of scripts). Worlds N in
{16, 64, 256, 1024, 4096}; stop when VRAM nears 7 GB. Unthrottled, night window.
For each N report, per control decision (p50/p95): physics (10 substeps), muscle
activation, observation build, host-device transfer, policy inference (dummy MLP), reset,
and aggregate decisions/s; also VRAM peak, cold compile time.
Run twice: with the existing host observation path, and with a stub GPU-resident one
(zero-copy `wp.to_torch`, a random 2304-vector) to show what the host path costs.
Decision rule (aggregate decisions/s at N>=256, derived: 1e8 steps / rate):
| Rate | 1e8 steps takes | Action |
|---|---|---|
| >=2,000/s | ~14 h | Proceed with the muscle body, 1e8-step target |
| 500-2,000/s | 14-56 h | Proceed, target 3e7 steps, require behaviour-cloning init (Phase 2b) |
| <500/s | >56 h | Stop. Prove the pipeline on a smaller or PD-actuated body first |

## Phase 1 - GPU-resident observation, reward, termination, reset (1-2 days)
- Port the minimal phase-free observation (the 2304-input set used by the 27-fit comparison)
  to batched torch/warp tensor ops over all worlds. No per-world Python loop.
- Reward (imitation + task + effort) and termination (fall, invalid) as tensor ops.
  Reference-state initialisation and perturbation sampling (wind, lateral, back, mixed,
  with randomised timing/strength) per world on GPU.
- Verify against the native observation builder on saved states from N worlds: exact
  shape, max abs error, per-feature report. Keep the existing reset-bank exactness tests.
- Domain-randomise (mass, friction, muscle strength, action delay) so the policy does not
  overfit GPU float32 behaviour.

## Phase 2 - plain MLP/GRU PPO baseline (1-2 days of training)
- Standard PPO over N environments; 10^8 steps (or 3x10^7 per the gate). Checkpoints and
  periodic native evaluation on a FIXED matched set (the existing 500-case matrix, native
  physics) so the GPU/native gap is measured, never assumed away.
- 2a: from scratch. 2b: behaviour-cloning init from the 1.9M-row bank, then PPO.
  Allow this explicitly (the current ban on inherited weights discards the bank).
- Success for the baseline: beats the privileged teacher on the same 500 cases. Teacher is
  calm 82/100, wind 0/100, lateral 17/100, back 11/100, mixed 0/100 (30 s survivors).
- If the baseline cannot beat ~5 s calm at 3e7 steps, the problem is the body, reward or
  teacher, not the graph: stop and diagnose before Phase 3.

## Phase 3 - batched GPU recurrent graph (2 days)
- Full 138,639-node, 15.09M-edge operator as `torch.sparse_csr` on GPU, state [nodes x B].
  Two microsteps per decision, as in `human_fly/recurrent_connectome.py`. Inference only
  (rollouts): B=256-1024, state 0.14-0.55 GB. Estimate: <2 ms per decision per 256 envs
  (memory-bound; measure it).
- BPTT memory is the hard part. Naively storing every microstep for a 64-step window at
  B=512 is tens of GB (derived). Plan: store hidden state only at decision boundaries
  (0.554 MB per sequence-step), recompute the two microsteps with grad per step.
  64 sequences x 32 steps = about 1.1 GB (derived). Store window-start hidden states
  in fp16, or use 256 envs, to keep the rollout buffer under ~1.5 GB.
- Qualify against the existing CPU graph on a fixed input sequence: outputs and gradients
  to tolerance. Reuse the existing sequence-PPO code (`recurrent_ppo.py`); change the device only.

## Phase 4 - matched controls (same budget, same data, same eval)
Arms: graph (full recurrent), GRU of comparable parameter count, MLP, sign-aware
degree-preserving shuffled graph (>=3 shuffle seeds), same-size random sparse graph,
encoder->decoder only. Same I/O sizes and interface authority; report reachable-edge counts.
Evaluation: paired on the same 500 native cases per arm, 3 training seeds each. Report
Kaplan-Meier survival and restricted mean time-to-fall with cluster bootstrap by start
family. Treat 5/8-versus-6/8 style gates as screens only. Invalid episodes are adverse
outcomes, not censoring.

## Stop rules
- Do not extend the 131k CPU endpoint; preserve its checkpoint.
- Do not launch new teacher-takeover or predictor series until Phase 2 reports.
- One long confined job with periodic atomic checkpoints, not many 15-minute segments.
  Exact resume tested once. Reserve memory from the measured peak (segment 10: 3.5 GB peak
  against an 8.6 GB reservation).
