# GPU night plan: 27 November 2026, 01:00–07:30 Europe/Tallinn

## Question

Night 26 Nov showed that training under the velocity gate (arm L) and with 25% back pushes (arm M) leaves the gated
dense dev score flat at 0.80–0.82 (K 1581 gated 0.814, L 1774 0.822, M 1759 0.799; ungated K plateau 0.84) and the
disturbance matrix level with graph-bal2x or better. The exploration noise has been σ 0.35 since 20 Nov (the largest
value that keeps the teacher walk), and σ is effectively fixed (`log_std` moves about 1e-3 per run). The native
evaluations are noise-free. Does a lower training σ from the same converged policy raise the gated motion score
(less noise in the returns, a policy that is polished for the deterministic evaluation), or does the exploration it
loses stop the improvement?

## Arms (sequential; both seeded from L 1774, `night-20261126/L/main-t1/ppo-01774.pt`: policy, critic, Adam; gate stored)

| Arm | Until | Flags | σ |
|---|---|---|---|
| P | 04:15 | `--full-batch-update --walk-start-share 0.035 --vel-gate 0.6,1.0,100 --resume-log-std -1.386` | 0.25 |
| Q | 07:30 | same, `--resume-log-std -1.897` | 0.15 |

Everything else as 26 Nov (lr 1e-6, reference layer ×100, tripwire 300 episodes at 0.35, rollback target 0.30,
`--eval-starts 6`). The control is arm L itself (σ 0.35, same seed, 193 iterations: 0.802–0.823 dense, flat). No code change:
`--resume-log-std` already exists. Matched-iteration comparison against L at the same iteration count after the seed.

## Decision metrics

Gated dense dev at matched iteration against L (0.822 at 1774; saves 1596–1774 spanned 0.802–0.823, neighbour noise about
±0.015), the old-grid bar, teacher walk, tripwire trips and rollbacks. A σ arm counts as better only if its dense dev
is above 0.84 (the ungated plateau) at its last saves, or clearly above L's band over several saves. On CPU afterwards:
back-push checks (first 20, held-out 40) for each last save, and the paired matrix for the better arm.

## Launch

Unit `hf-night-20261127`, 27 Nov 00:45 (waits until 01:00), `RuntimeMaxSec` 25200 (ends 07:45 at the latest).
Checks 01:23, 04:27, wrap-up 07:52. CPU work in parallel: the review matrix's own source states and the deployment path of
the gate (see `claude-results` §24 when done).
