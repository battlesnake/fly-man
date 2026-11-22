# GPU night plan: 22 November 2026, started 02:11 (window 01:00–08:00 Europe/Tallinn)

## Question

G 1037 (σ 0.35) tracks motion clips well (dense dev 0.798, old grid 0.772, 7/13) but fails the push-from-behind
check: 0/20 survivors against 8/20 for graph-bal2x (B 193 8/20, F 527 1/20). Can the tracker keep its motion gain
and recover the back push if its episodes include pushes at the review matrix's strength?

**Correction to the 21 Nov reading.** I wrote that the tracker's training episodes had no force pulses. They do
(`episode_spec` at `--push-difficulty` 0.3), but at 9–27 N for shoves and 6–42 N for jabs, from random directions,
in a quarter of episodes each. The review's back push is 30–90 N for 30–60 ticks on thoracic1 in +x starting at tick
100–150. The tracker was never trained at the strength the gate uses; that, not an absence of pushes, is the
likely cause (still a hypothesis until an arm recovers).

## Change

`gpu_tracker --back-push-share p` (default 0): a fraction p of episodes replace their pushes by one back push drawn
from the review matrix's range (thoracic1, +x, 30–90 N uniform, 30–60 ticks, start tick 100–150).

## Arms (both seeded from G 1037: `night-20261121/G/main-t1/ppo-01037.pt`, σ 0.35)

| Arm | Until | Flags |
|---|---|---|
| I | 04:55 | `--full-batch-update --walk-start-share 0.035 --back-push-share 0.25` |
| J | 07:30 | `--full-batch-update --walk-start-share 0.035 --back-push-share 0.5` |

Launch: unit `hf-night-20261122` at 02:11 (inside the window, so it started at once; `RuntimeMaxSec` 23400, sized
from the launch time after the 21 Nov mistake). Tripwire loosened because pushed walk episodes are lost far more
often than calm ones (graph-bal2x loses 12/20 back pushes): `--guard-rate 0.35 --rollback-rate 0.30`; the
per-save calm teacher-walk check still decides "held".

## Decision metrics

At matched iteration: dense dev score (G 1037: 0.798 at iteration 1037; the old grid 0.772) and, for any candidate,
the back-push survivors out of 20 (`eval_tracker --disturb-cases --conditions back --per-condition 20`; graph-bal2x
8/20; allow 2) plus the full matrix. Success = back survivors within 2 of graph-bal2x with the old-grid bar kept.

## Night log
