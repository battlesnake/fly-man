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

- 02:11 unit started at once; arm I (25% back pushes) ran 02:11–04:54, iterations 1038 → 1233; arm J (50%) 04:54–07:28,
  1038 → 1232. No restart, no rejected actor step, no rollback in either arm (guard rate peak I 0.213, J 0.350
  against the 0.35 limit; last 0.19 and 0.26). Teacher-walk check held on every evaluated save.
- The night evaluator skipped saves under the machine load (about 80); J's last save (1232) was evaluated on the CPU
  after the night (dev job `hf-eval-J1232-dev`, back-push job `hf-back-J`).

## Night results

Dense development mean fraction / old 13-start grid (G 1037: 0.798 / 0.772, 7/13, 0.175 m, teacher walk 0.041 m).

| Save | Dense dev | Old grid | Completions (of 13) | Error (m) | Teacher walk (m) |
|---|---|---|---|---|---|
| I 1052 | 0.801 | 0.764 | 6 | 0.179 | 0.038 |
| I 1127 | 0.791 | 0.760 | 7 | 0.172 | 0.041 |
| I 1233 (last) | 0.807 | 0.780 | 7 | 0.176 | 0.036 |
| J 1054 | 0.798 | 0.764 | 7 | 0.172 | 0.044 |
| J 1140 | 0.817 | 0.781 | 8 | 0.166 | 0.042 |
| J 1232 (last) | 0.796 | 0.766 | 7 | 0.163 | 0.043 |

(Completions counted on the 12 non-walk old-grid starts plus the teacher walk.)

- **Motion tracking is not hurt by back-push training:** both arms stay at or above G 1037 (0.798), J 1140 best at
  0.817. Train-split means at I 1233 / J 1140: walk 0.604 / 0.636, stance 0.858 / 0.853, basketball 0.99.
- **Back-push survivors (20 cases; graph-bal2x 8, B 193 8, F 527 1, G 1037 0):** **I 1233: 3/20** (17 lost references,
  no falls; mean fraction 0.495, G 1037 0.375, zero tracker 0.625). The 25% share moved it from 0 to 3, still 5 below
  graph-bal2x and outside the 2-case allowance. **J 1232: 0/20** (20 lost references, no falls; mean fraction 0.381, G 1037 0.375):
  the 50% share did no better than G 1037, and worse than the 25% share (I 0.495).
- Reading (revised after J 1232): the hypothesis is **not supported**. 25% gave 3/20 (mean fraction 0.495), 50% gave
  0/20 (0.381, level with G 1037), so more push exposure did not help, and I's three survivors may be noise (the
  case-by-case fractions of I are 0.28–0.61 with three at 1.0). J 1232's dense score also fell from J 1140's 0.817
  to 0.796 (old grid 0.766, 7/13, 0.163 m, teacher walk 0.043 m). Neither arm is adoptable: the back gate fails.
- **No physical fall in any run, any controller** (zero tracker, B, F, G, I, J). The "lost" count is the mean marker
  error against the clip passing 0.4 m, i.e. the fly is displaced from the reference and the clip keeps moving on.
  The proxy therefore measures loss of reference after a push, not loss of balance, and graph-bal2x (which ignores the
  reference) is not measured on the same footing. Open question for the next step (see §20): whether the gate should
  count falls, or recovery to the reference, and what the review matrix's original "survivor" meant.

