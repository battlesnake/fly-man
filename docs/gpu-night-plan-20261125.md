# GPU night plan: 25 November 2026, 01:00–07:30 Europe/Tallinn

## Question

The 24 Nov CPU work (`docs/claude-results-20261109.md` §21) showed that G 1037's back-push falls come entirely from the
reference input (reference ignored: 12/20 falls like graph-bal2x; full reference: 20/20), and that a gate on the
reference-error velocity removes them without retraining (gate 0.6–1.0, latched 100 ticks: held-out back falls 25/40
against graph-bal2x 27/40 and ungated 36/40; dense dev 0.785 against 0.798). Push robustness therefore no longer has
to come from training, and the motion score, which never plateaued under σ 0.35, can be pushed on its own.

Question for tonight: how far does the dense development score go if arm G is simply continued (σ 0.35, no back pushes)
for another 6.5 h, and does the gated tracker keep its back-push level at the new save?

## Arm

| Arm | Until | Flags | Seed |
|---|---|---|---|
| K | 07:30 | `--full-batch-update --walk-start-share 0.035` | `night-20261121/G/main-t1/ppo-01037.pt` (policy, critic, Adam; σ 0.35) |

Everything else as arm G on 21 Nov: lr 1e-6, reference layer ×100, tripwire 300 episodes at 0.15, rollback target 0.115,
`--eval-starts 6`. G 1037 is the seed rather than J 1232 or I 1233: arm G gained 0.075 dense in 510 iterations, while after about 195 iterations
of back-push training the dense score was level with G 1037 (J 1232 0.796, I 1233 0.807 against 0.798), so the push
exposure slowed the motion gain.

Launch: unit `hf-night-20261125` started 24 Nov 17:03 and waits for 01:00 (`RuntimeMaxSec` 55000, ending 08:20 at the
latest: hours from launch to 07:30 plus about 50 min). Checks at 01:23, 03:47, wrap-up 07:52.

## Decision metrics

At matched iteration: dense development score (G 1037 0.798; the 22 Nov arms at 1232/1233: 0.796/0.807), the old-grid bar,
teacher walk, tripwire trips. After the night, on CPU: the last save with gate B on the dense grid and on the back
condition (20 cases, keep-going). Adoption needs the old-grid bar, back falls within 2 of graph-bal2x with the gate
(survivors ≥ 6/20), calm and lateral level, and the paired matrix (`night-20261124/analysis/m-*`).

## Night log

- Unit `hf-night-20261125` waited from 17:03, smoke stage 01:00–01:03 (passed), arm K ran 01:02–07:30, iterations 1038 → 1581
  (544), orchestrator returned 0. No restart, rollback or rejected actor step; guard rate peak 0.077 (limit 0.15), last
  0.040; `lr_mult` 1.0; 4 actor steps per iteration; marker error 0.169 → 0.120. All saves evaluated (train and dev, 6 starts).

## Night results

Dense development mean fraction / old 13-start grid (G 1037: 0.798 / 0.772, 7/13, 0.175 m, teacher walk 0.041 m).

| Save | Dense dev | Old grid | Completions (of 13) | Error (m) | Teacher walk (m) |
|---|---|---|---|---|---|
| K 1067 | 0.793 | 0.780 | 8 | 0.169 | 0.043 |
| K 1182 | 0.823 | 0.820 | 9 | 0.156 | 0.042 |
| K 1267 | 0.828 | 0.817 | 9 | 0.159 | 0.040 |
| K 1485 (best) | **0.856** | 0.817 | 9 | 0.155 | 0.038 |
| K 1581 (last) | 0.842 | 0.801 | 6 | 0.162 | 0.038 |

- Rising to about iteration 1485, then flat at 0.84–0.85 (1470–1581: 0.847, 0.856, 0.852, 0.838, 0.846, 0.836, 0.847, 0.842):
  the first sign of a plateau at σ 0.35. Train split at 1581: walk 0.86 (G 1037: 0.652), stance 0.93, jab_left 0.83,
  jab_right 0.90, basketball 1.0, side_left 0.98, dance_steps 0.50.
- **K 1581 with gate B (CPU):** dense dev **0.814** (ungated 0.842), old grid 0.819, 8/13, 0.158 m, teacher walk 0.038 m.
  The gate costs 0.03 dense here (0.013 on G 1037).
- **Back pushes with gate B, K 1581:** first 20 cases **11 falls** (ungated 16; graph-bal2x 12; G 1037 gated 12);
  held-out cases 20–59 **24 falls of 40** (graph-bal2x 27, G 1037 gated B 25). Level with or slightly better than
  graph-bal2x. The paired matrix (calm, wind, lateral, back 100) of K 1581 + gate B is running (`analysis/m-K-*`).

