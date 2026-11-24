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
