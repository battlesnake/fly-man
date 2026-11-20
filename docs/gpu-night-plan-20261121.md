# GPU night plan: 21 November 2026, 01:00–07:30 Europe/Tallinn

## Question

On 20 November σ 0.35 was the only arm that kept improving (dense development mean fraction 0.679 → 0.723;
old-grid bar met at 0.708, 6/13, 0.186 m, teacher walk 0.035 m; `docs/gpu-night-plan-20261120.md`). Two
questions for tonight, both from the same start (F save 527: policy, critic and Adam state):

1. Does σ 0.35 keep improving for another 3.5 hours, or does it plateau?
2. Does σ 0.5 improve faster than 0.35, and does the teacher walk survive it?

## Arms (sequential; the compute lock forbids overlap)

| Arm | Until | Flags | Notes |
|---|---|---|---|
| G | 04:20 | `--full-batch-update --walk-start-share 0.035` | σ stays 0.35 (stored in the save) |
| H | 07:30 | `--full-batch-update --walk-start-share 0.07 --resume-log-std -0.693` | σ 0.5; the walk start share is doubled because F tripped the teacher-walk tripwire twice at σ 0.35 (guard rate 0.160 against 0.15) |

Seed for both: `night-20261120b/F/main-t1/ppo-00527.pt`. Everything else as on 20 November (lr 1e-6, reference layer
×100, tripwire 300 episodes at 0.15, rollback target 0.115, dense grid `--eval-starts 6`).

## Checks before the night (CPU, 20 November)

- `eval_tracker --noise-std` of F 527 on the 10 s teacher walk at σ 0.35, 0.5, 0.7, four seeds each
  (results below).
- A disturbance matrix for the tracker: `eval_tracker --disturb-cases` (the 500-case review matrix's force pulses
  applied to the teacher walk from clip frame 0; calm, lateral, back and mixed, 20 cases each; the tracker and
  the zero tracker see identical pulses). Results below. The 500-case matrix's own source states are not aligned
  with the clip, so this is a proxy for the gate "no worse than graph-bal2x", not the original gate.

## Decision metrics

As before, at matched iteration: dense development mean fraction, the old-grid bar, teacher walk and tripwire
trips. The restart rule no longer halves the learning rate after a runtime supervision error (exit 124): on 20
November an `nvidia-smi` timeout cost arm D half its learning rate.

## Code changes

- `eval_tracker --disturb-cases --conditions --per-condition` (default off).
- `night_orchestrator`: exit 124 keeps the settings on restart.

## Night log

## Results of the CPU checks
