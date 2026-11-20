# GPU night plan: 21 November 2026, 01:00–07:30 Europe/Tallinn

## Question

On 20 November σ 0.35 was the only arm that kept improving (dense development mean fraction 0.679 → 0.723;
old-grid bar met at 0.708, 6/13, 0.186 m, teacher walk 0.035 m; `docs/gpu-night-plan-20261120.md`). Two
questions for tonight, both from the same start (F save 527: policy, critic and Adam state):

1. Does σ 0.35 keep improving for another 3.5 hours, or does it plateau?
2. Does doubling the walk start share (0.035 to 0.07) reduce teacher-walk tripwire trips without slowing the gain? (σ 0.5 was the planned question; it failed the walk noise check.)

## Arms (sequential; the compute lock forbids overlap)

| Arm | Until | Flags | Notes |
|---|---|---|---|
| G | 04:20 | `--full-batch-update --walk-start-share 0.035` | σ stays 0.35 (stored in the save) |
| H | 07:30 | `--full-batch-update --walk-start-share 0.07` | σ 0.35; the walk start share is doubled because F tripped the teacher-walk tripwire twice (guard rate 0.160 against 0.15). σ 0.5 was planned for H but failed the noise check (below) |

Seed for both: `night-20261120b/F/main-t1/ppo-00527.pt` (policy, critic and Adam state). Everything else as on 20 November
(lr 1e-6, reference layer ×100, tripwire 300 episodes at 0.15, rollback target 0.115, `--eval-starts 6`). Launched
20 November 09:47 as unit `hf-night-20261121` (waits until 01:00). H therefore tests the walk start share, not σ:
the σ ladder stops at 0.35.

## Checks before the night (CPU, 20 November)

- `eval_tracker --noise-std` of F 527 on the 10 s teacher walk at σ 0.35, 0.4, 0.45, 0.5, 0.7, four seeds each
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

### Noise check of F 527 on the 10 s teacher walk (4 seeds each; pass = 4/4 completed, error at most 0.06 m)

| σ | completed (per seed) | mean marker error (m) | pass |
|---|---|---|---|
| 0.35 | 1, 1, 1, 1 | 0.035–0.041 | yes |
| 0.40 | 1, 0.91, 1, 1 | 0.038–0.079 | no |
| 0.45 | 0.40, 0.77, 1, 0.18 | 0.040–0.102 | no |
| 0.50 | 0.37, 0.48, 1, 0.16 | 0.048–0.113 | no |
| 0.70 | 0.18, 0.12, 0.13, 0.18 | 0.149–0.192 | no |

σ 0.35 is the largest tested value that keeps the walk; the F tripwire trips at 0.35 are consistent with that edge.


### Disturbance matrix on the teacher walk (20 cases per condition, identical force pulses; 11 s walk from clip frame 0)

Survivors (completed the walk) / lost (reference error above 0.4 m, i.e. a fall in progress) / mean fraction completed. No physical falls were flagged in any run.

| Condition | zero tracker (graph-bal2x) | B 193 (seed) | F 527 |
|---|---|---|---|
| calm | 20 / 0 / 1.000 | 20 / 0 / 1.000 | 20 / 0 / 1.000 |
| lateral | 12 / 8 / 0.737 | 13 / 7 / 0.767 | 12 / 8 / 0.732 |
| back | 8 / 12 / 0.625 | 8 / 12 / 0.607 | **1 / 19 / 0.464** |
| mixed | 0 / 20 / 0.353 | 0 / 20 / 0.376 | 0 / 20 / 0.383 |

**F 527 fails the gate in the back condition**: 1 of 20 survive against 8 of 20 for graph-bal2x and for the seed (the
noise allowance was 2 cases). Calm, lateral and mixed are level. B 193 matches graph-bal2x everywhere. So the σ 0.35
gain on motion clips came with a weaker response to a push from behind; F 527 is **not adoptable** as it stands.
Caveat: this proxy starts from the clip's first frame, not the review matrix's source states.
Consequence for tonight: the arms keep their σ and walk share, but the disturbance matrix becomes a per-save check
(it takes about 4 hours per save at the current machine load), and the candidate to adopt is the best save that holds
the back condition, not the best dense score.
