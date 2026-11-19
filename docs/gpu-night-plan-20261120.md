# GPU night plan: 20 November 2026, 01:00–07:30 Europe/Tallinn

## Question

Does the slow learning of 16 November (arm B, σ = 0.135) continue, and does
more exploration noise make it faster? Both are tested from the same
starting point, B-sigma save 193.

## Daytime checks (19 November, CPU)

### A denser development grid shows the 16 November gain was broad

`scripts/eval_tracker.py --starts 6` evaluates six evenly spaced starts per
clip (k/6; the old grid, 0, 1/3 and 2/3, is a subset). Development bank,
24 non-walk starts, same trackers as the 16 November table:

| Save | Completed | Mean fraction | Error (all) | Starts better / worse (> 0.02) | Summed gain | Gain without the best start | Teacher walk |
|---|---|---|---|---|---|---|---|
| Zero tracker | 5/24 | 0.633 | 0.2002 | – | – | – | 0.039 |
| A 23 (σ 0.05) | 5/24 | 0.633 | 0.2000 | 2 / 1 | −0.01 | −0.03 | 0.038 |
| B 74 | 5/24 | 0.658 | 0.2015 | 5 / 1 | +0.59 | +0.29 | 0.038 |
| B 118 | 4/24 | 0.668 | 0.1975 | 8 / 2 | +0.82 | +0.55 | 0.037 |
| **B 193** | 5/24 | **0.683** | 0.1985 | 9 / 2 | +1.20 | +0.77 | 0.039 |
| C 137 (4 clips) | 4/24 | 0.646 | 0.2017 | 4 / 2 | +0.29 | −0.01 | 0.035 |

- The gain grows with training, 74 → 118 → 193 (+0.025, +0.035, +0.050 in
  mean fraction), and A shows none. It is not the one bistable start: the
  summed gain without the best start is +0.77.
- By clip, B 193 against the zero tracker: walking_other_subject 0.584 →
  0.681, tai_chi 0.562 → 0.669, quick_side 0.822 → 0.828, dance_other
  0.566 → 0.555.
- The old success bar was set on the 13-start grid, so the 16 November
  verdict (not adopted) stands. The dense grid is added evidence; the bar
  itself is evaluated on the old grid, which is a subset of the dense rows
  (start fractions 0, 0.33, 0.67).

### Exploration noise at the evaluator

The 20 s native teacher walk with B 193's mean output plus pre-tanh Gaussian
noise (3 seeds each): σ 0.05, 0.135, 0.25 and 0.35 all complete it with
marker error 0.037–0.043 m (no fall, no loss). The training noise at σ up to
0.35 does not break the walk by itself; the tripwire still guards the
training drift.

## Arms (each seeded from B-sigma save 193: its policy, critic and Adam state)

Common: `--ref-mode error`, 512 worlds, 384 starts, minibatch 512, base lr
1e-6, reference layer ×100, `--full-batch-update`, `--walk-start-share
0.035`, saves every 10 minutes, tripwire 0.15 over 300 episodes with a
50-iteration warm-up after each start, rollback target at a rate of at most
0.115, no reference-rate cut, at most 3 rollbacks per arm, native
evaluation of the newest save on 6 start fractions (`--eval-starts 6`), and
a final-save evaluation by the wrapper for every arm but the last.

| Arm | Until | σ (`--resume-log-std`) | Reading |
|---|---|---|---|
| D | 03:10 | 0.135 (as saved) | the 16 November run, continued: does the gain keep growing? |
| E | 05:20 | 0.25 (−1.386) | more noise, same start |
| F | 07:30 | 0.35 (−1.05) | still more |

Arms are compared at the same iteration count by evaluating saves of the
same age by day (saves are kept every 10 minutes); the speed of the shared
machine differs between arms.

## Decision metrics

- **Training:** equal-weight lost-or-fell per clip (teacher walk excluded),
  last 50 iterations of the arm against iterations 194–240 (the seed's own
  state, after the 50-iteration warm-up); and reward per step. 16 November:
  B moved −0.014 and +0.013 over 193 iterations.
- **Native, dense development grid, paired with B 193 (0.683) and the zero
  tracker (0.633):** an arm is better than the continuation if its saves of
  equal age score higher mean fraction with more starts better than worse.
- **Safety:** teacher walk completed with error at most 0.06 m on every
  evaluated save; training teacher-walk loss at most 0.12 over its last 300
  episodes.
- **Adoption:** unchanged: the bar of `docs/gpu-night-plan-20261114.md` on
  the old grid (dev mean fraction at least 0.62 or 4/13, error at most
  0.20 m, teacher walk at most 0.06 m), plus the calm/wind/lateral/back
  matrix no worse than graph-bal2x (a day task for the candidate).

## Code changes (all default off)

- `eval_tracker --starts N`, `--noise-std`, `--noise-seed`.
- `gpu_tracker --resume-log-std`: sets the exploration log-std after
  loading a ppo.pt.
- `night_orchestrator --eval-starts`; `night_arms.sh`: a seed per arm and a
  final-save evaluation for every arm but the last.

## Night log
