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

- 01:00 The unit `hf-night-20261120` started, but the smoke stage failed: `/home/mark/tmp/human-fly/venv-cuda/bin/python`
  was missing. A disk cleanup earlier that night had deleted `venv-cuda` and its uv cache. The unit was stopped, the
  environment rebuilt with `scripts/install_cuda` (8 minutes plus a queue wait; `requirements-cuda.lock`
  unchanged) and the night relaunched at 01:30 as `hf-night-20261120b` (folder `night-20261120b`; arms D until
  03:35, E until 05:30, F until 07:30; the same seed and flags). The smoke passed on the real CUDA path.
  The keep-list `ops/keep-list.md` records the inputs a night depends on.
- D's first stage was killed after 158 s (exit 124; the cause is not established, see below). The orchestrator's
  restart rule halves the learning rate after a non-zero exit, so **D trained at lr 5e-7, not 1e-6**, from iteration
  194 to 539. E and F ran at 1e-6.
- F's tripwire fired twice (teacher walk lost at guard rate 0.160 against 0.15, iterations 243 and 291); each time the
  orchestrator resumed from the last save (224, then 286). The final F iteration number includes these replays.
- All three arms completed and evaluated every save (train and dev, 6 starts per clip). WSL rebooted at about 07:30,
  after the last stage; nothing was in flight.

## Night results

Dense development grid (24 non-walk starts; mean fraction completed). Reference points: zero tracker 0.633,
B 193 (the seed) 0.683. Evaluation noise between neighbouring saves is about ±0.01–0.015.

| Iteration | D (σ 0.135, lr 5e-7) | E (σ 0.25) | F (σ 0.35) |
|---|---|---|---|
| ~224 | 0.693 | 0.689 | 0.679 |
| ~285 | 0.690 | 0.695 | 0.679 |
| ~348 | 0.673 | 0.695 | 0.699 |
| ~410 | 0.667 | 0.687 | 0.702 |
| ~442 | 0.667 | 0.696 | 0.719 |
| ~475 | 0.671 | 0.702 | 0.713 |
| last (539 / 542 / 527) | 0.668 | 0.680 | 0.723 |

- **F (σ 0.35) is the run that kept improving:** dense 0.679 → 0.723 over 300 iterations, with the last four saves
  all at 0.713–0.726. On the old 13-start grid its last save (527) has dev mean fraction **0.708**, **6/13**
  completions, error **0.186 m**, teacher walk **0.035 m**: it clears the success bar (0.62 or 4/13; 0.20 m; 0.06 m).
  The seed was 0.614, 3/13, 0.212 m.
- **E (σ 0.25)** is flat to slightly up (0.68–0.70; error improving 0.212 → 0.199 m). **D** peaked at 242 (0.704)
  then drifted back to 0.668. D ran at half the learning rate, so it is not a clean test of "does σ 0.135 keep
  growing"; the one clean statement is that halving the rate did not help.
- Training side (all three): every actor step accepted (`reverted` 0, median 4 steps, `lr_mult` 1.0 at the end),
  std stayed at its starting value to four digits (log-std does not learn at lr 1e-6, so σ is a fixed
  hyperparameter), median KL 0.005–0.007, marker error 0.24 → 0.15–0.17 m, teacher walk 0.033–0.039 m on every save.
- Train split at the last save: mean fraction D 0.692, E 0.729, F 0.725 (8 non-walk clips); teacher walk 1.0 for all.

### Reading

- Larger exploration noise helps only at the largest value tried: σ 0.35 beats 0.25 beats 0.135, and the gap opens
  after about 150 iterations, not at the start. This agrees with the 16 November finding that the KL region, not
  the optimiser, limits learning: a wider σ gives each KL-limited step more mean movement.
- σ 0.35 is near the tripwire's limit on the teacher walk (two trips at 0.160 against 0.15, none after iteration
  291); σ above 0.35 is likely to need a looser tripwire or a larger walk start share.
- **F 527 is a candidate, not adopted:** the disturbance matrix (calm, wind, lateral, back against graph-bal2x) has
  not been run, and `scripts/eval_student.py` takes a CommonStudent checkpoint, not a ReferenceStudent with its
  reference input, so that gate needs a small adapter first.

### Next

1. Disturbance matrix for F 527 (adapter for the tracker in `eval_student`; CPU, a day task).
2. Continue F for another full window; try σ 0.5 with the tripwire at 0.20 and a walk start share of 0.07.
3. Repeat D at lr 1e-6 only if the σ 0.135 question matters; it does not change the ranking of E and F.
4. The scheduled-σ idea from `docs/pufferlib-comparison-20261119.md` now has an input: σ high helps, so the
   question is whether to anneal late.
