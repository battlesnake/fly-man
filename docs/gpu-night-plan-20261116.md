# GPU night plan: 16 November 2026 (opened 02:33; launched 03:11)

Nothing ran on the night of 15 November: the review of 14 November ended at
19:35 and the "go" reached me at 02:33 on 16 November, inside the window.

## Question

Does PPO learn on the clips at all once the update is allowed to take
aimed steps and the clips get more of the data? Both were limiting on 14
November (`docs/gpu-night-plan-20261114.md`, "Reading").

## Disturbance gate: the ±3 input clamp fails

The 14 November review found that clamping the normalised physical inputs of
graph-bal2x at ±3 instead of ±10 raised the number of responding groups on
clip starts and gave 4 → 6 of 21 survivals with the loss limit off. It
changes the retained controller, so it had to pass the disturbance matrix
first (n = 20 per condition, same cases and checkpoint as
`artifacts/claude/eval/graph-bal2x-n20`):

| Condition | Clamp 10 (survivors, mean time) | Clamp 5 | Clamp 3 |
|---|---|---|---|
| calm | 20, 30.0 s | 20, 30.0 s | 20, 30.0 s |
| back | 10, 17.2 s | 7, 13.4 s | 4, 9.6 s |
| lateral | 14, 22.2 s | 13, 21.0 s | 15, 23.5 s |
| wind | 15, 26.5 s | 14, 27.2 s | 16, 28.7 s |
| mixed | 0, 3.7 s | 0, 3.7 s | 0, 3.9 s |

Pushes from behind lose 3–6 survivors out of 10. **Rejected.** The option
stays in the code (`--obs-clamp`, default 10, stored in every save) for
later tests.

## Changes (all off by default; the night passes them explicitly)

- `--full-batch-update`: one actor step per epoch on the gradient of the
  whole rollout (512-row chunks accumulated), then a KL check on a fixed
  4,096-row subset. A step with KL above 1.5 × the target is undone and
  halves an adaptive rate multiplier (`lr_mult`, floor 1/32); KL below half
  the target raises it by 25 %. Logged: `actor_steps`, `lr_mult`,
  `reverted`.
- The logged KL, policy loss, anchor and clip fraction are now divided by the
  actor steps taken, not by all 128 minibatches (the old dilution).
- `--walk-start-share 0.035`: the teacher walk starts 3.5 % of the episodes,
  about 20 % of the ticks (14 Nov: 74–83 %).
- Tripwire: `--guard-episodes 300`; rollback target eligibility at a rate of
  at most 0.115 (`--rollback-rate`); no reference-rate cut on a rollback
  (`--rollback-ref-divisor 1`).
- `scripts/night_arms.sh`: runs arms one after another (the GPU lock is
  exclusive). All but the last arm skip waiting for their evaluation.
- Checked: CPU smoke with all new flags (8 worlds, 4 iterations; the
  overshoot revert fired as designed); rollback-target unit test with the
  new option; wrapper loop with failing arms. Found and fixed: argparse
  refuses `--tracker-extra "--flag"`, so the wrapper writes
  `--tracker-extra=...`.

## Arms (fresh from graph-bal2x, zero reference layer, fresh critic)

Common: `--ref-mode error`, 512 worlds, 384 starts, minibatch 512,
base lr 1e-6, reference layer ×100 (the adaptive multiplier lowers it),
saves every 10 minutes, native evaluation of the newest save.

| Arm | Until | Clips |
|---|---|---|
| A-all | 05:15 | all but dance_steps |
| B-easy | 07:30 | walk, side_left, side_right, stance, teacher_walk (no basketball, jabs, dance_steps) |

B tests whether PPO learns when the data is concentrated on the clips the
zero tracker can survive.

## Decision metric (training rollouts, per sample)

- Equal-weight mean over clips of the lost-or-fell fraction, last 50
  iterations, at least 0.06 below the same arm's iterations 9–40 (the
  critic-only warm-up, before the actor moves).
- No clip worse by more than 0.05; training teacher walk at most 0.12 over
  its last 300 episodes.
- Mechanism: `actor_steps` per iteration, `reverted`, and whether the
  reference weights grow.
- Adoption of a save still needs the bar of `docs/gpu-night-plan-20261114.md`.

## Launch

```
systemd-run --user --collect --unit hf-night-20261116 -p RuntimeMaxSec=28800 \
  -p Environment=PATH=... -p Environment=LD_LIBRARY_PATH=/usr/lib/wsl/lib \
  env ORCH_ARGS='--ref-lr-scale 100 --ref-lr-floor 30 --minibatch 512 --save-minutes 10 \
  --guard-episodes 300 --rollback-rate 0.115 --rollback-ref-divisor 1' \
  scripts/night_arms.sh <night> 'A-all|05:15|<flags>' 'B-easy|07:30|<flags> --exclude-clips ...'
```

## Night log
- **03:11–04:41, arm A-all** (the plan above, σ 0.05): 147 iterations, no
  trip, no rollback.
  - Equal-weight lost-or-fell per clip: 0.684 over iterations 9–40, 0.678
    over the last 50. Every clip unchanged (basketball 0.76, jab_left 0.78,
    jab_right 0.59, side_left 0.52, side_right 0.66, stance 0.62, walk 0.82;
    teacher walk 3–4 %). The bar was a fall of 0.06.
  - Accepted actor steps: 2.6–2.9 per iteration out of 4; 36 steps were
    undone for overshooting KL; the rate multiplier stayed between 0.27 and
    0.76. The reference weights grew to 0.0008.
  - Reading: at σ = 0.05 across 138 groups, a KL of 0.02 allows the mean
    output to move only about 0.001 (rms) per update, so the trust region
    caps learning whatever the optimiser does. The unit was stopped early.
- **04:41, relaunch** (`hf-night-20261116b`, same folder): arms B-sigma
  (until 06:10, σ 0.135 i.e. `--log-std -2`, everything else as A) and
  C-sigma-easy (until 07:30, as B on walk, side steps and stance only). The
  teacher walk's tripwire and the adaptive KL region protect the walk;
  9 November's σ = 0.08 run lacked both.
- **04:47–06:09, arm B-sigma** (σ = 0.135, all clips except dance_steps):
  193 iterations, no trip, no rollback. The GPU smoke stage passed in 374 s.
- **06:14–07:29, arm C-sigma-easy** (as B on walk, side_left, side_right,
  stance, teacher_walk): 137 iterations, no trip, no rollback. Smoke 282 s.
  The unit released the GPU at 07:45 (checked at 07:53: 0 MiB, nothing
  queued).
- The 07:53 evaluation of B's last save (193) ran by day on the CPU; it had
  not been evaluated during the night (the orchestrator did not wait for it,
  by design).

## Night results

### Training rollouts: the decision metric

Equal-weight mean over the clips (teacher walk excluded) of the
lost-or-fell fraction, last 50 iterations against iterations 9–40 (the
critic-only warm-up and the first actor steps). The bar was a fall of 0.06.

| Arm | Iterations | Early | Last 50 | Change | Reward/step early → last 50 | Reference mean \|w\| | Teacher walk, last ~300 episodes |
|---|---|---|---|---|---|---|---|
| A-all (σ 0.05) | 148 | 0.684 | 0.679 | −0.005 | 0.592 → 0.592 | 0.0008 | 3.9 % |
| B-sigma (σ 0.135) | 193 | 0.677 | 0.663 | −0.014 | 0.592 → 0.605 | 0.0026 | 1.3 % |
| C-sigma-easy (σ 0.135, 4 clips) | 137 | 0.622 | 0.605 | −0.018 | 0.589 → 0.600 | 0.0020 | 2.6 % |

**No arm reaches the −0.06 bar.** No clip got worse by more than 0.05 in any
arm. The largest per-clip changes: B basketball −0.04, jab_right −0.05; C
side_right −0.04.

Update behaviour:
- A: 2.6–2.9 accepted actor steps per iteration out of 4, 36 undone, rate
  multiplier 0.27–0.76 (mean 0.56).
- B and C: 3.9–4.0 steps per iteration, rate multiplier 1.0, 1–2 undone
  steps in the whole run, KL about 0.01 per step.

### Native evaluation

Mean fraction excludes the teacher walk. Marker error is the mean over all
starts.

| Save | Dev completed | Dev mean | Dev error | Train completed | Train mean | Teacher walk (dev, train) |
|---|---|---|---|---|---|---|
| Zero tracker | 2/13 | 0.554 | 0.2004 m | 4/25 | 0.585 | 0.039, 0.047 |
| A 23 | 2/13 | 0.554 | 0.2005 | 3/25 | 0.588 | 0.038, 0.042 |
| B 27 | 2/13 | 0.558 | 0.2010 | 4/25 | 0.588 | 0.041, 0.043 |
| B 74 | 2/13 | 0.557 | 0.2010 | 3/25 | 0.585 | 0.038, 0.038 |
| B 118 | 2/13 | 0.583 | 0.1955 | 3/25 | 0.600 | 0.037, 0.045 |
| **B 193** | **3/13** | **0.614** | **0.1985** | 3/25 | 0.611 | 0.039, 0.044 |
| C 81 | 2/13 | 0.554 | 0.2009 | 4/25 | 0.595 | 0.036, 0.039 |
| C 102 | 2/13 | 0.556 | 0.2000 | 4/25 | 0.599 | 0.035, 0.038 |
| C 137 | 2/13 | 0.567 | 0.2006 | 4/25 | 0.602 | 0.035, 0.040 |

Saves A 65 (training bank only) and C 27 and 48 (0.550 and 0.554 dev) are
not listed; all reports are under `native-eval/`. On the training bank the
zero tracker already completes 4/25, so completions there do not separate
the saves; only the mean fraction does (B 193 0.611, C 137 0.602).

**Adoption bar (`docs/gpu-night-plan-20261114.md`): no save is adopted.**
Save B 193 is the nearest:
- teacher walk held at 0.039 m (bar: at most 0.06 m): met;
- dev mean error 0.1985 m (bar: at most 0.20 m): met;
- dev mean fraction 0.614 against 0.62, and 3/13 completions against 4/13:
  **not met**.

Per development start (completed fraction, zero tracker → B 193):

| Start | Zero | B 118 | B 193 |
|---|---|---|---|
| walking_other_subject@0 | 0.346 | 0.581 | 0.507 |
| tai_chi@0 | 0.221 | 0.279 | 0.279 |
| tai_chi@0.67 | 0.571 | 0.589 | **1.000** |
| walking_other_subject@0.67 | 0.929 | 0.964 | 0.982 |
| 8 other starts | – | within ±0.02 | within ±0.02 |

- No start is worse by more than 0.02 in B 118, B 193 or C 137.
- tai_chi@0.67 is the bistable start whose flip carried the 14 November
  "gain"; it flips here too (+0.43 of B 193's +0.72 summed gain), and it is
  the third completion.
- Without it, B 193's gain is +0.29 over 11 starts, mostly
  walking_other_subject@0 (+0.16) and tai_chi@0 (+0.06), and B 118 reached
  its 0.583 without any such flip.

### Reading

- **σ was a limiting factor.** At σ 0.05 the KL region allowed 0.001 of mean
  movement per update, so A took noise-sized steps and nothing moved. At
  σ 0.135, with the same updates, the reference weights grow 3× faster,
  every actor step is accepted, and reward per step, the loss fraction and
  the development score all move the right way, slowly and monotonically
  from save 74 to save 193. Of the three changes (full-rollout update, walk
  share, σ), only σ separates A from B.
- **The effect is small.** −0.014 on the loss fraction in 193 iterations is
  a quarter of the bar. Whether it continues is untested: B ran 1 h 28 min.
- **The teacher walk is safe.** Loss 1.3–3.9 % over the last 300 episodes,
  no trip in 478 iterations, native walk 0.035–0.048 m on every save. The
  new tripwire window (300 episodes) and the lower walk share removed the
  false trips of 14 November.
- **Restricting to easy clips did not help the development bank** (C 137
  0.567 against B 193 0.614 at a similar number of iterations): its loss
  fraction fell by 0.018 on its own clips, and its development gain is
  smaller than B's. The development starts that improved are walking and
  tai_chi; C trains on a walk clip but not on tai_chi-like motions. This is
  one arm and 13 starts.
- **Flaw:** B's last save was not evaluated during the night. The wrapper
  passes `--eval-join-seconds 0` to every arm but the last, so B's
  orchestrator ended without waiting for the evaluator. The wrapper should
  evaluate the final save of every arm itself (done here by hand, on the
  CPU, at 07:53).

### Candidates for the next night

1. **Continue B** (σ 0.135, all clips): resume from the B 193 state with
   `--seed-ppo` (new `--out`) for the whole window, the first run long enough
   to see whether the −0.014 per 190 iterations continues. The reference
   rate stays ×100 (the multiplier sat at 1.0).
2. **Larger σ** (0.2–0.3), run as a second arm after a CPU check that the
   teacher walk and calm still hold at that σ on the native evaluator.
   B shows the trust region was the limit, so a wider region may give
   larger steps.
3. **Evaluate every arm's last save** (wrapper change) and a denser
   development start grid (one start flipping decides the bar).
4. The post-saturation reference pathway and the observation clamp stay
   parked: the clamp failed the disturbance gate, and the pathway is only
   worth building if σ alone stalls.
