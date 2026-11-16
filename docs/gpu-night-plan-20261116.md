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
