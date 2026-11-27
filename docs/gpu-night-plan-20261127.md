# GPU night plan: 27 November 2026, 01:00–07:30 Europe/Tallinn

## Question

Night 26 Nov showed that training under the velocity gate (arm L) and with 25% back pushes (arm M) leaves the gated
dense dev score flat at 0.80–0.82 (K 1581 gated 0.814, L 1774 0.822, M 1759 0.799; ungated K plateau 0.84) and the
disturbance matrix level with graph-bal2x or better. The exploration noise has been σ 0.35 since 20 Nov (the largest
value that keeps the teacher walk), and σ is effectively fixed (`log_std` moves about 1e-3 per run). The native
evaluations are noise-free. Does a lower training σ from the same converged policy raise the gated motion score
(less noise in the returns, a policy that is polished for the deterministic evaluation), or does the exploration it
loses stop the improvement?

## Arms (sequential; both seeded from L 1774, `night-20261126/L/main-t1/ppo-01774.pt`: policy, critic, Adam; gate stored)

| Arm | Until | Flags | σ |
|---|---|---|---|
| P | 04:15 | `--full-batch-update --walk-start-share 0.035 --vel-gate 0.6,1.0,100 --resume-log-std -1.386` | 0.25 |
| Q | 07:30 | same, `--resume-log-std -1.897` | 0.15 |

Everything else as 26 Nov (lr 1e-6, reference layer ×100, tripwire 300 episodes at 0.35, rollback target 0.30,
`--eval-starts 6`). The control is arm L itself (σ 0.35, same seed, 193 iterations: 0.802–0.823 dense, flat). No code change:
`--resume-log-std` already exists. Matched-iteration comparison against L at the same iteration count after the seed.

## Decision metrics

Gated dense dev at matched iteration against L (0.822 at 1774; saves 1596–1774 spanned 0.802–0.823, neighbour noise about
±0.015), the old-grid bar, teacher walk, tripwire trips and rollbacks. A σ arm counts as better only if its dense dev
is above 0.84 (the ungated plateau) at its last saves, or clearly above L's band over several saves. On CPU afterwards:
back-push checks (first 20, held-out 40) for each last save, and the paired matrix for the better arm.

## Launch

Unit `hf-night-20261127`, 27 Nov 00:45 (waits until 01:00), `RuntimeMaxSec` 25200 (ends 07:45 at the latest).
Checks 01:23, 04:27, wrap-up 07:52. CPU work in parallel: the review matrix's own source states and the deployment path of
the gate (see `claude-results` §24 when done).

## Review matrix with the real source states (CPU, 27 Nov 02:50–04:15)

`scripts/eval_review_tracker.py` (new; committed ffdd83f) evaluates a tracker save on the 500-case common native review
matrix exactly as `scripts/eval_student.py` evaluates graph-bal2x: the case's own source state (seed, index, full MuJoCo
integration state), the teacher-walk clip frame `source_index + round(initial_reference/0.02)` as reference start, the
save's own velocity gate, 30 s horizon plus the 75-tick fall tail, the review's fall criterion. A longer evaluation-only
bank (`clip-bank/walk35.npz`, 2048 teacher-walk frames) covers the horizon. Parity: the zero tracker reproduces
`artifacts/claude/eval/graph-bal2x-full` bit for bit (actions, qpos, outcomes; 50 cases across all conditions). Two
independent reviews found no correctness defect; the fixes were bookkeeping (output-folder lock, per-case engineering flag,
warning for an ungated run, obs_clamp refusal). Measured noise floor: 1 against 4 torch threads on gated K 1581 changes
survival in 4 of 50 cases (and fall time in 17), so differences of a few cases are rounding noise.

Physical falls of 100 cases per condition (30 s), same cases and pulses as graph-bal2x-full:

| Condition | graph-bal2x | K 1581 + gate B | L 1774 (own gate) |
|---|---|---|---|
| calm | 0 | 0 | 0 |
| wind | 31 | 27 | 33 |
| lateral | 39 | 27 | 26 |
| back | 58 | 62 | 61 |
| mixed | 100 | 100 | 100 |

Back, first 20 (selection pairs 0–1): 10 / 14 / 12; held-out 80 (pair%10 ≥ 2): 48 / 48 / 49. Mixed: every policy falls in
all 100 cases; the trackers last 0.26 s (L) and 0.46 s (K) longer on average. Wall about 80 min per run (2 workers, loaded box).

Reading: on the real review matrix, both K 1581 + gate and L 1774 are level with graph-bal2x on calm and back (back +3 and +4
falls of 100, allowance 10; noise floor a few cases), level on wind (−4, +2), and far better on lateral (26–27 against 39).
This agrees with the walk-proxy matrix (calm 0, wind 5–7 of 40, lateral 27–28 of 100, back 57–62 of 100), so the proxy was
a fair stand-in. Mixed is not discriminating (100/100 for all).

## Night log

- 00:45 unit `hf-night-20261127` started; smoke passed 01:07 (465 s, queued behind other sessions); arm P ran 01:07–04:14
  (iterations 1775 → 1986, 212): no rollback, no rejected step, no restart, guard rate peak 0.053, σ 0.2501, KL 0.007–0.009,
  marker error 0.130. Arm Q started 04:22 (7 min queue wait), ran to 07:34 (1775 → 2000, 226): no rollback or restart, guard
  rate peak 0.033, σ 0.150, KL up to 0.012 and **55 rejected actor steps, `lr_mult` down to 0.5** (the KL region binds at σ 0.15).
  Unit ended 07:34, GPU idle (65 MiB, 0%) at the 07:52 wrap-up. All saves of both arms were evaluated by the night evaluator.

## Night results

Gated dense dev (24 non-walk starts; zero tracker 0.633, K 1581 gated 0.814, L 1774 0.822, M 1635 0.835; neighbour noise ±0.015),
old grid, teacher walk (m):

| Arm (σ) | Dense range over the run | Last save: dense / old / completions /13 / error / teacher walk |
|---|---|---|
| L (0.35, control) | 0.802–0.823 | 1774: 0.822 / 0.792 / 6 / 0.166 / 0.035 |
| P (0.25) | 0.797–0.819 (mean 0.806) | 1986: 0.803 / 0.782 / 7 / 0.164 / 0.036 |
| Q (0.15) | 0.797–0.820 (mean 0.809) | 2000: 0.810 / 0.786 / 7 / 0.165 / 0.037 |

Train split of the last saves (6 starts per clip): P 1986 walk 0.829, stance 0.993, basketball 1.0; Q 2000 walk 0.832, stance
0.972, basketball 1.0 (L 1774: walk 0.789, stance 0.948). The training clips fit a little better at a lower σ; the dev clips do not.

**Answer: lower σ did not raise the gated dense dev score.** Both σ arms are flat inside L's band; the teacher walk held at
every save; the old-grid bar is met throughout.

Walk-proxy matrix, physical falls (graph-bal2x / K 1581 gated / L 1774 / M 1759 / Q 2000): calm 0/0/0/0/0 of 40; wind 5/6/5/7/6 of 40;
lateral 44/27/27/28/27 of 100; back 62/59/62/57/61 of 100; back first 20: 12/11/14/11/11, held-out 40: 27/24/25/25/27.
P 1986 back: 10/20 and 22/40 falls.

**Review matrix with real source states** (100 cases per condition, 30 s; physical falls; paired with `graph-bal2x-full`):

| Condition | graph-bal2x | K 1581 + gate | L 1774 | M 1759 | Q 2000 |
|---|---|---|---|---|---|
| calm | 0 | 0 | 0 | 0 | 0 |
| wind | 31 | 27 | 33 | **56** | **42** |
| lateral | 39 | 27 | 26 | 24 | 25 |
| back | 58 | 62 | 61 | 58 | 52 |
| mixed | 100 | 100 | 100 | 100 | 100 |

- **The walk proxy missed a wind regression.** M 1759 falls in 56 of 100 wind cases against 31 (proxy: 7 against 5 of 40);
  the proxy's 11 s horizon sees only the first 10 s of the wind. Q 2000 is +11 (42), at the edge of the allowance (10)
  with a survival-flip balance against it (+14 / −25); M is clearly out. K 1581 + gate (−4) and L 1774 (+2) pass.
- Back is level or better for all (L +3, K +4, M 0, Q −6 against an allowance of 10). Lateral is far better for all (24–27 against 39).
- The wind falls of M and Q rise with more training steps from K (K 1581: 27, L 1774: 33, Q 2000: 42, M 1759: 56): the gated
  policies lose wind robustness slowly, and the wind check has to be part of every adoption test at the full 30 s horizon.
- Mixed (100/100 for every policy) does not discriminate.

**Adoption.** Candidates that meet every criterion on the real review matrix with real source states: **K 1581 + gate B**
(dense gated 0.814; wind 27, lateral 27, back 62) and **L 1774** (gate stored in the save; dense 0.822; wind 33, lateral 26,
back 61). L 1774 is the preferred one: highest gated dense score, gate in its save. M 1759 fails (wind). Q 2000 is borderline on wind.
Not yet done: nothing else consumes a tracker save besides `eval_tracker` / `gpu_tracker` / `eval_review_tracker` (all apply the
save's gate; scouting of 27 Nov), so deployment needs a consumer first; the gate-selection cases overlap the review's held-out
pulse schedules for lateral, back and mixed pairs 0–59 of `eval_tracker` runs (the review-matrix runs above use all 500 cases
and are not affected by that).
