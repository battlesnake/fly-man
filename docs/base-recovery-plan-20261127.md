# Plan, 27 Nov – 2 Dec 2026: the base controller's disturbance recovery

## Why this next

T1 is closed with L 1774 (`claude-results-20261109.md` §24). The review matrix shows where the real gap is: graph-bal2x falls
in wind 31, lateral 39, back 58 and mixed 100 of 100 cases, and the trackers only match it (lateral 24–27). Scouting of 27 Nov (read-only, three scouts, each
re-checked by a skeptic) found:

- **The labeller is the ceiling.** graph-bal2x equals its balance teacher (n20: wind 14, lateral 15, back 7, mixed 0 of 20 survive). The teacher's foot-placement offset is
  saturated; strong shoves need a different mechanism (extra, crossover or side steps; trunk and arm momentum).
- **A bug in the teacher sweep.** `scripts/balance_teacher_sweep.py` treats chart axis 0 as forward, but in the teacher's chart axis 0 is lateral and axis 2 is forward
  (`free_teacher.py:67`, `free_root.py:6`, `resync_teacher.py:17`). The step-timing and rhythm adaptation therefore ran on lateral velocity, and the "+0.5 → 0/0/0" negative result
  (§8) is confounded. The DAgger labels (gains 0.6:0.6) are not affected. Rerunning the timing and rhythm sweep on forward velocity is the cheapest untested idea.
- **PPO from graph-bal2x has failed before** (§4, §11, §13: three 6 h runs, 13.8 M steps, net worse on wind and back; tracker back-push training did not help either).
  `scripts/gpu_ppo.py` (the base GPU trainer) has never had a main run and lacks the T1 machinery that made PPO learn (σ 0.35, full-batch KL-region update, tripwire, STOP file).
  At 330–430 decisions/s a night gives only 3.6–4.6 M steps, less than one failed CPU run, so a single night cannot settle PPO; it needs the T1 machinery ported and a throughput check first.
- **The evaluation is partly spent.** Held-out 400 has been looked at by about five adoption decisions. Mixed at 30 s does not discriminate (every policy 100/100). Wind needs the full 30 s horizon
  (M 1759 regressed 31 → 56 only there). Thread count alone flips 4 of 50 outcomes: differences of a few cases are noise.

## Tracks

**A. Labeller (CPU first).** (1) Fix the axis labelling in the sweep; rerun timing and rhythm adaptation on forward velocity, n ≥ 30 per cell on training mirrors. (2) If a variant beats the
current teacher's ceiling by ≥ 15 points at n ≥ 30 (gate L), run DAgger round r5 with it (CPU, ~25 min wall) and refit the student by BC on the GPU (4–5 min per fit: this is where the short
daytime GPU slots fit). (3) If nothing passes gate L, a non-tracking stepping expert (side and crossover steps) is a build, not a sweep; decide after the sweep.

**B. PPO on the base policy (GPU nights).** Port the T1 machinery into the base trainer, sampler = review rules (calm, wind, lateral, back; mixed at low weight), reward v1 unchanged,
σ 0.35, tripwire on calm and wind at 30 s, orchestrator rollback working. Smoke on CPU, review by two independent reviewers; first night only if throughput ≥ 600 decisions/s, otherwise it waits.

**C. Evaluation.** A new matrix v2 (same recipe as v1, new rng and start indices on sources 40–49, declared before any run with a trained policy). Its selection part (pair % 10 < 2) is the screen
for candidates; its held-out part stays unopened until finalists, one look each, with a look counter in `progress.md`. Report also falls by impulse bin and, for mixed, first-pulse survival censored at the
second pulse's onset. graph-bal2x is the paired baseline on v2 (`eval_review_tracker --tracker zero --init artifacts/claude/bc/graph-bal2x/checkpoint.pt`, bit-exact on v1).

## Gates and stop rules

Gate L (labeller): beats the teacher's ceiling by ≥ 15 points at n ≥ 30 on training mirrors. Gate S (screen on v2 selection, paired against graph-bal2x): calm 0 falls, wind not worse by more than
10 per 100 at 30 s, and back or lateral falls lower by more than the noise floor (≥ 8 per 100). Gate A (adoption): held-out back gain with wind, lateral and calm inside the allowance. Any calm fall rejects.
Two nights of a mechanism without a screen gain: drop it. Three candidates failing S on one mechanism: re-plan. The tracker L 1774 stays frozen; a new base means rechecking or retraining the reference layer on it.

## GPU use

Nights 01:00–07:45 as before. Daytime: staged trial (`AGENTS.md`); stage 1 done 10:22–10:33 on 27 Nov (no driver stall above 1.6 s in the probe; user feedback on the desktop pending). Daytime jobs are short BC fits
and smoke runs; no daytime GPU just to use it. Any reported stutter ends the trial.

## Results of the three tracks (27 November 2026, evening)

Built by three builders in parallel, each reviewed by two independent reviewers and fixed (commit b1e8ed4; 45 unit tests). Run folders in `~/tmp/human-fly/claude/day-20261127/{trackA,trackB,trackC}`.

**Track A (labeller).** The axis bug is confirmed (chart axis 0 lateral, axis 2 forward; the old sweep put the forward gain and the timing and rhythm terms on the lateral axis). `balance_teacher_sweep.py` now uses the right axes;
`--legacy-axes` reproduces the old behaviour bit for bit (the old rhythm "+0.5 → 0/0/0" cell: 30 of 30 cases identical), and the fixed code is bit-identical to the old code where the axes agree (negative control detects the old double-rounding bug).
DAgger labels (gains 0.6:0.6, k_time 0) are unaffected. Earlier asymmetric-gain, timing and rhythm cells (§7, §8, sweep 3) were run on the wrong axis. The `extra` offset in `offset_search.py` is in chart order (lateral, forward), not (forward, lateral).
Sweep on forward velocity, offset 0.6:0.6 as base, n = 30 per condition (training mirrors of sources 10–12), survivors of 30, wind / lateral / back (mixed 0 everywhere):
control 26/20/16; k_time 0.025 26/22/19; **0.05 24/21/21**; 0.08 19/24/22; 0.15 0/3/1. Rhythm (k_rate) hurts wind in every cell (0.1: 17/21/19; 0.25: 6/9/11). Best cell 0.05:0 gains +16.7 points on back only
(6 gained, 1 lost, exact p ≈ 0.125), nothing on wind or lateral; it is the best of 11 cells on three source clusters, so it is not a gate-L pass until confirmed. Confirmation on fresh mirror pairs 30–69 (control against 0.05:0) was launched 27 Nov 19:25
(`hf-trackA-confirm`, `--pair-start 30`). The reference forward velocity is a one-tick difference with dips at two phases of the cycle; it may depress the k_time cells, and fixing it would change the labeller (undecided).

**Track C (matrix v2).** `artifacts/verification/common-native-review-v2-20261127/{cases.json,README.json}` (sha256 of cases `c9d91ef77832c2832fdc4357663ce42567ec51de398378309f7b1131d5ab316e`, force-added to git). New rng seeds (61127200 starts, 61127300 + 1000·condition + case for pulses);
v2 shares no start index with v1, but some starts are near neighbours (9 within one frame, 40 within five frames, about chance level); pulse and wind seeds are all fresh. Describe v2 as "no shared start index", not independent starts.
graph-bal2x on the v2 selection split (falls of 20): calm 0, wind 8, lateral 5, back 8, mixed 20. Noise floor: threads 4 against threads 1 flips 4 of 40 back and lateral outcomes (95% interval 4–23 per 100; one replicate); a 2-in-20 difference is inside the noise.
Impulse bins (v1 full run): back falls 0/11, 4/21, 18/29, 17/20, 19/19; lateral 0/11, 0/28, 14/31, 13/18, 12/12; in mixed 85 of 100 cases fall before the second pulse. `scripts/review_extra_metrics.py` reports these (bins on the nominal impulse).
`eval_review_tracker` now refuses the v2 held-out cases unless `--open-heldout` is given; compare a v2 run only against the v2 baseline (`trackC/graph-bal2x-v2-selection/report.json`). Held-out looks so far: 0.

**Track B (base PPO trainer).** `scripts/gpu_ppo.py` now carries the T1 update machinery, a review-rule push sampler (`scripts/review_sampler.py`, training sources 10–39), a calm/wind tripwire, rollback, STOP and `--restart`; the orchestrator has T2 branches (`--ppo-extra`) with a per-save native check.
Reviewers found a start-up bias in the tripwire (old rule tripped 5–6 of 8 simulated runs at true rates below the limit), a throughput gate that failed open, and a per-save check that spent the v2 selection split: all fixed (z-score trip rule, arming warm-up, v1 calm and wind as the guard set). CPU smoke only; T1 is unchanged (9 of 9 equivalence cases).
Untested on GPU: throughput (needs ≥ 600 decisions/s collection), memory under the 2 GB torch cap, real stochastic calm and wind rates at σ 0.35 (the limits could trip at every start). First night: `docs/gpu-night-plan-20261128.md`.

### Gate L: confirmation on fresh pairs (27 Nov, 21:17)

Control (0.6:0.6:0:0) against k_time 0.05 (0.6:0.6:0.05:0), pairs 30–69 (sources 43–49 mirrored to 13–19, 40 per condition, 30 s, same simulator as the screen sweep; run `trackA/confirm`, 240 rows). Survivors of 40, paired:

| Condition | control | k_time 0.05 | points | gained / lost | exact two-sided p |
|---|---|---|---|---|---|
| back | 15 | 28 | **+32.5** | 13 / 0 | 0.0002 |
| wind | 39 | 36 | −7.5 | 1 / 4 | 0.38 |
| lateral | 25 | 27 | +5.0 | 4 / 2 | 0.69 |

**Gate L passes**: back gain ≥ 15 points at n ≥ 30 (here 32.5, no case lost) with wind inside the 10-point allowance (−7.5, not significant; the control survives 39 of 40 here, so this wind sample is easy and the wind cost needs watching on the real matrix).
Caveat: pairs 30–99 reuse the disturbance schedules of v1 held-out cases, so these are training mirrors for the labeller decision only; judge any student built from them on v2.
The reference-velocity seam dips and `dagger_collect.py`'s three-gain padding are the next things to check before DAgger r5 with k_time 0.05.

### DAgger r5 collected (27 Nov, 22:07)

`dagger/bal-r5`: 600 episodes (first seed 2400), graph-bal2x student acting in 70%, labeller 0.6:0.6:0.05 (k_time 0.05 on forward velocity, offset gains on the corrected axes), difficulty 1.0, OU noise 0.05, horizon 750;
320,080 kept rows, 45 min wall (5 workers, peak 8 GB against an 8 GB pin: pin 10G next time). Ends: student 203 falls / 227 horizon, teacher 67 falls / 103 horizon (r4: student 169 / 236, teacher 84 / 111; different seeds, so only indicative).
**Refit recipe (GPU, about 23 min as for graph-bal2x; not yet run):** `scripts.train_bc --kind graph --init artifacts/claude/bc/graph-bal2x/checkpoint.pt --extra dagger/bal-r5 --extra-fraction 0.8 --updates 4000 --batch 4096 --lr 5e-5 --lr-final 1e-5 --out artifacts/claude/bc/graph-bal3`
(same settings as graph-bal2x, which used r1 + r2 at 80%). Then the zero-tracker evaluation on the v2 selection split against graph-bal2x (Gate S). The GPU is taken tonight by the base-PPO unit and daytime GPU is held, so the refit waits for a free slot.
