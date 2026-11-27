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
