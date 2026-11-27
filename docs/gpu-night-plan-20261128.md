# GPU night plan: 28 November 2026, 01:00–07:30 Europe/Tallinn (track B, first base-policy PPO night)

## Question

Does PPO on the graph-bal2x base policy, with the T1 update machinery (σ 0.35, full-batch KL-region update, anchor, tripwire,
STOP file, rollback) and a review-rule push sampler, learn anything on calm, wind, lateral and back pushes without losing calm
or wind? Earlier base PPO runs (§4, §11, §13: three 6 h CPU runs, 13.8 M steps) ended net worse. `scripts/gpu_ppo.py` had never had
a main run. A night at 330–430 decisions/s gives 3.6–4.6 M steps, so this night is a feasibility and stability test, not an adoption test.

## Arm

| Arm | Until | Flags |
|---|---|---|
| base1 | 07:30 | `--gamma 0.995 --mix calm:0.2,wind:0.3,lateral:0.25,back:0.2,mixed:0.05` (512 worlds, minibatch 512, lr 1e-6, σ 0.35, full batch, 64 templates, training sources 10–39) |

Launched 27 Nov 19:10 as `hf-night-20261128` (`RuntimeMaxSec=46800`, which ends 08:10; the orchestrator waits until 01:00):
`TIER=T2 ORCH_ARGS="--eval-workers 4" scripts/night_arms.sh ~/tmp/human-fly/claude/night-20261128 'base1|07:30|…'`.
Environment passed with `-p Environment=…`; a value with a space needs the inner quotes (`-p 'Environment="ORCH_ARGS=--eval-workers 4"'`).

## Guards

- Smoke stage: the main run is blocked if collection throughput is below 600 decisions/s **or unmeasured**.
- Tripwire on calm and wind fell rate (limits 0.15 / 0.6, trip at `--guard-z 2.5` binomial standard deviations over a full window; first 47 iterations after a (re)start not counted); rollback to the last good save, STOP after repeated trips.
- Per-save native check on the v1 review matrix, calm and wind only (100 cases each, sources 40–49, about 26 min per check at 4 workers). The v1 matrix is spent as a selection set, so it is the guard here and
  the v2 matrix stays unread during the night. Calm must stay 0 falls; wind allowance 10 per 100 against the zero-tracker baseline computed at night start.
- The 11 s walk proxy is not used.

## Open decisions taken for tonight

γ 0.995 (the plan's option); throughput gate on collection rate; tripwire defaults. Revisit after the night.
