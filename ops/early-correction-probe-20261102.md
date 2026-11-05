# Early teacher correction on fly-reached disturbed states

Status at 01:21: **all 48 trials completed**. Nine useful correction episodes
qualified across three starts; all sustained lateral cases failed. No learned
fly improvement is implied. See progress and `artifacts/fullbody/early-correction-20261102/`.
The next separate fit is declared in `early-correction-learning-20261102.md`.
This diagnostic does not alter the rejected balance-input PPO decision.

Execution note, 01:09: the first attempt stopped at a path-type error in its hash
check before creating an output directory or collecting episodes. The call is
repaired. The retry first verifies the zero-converted parent against cached calm
105 and tiny-sequence 104 recordings, because the small PPO action changes had
large physical consequences. This is a separate baseline-identity audit on already
opened development data, not fitting or new final-test use. Its output is under
`artifacts/verification/cached-zero-actor-20261102/`. The collection uses 20
reference cycles, matching these checks and exceeding its 16-second horizon.

The earlier 250k instability-triggered takeovers rescued only one of 24 trials.
The retained 300k controller reaches different states. Test whether an earlier
training-only teacher takeover can produce sustained recovery from its actual
perturbed states. This addresses state-distribution mismatch, the motivation for
querying experts on learner-visited states in
[DAgger (Ross, Gordon and Bagnell)](https://proceedings.mlr.press/v15/ross11a.html).
Our successful-takeover filtering is a project heuristic, not the paper's original
algorithm or a guarantee that imitation will improve recovery. The teacher itself
often fails strong impulses, so qualification is necessary.

Use the verified zero-converted 300k initializer so the recorded states include
the 35 balance features. Do not use the new PPO candidate. Training starts 640–643,
four fixed scenarios: right-arm lateral and upper-back forward pushes, each with
a 100 N × 0.1 s jab or a 20 N × 0.5 s shove (10 N·s nominal impulse). Pulse onset
is 1.4 s. Compare pure fly with teacher takeover at 1.44 s and 1.60 s: respectively
40 and 200 ms after onset. This yields 48 bounded episodes, each at most 16 s plus
the existing full-fall tail when a fall occurs before the horizon. The known pulse
timing schedules a training-data intervention only; no fly observation contains
it and no evaluation uses teacher actions.

Save every episode and teacher action query, including failures. Verify native
state and action prefixes through takeover exactly match the pure-fly recording.
Record delivered forces/impulses and both legacy/aligned final stability. A useful
correction example must have a takeover, complete 16 s without fall/invalid state,
and at least two continuous stable seconds at the end under both measurements;
the matched fly baseline must fail those criteria. Retain the actual teacher labels
and selection mask with provenance. For a possible later supervised experiment,
identify the interval from 0.1 s before onset to 2 s after takeover as the correction
window, preserving the full successful recording separately. Do not train or
promote anything merely because a teacher takeover succeeds.

Run CPU-only under AIRA with a 4 GiB host cap and a 1,400 s worker budget / 1,500 s
supervisor / 1,560 s outer bound, also respecting the overnight cutoff. Expected
cost is roughly 8–15 minutes from recent recorded-episode throughput; measure it.
If fewer than four useful examples across at least two starts qualify, stop this
data-learning branch and inspect failures. If sufficient examples qualify, declare
a separate fitting endpoint, preservation and physical gates before learning.
