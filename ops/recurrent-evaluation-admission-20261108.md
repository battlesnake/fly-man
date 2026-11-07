# Recurrent endpoint evaluation: remaining admission work

Static source review on 8 November while production segment9 awaits memory
admission. This records what the prepared path does and what remains unmeasured.
It changes no learner, checkpoint, recorder, physical case, metric or test result.

The prepared entry is `scripts.review_recurrent_mobility`, routing the unchanged
600-case reviewer to the recurrent production root and complete-endpoint loader.
Its required native qualification directory is
`artifacts/verification/recurrent-mobility-evaluation-20261107`, currently absent.
The two already-passed routing tests cover restoration of the routing context and
refusal at that missing gate before loading weights or constructing a world.
They were inspected, not rerun.

## What the source establishes

| Boundary | Current implementation | Practical consequence |
| --- | --- | --- |
| Endpoint admission | `load_complete_actor` requires verified production completion at131072 transitions,8192 updates,512 rollouts and no partial rows/cursor; checkpoint artifacts and fixed buffers are checked. | An intermediate, engineering or failed actor cannot enter through this loader. |
| Evaluation action | `RecurrentMeanActor.step` uses the recurrent model's deterministic tanh mean and existing700-muscle group mapping. | The stochastic training-action qualification does not qualify this route. |
| Case state | `record_case` starts a local hidden state at `None` for each case, then passes every returned hidden state into the next call. | New cases start from zero neural activity; command switches do not reset memory. Final training hidden state is not imported. |
| Command timing | `MobilityReviewWorld` supplies the interval-start command, records it after successful integration, and advances the program for the next decision. | A new parity check must compare the command actually seen by the actor, not just the planned schedule. |
| Review continuation | The unchanged reviewer verifies/skips completed shards and refuses partial or changed shards before constructing a world. | Review jobs continue at case boundaries; they do not restore or replay a half-finished physical case. |
| Fall recording | The review recorder keeps calling the actor through the full fall tail. Training tails hold the last action and are excluded from learning. | Preserve this declared difference. Endpoint success/time-to-fall metrics stop at the adverse outcome; later motion is not recovery evidence. |

These are source-level findings, not a new native parity result. The existing
32-decision recurrent native qualification checks stochastic training actions,
commands and exact neural/native/RNG checkpoint restoration. The older dynamic
review qualification uses the superseded shallow actor. Neither is a substitute
for the missing recurrent deterministic evaluation qualification.

## Work to perform after the fixed endpoint

Implement and declare one bounded fitting-only check of the prepared deterministic
adapter against direct recurrent mean-action execution. Use the existing fitting
fixture, a fixed discarded engineering initializer and command switches; do not
choose among actors or use a partial production checkpoint. Record exact raw
commands, incoming/outgoing neural state, expanded muscle actions, native qpos and
final integration state, applied forces and solver loads with their2ms lag.
Reset hidden state only at the beginning of each matched route and explicitly
verify that it carries across command changes. Charge both routes and any full
fall tail to the declared physical cap. Preserve partial costs and refuse an
automatic replay or alternate seed on failure.

Reuse the completed core, interface, routing, matrix, statistics and viewer
evidence by hash. Do not rerun their physics or tests as a new qualification
suite. The new native report must bind the recurrent adapter and qualified
recorder sources, unchanged pins and the existing case-matrix hash. Only an
actual normal bounded AIRA/worker exit with verified report/source identities
can satisfy the missing gate. No new gate receipt is written by this review.

After both fixed production completion and that native pass, use the existing
600-case matrix and reporting unchanged: six100-case families,10 source families,
actual motion/contact/momentum, full falls, invalids and source-cluster uncertainty.
Do not infer skill, stability or recovery from training reward or implementation
parity. Source hashes and the reused evidence identities for this static review
are saved in
`artifacts/verification/recurrent-evaluation-static-review-20261108/report.json`.
