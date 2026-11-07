# Saved task-training exposure audit

Declared 7 November before execution. Read only the completed, verified first
two CPU segments of `artifacts/task-learning/native-sac-20261107`: 6,823 learning
transitions, 143 completed episodes, and the live prefix of episode 143. This is
a fixed data-accounting prefix, not an intermediate actor evaluation or selection.
Do not read the active third segment, learner tensors, replay arrays, validation
cases or old demonstration bank. No new physics, inference, optimizer or labels.

Verify the two normal-exit receipts, result chain, immutable method/source hashes
and transition-file hashes. Join continuation shards by episode identity and
consecutive ticks; episode 72 spans the two segments and must count only once.
Keep the unfinished episode explicitly censored. Reconcile all learning rows,
completed episodes, fall tails and physical decisions against the saved counters.

Report collected rows and episode counts for all six command/pulse strata, actual
applied-force exposure and delivered impulse before the physical terminal, and
rows before/during/after the scheduled pulse. The native source holds its recorded
force over each 20 ms control interval. A complete 20 N / 100 ms pulse is five
recorded force-bearing learning rows and 2 N s; partial delivery and no delivery
must remain distinct. Excluded post-fall recordings are physical cost, never
learning exposure. A live prefix with no force is not a pre-pulse failure.

Episode balance is not time/row balance; collected rows are not measured replay
minibatch exposure, independent states or demonstrated recovery. These observations
cannot identify a reward, exploration or architecture bottleneck. Keep the fixed
100k / 99,488 endpoint and all active learner/native sources unchanged.

Run `scripts.audit_task_training_exposure` once under CPU768MiB, one BLAS thread,
CUDA hidden, 120 worker / 150 AIRA / 600 total seconds including admission. Use
scratch `/home/mark/tmp/human-fly/task-training-exposure-20261107`. Output
`artifacts/verification/task-training-exposure-20261107`; refuse existing output,
preserve failures and inspect `exposure.png` before recording completion. No
production GPU admission or checkpoint choice follows. Retained pins/finals stay
unchanged. Check both owned AIRA sections and current pause/hold before launch.
