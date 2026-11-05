# First-correction weighting — declared 5 November, 01:57 Tallinn

This is a fresh, bounded supervised pretraining experiment, not a continuation
of the rejected 770ec476… endpoint. The frozen training-label audit is complete
at `artifacts/verification/feedback-fit-error-20261105/report.json`: action MSE
is .006281 on 4,800 ordinary teacher rows versus .063879 on the 51 first takeover
rows. Excitation MSE is .002308 versus .023180. The old second-stage sampler gives
these first corrections only .667% of draws. This supports testing their weight;
it does not establish the cause of physical failure or guarantee recovery.

## Fixed method and provenance

- Fresh initializer `artifacts/verification/free-mocap-data-20261104/initializer.pt`,
  SHA 7d09e39d4ccd568f295bfa7b6fd28e4f25722e16cba5df48882fc1b82250365d.
- Reuse the completed 4,800-row teacher bank and 3,825-row admitted correction
  bank under `artifacts/repertoire/feedback-distillation-20261105`. No new native
  dynamics, teacher queries, DAgger round or failed/intermediate actor reuse.
- Exactly 4,096 updates. First 2,048: original teacher batch of 128, unchanged.
  Last 2,048: 64 original rows, 32 first takeover rows, 32 later teacher rows.
  The 51 first rows are row zero in each qualified 75-step branch; the remaining
  3,774 rows are the teacher's subsequent trajectory. First corrections receive
  25% of the second-stage draws. Sampling is with replacement and seeded.
- Same Adam 3e-5, gradient clipping at 1, equal leg/upper-body action plus
  excitation loss, encoder/decoder learning and fixed fly graph. Same 2,304
  physical-state/skill/velocity/rate inputs; no actor clock, phase or reference.
  No pose writes, root assistance or direct motor bypass.
- Recompute the first 2,048 updates from fresh weights; do not load the old
  collection-only intermediate. All teaching remains pretraining. Later task-only
  learning must remove teacher/reference losses.

Code: `human_fly/weighted_feedback.py`, `scripts/train_weighted_feedback.py`,
`scripts/review_weighted_feedback.py`. Algorithm `free-body-correction-weighted-v1`.
Production root `artifacts/repertoire/correction-weighted-fit-20261105`.

## Qualification and endpoint review

Reuse the completed native/reset/graph/observation and base optimizer qualification;
do not repeat those physical tests. `scripts.qualify_weighted_feedback` checks one
unchanged first-phase update, correct mixed sampling, frozen graph and actual
8-to-16 mixed-update optimizer/RNG restoration. Counter placement at 2,048 is
synthetic and explicitly engineering only. Total 26 discarded engineering updates,
zero physics; all resulting weights are excluded from production. Seal new source
hashes, old qualification, correction report and baseline before the fresh launch.

Only the complete 4,096-update endpoint receives physical review. Ordinary bounded
deadlines may resume this same method with exact optimizer/RNG/counters. Failed
actors cannot resume; no intermediate selection. `scripts.review_weighted_feedback`
must verify source hashes, endpoint/version and production provenance before use.
Use the same eight development starts (training-excluded seeds 40–47, index 100),
six-second native trials and full falls. Admission requires at least 6/8 calm
passes, no regression against the fresh baseline and zero numerical invalids.
Only then open eight mild-pulse trials. Preserve all traces and inspect selected
falls. No new final-test starts or retained-pin changes. Passing this screen is
not robust walking, large-impulse recovery, transitions or the requested repertoire.

## Resources and completion

CPU-only, one thread, 2 GiB AIRA cap/reservation. Estimated fit 8–10 minutes based
on the prior 496.5 learner seconds; estimate only until measured. Learner/runtime/
outer/AIRA bounds 1500/1560/1590/1620 seconds. Use runtime `--overnight` so delayed
admission cannot extend the batch. Qualification uses 180/210/240-second runtime/
outer/AIRA bounds. Review uses 600/630/660 seconds and 2 GiB. Check both AIRA running
and queued jobs first. No GPU is needed. Record measured results and next steps
in progress.md; declare any subsequent hypothesis separately if this fails.
