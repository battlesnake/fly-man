# Explicit foot geometry for the analysis predictor

The completed intervention predictor improves action-effect ranking (.063 to
.638) but still fails its native accuracy and confirmation gates. The saved-data
audit finds larger heel errors during loading/unloading than for continuously
loaded feet. This motivates a representation test; it is not a causal finding
about the walking controller, and the small always-unloaded group has only five
foot observations. Both previous predictors remain rejected and immutable.

Append 28 current-state measurements to the existing 2341 predictor inputs.
For right then left foot: calcn and toes body positions relative to the pelvis
(world-oriented axes), their world linear velocities, minimum toe-capsule floor
gap and heel-capsule floor gap. These are derived from current qpos/qvel only,
using private refreshed MuJoCo data. No contact loads, future states, teacher
reference, clock or phase enters these extra fields. Floor height remains in
clearance. Verify horizontal translation and quaternion-sign invariance, body
Jacobian velocities against symmetric position differences, and archive/online
agreement. No new physics or label collection.

Reuse the same 7269 original and 762 admitted intervention fitting rows, 1791
offline validation windows and 128 saved native proposals. Seeds 24/25/32 remain
excluded from fitting. Equal-mixture fitting-only normalization and batches of
32 original plus 32 intervention rows are unchanged. Preserve all target arrays.
Cache the derived features with source/body/data hashes; never fit normalizers
on validation. Feature preparation CPU2GiB, runtime180/outer210/AIRA240 seconds.

Fresh three-model initialization with the original seeds and random weights;
append zero first-layer columns for the new measurements. This preserves initial
predictions, without loading either rejected fit. Other architecture, Adam3e-4,
gradient clip1, and fixed 20,000 ensemble iterations/60,000 member updates stay
unchanged. This is an analysis MLP ensemble, not a fly motor actor. Version
foot-physical-predictor-v1. Qualify 48 discarded engineering iterations, exact
16-to-32 optimizer/RNG continuation, zero-column initial parity, feature identity,
changed-data/method refusal and actual zero-update CLI/resume/refusal. No
engineering weights may initialize production. Seal all method/data hashes.

Production CPU2GiB, one Torch/BLAS thread, noCUDA; learner900/runtime960/outer990/
AIRA1020 seconds. Checkpoints every1024 iterations. Only a verified normal
deadline can continue this same endpoint. Never select intermediates or resume
failed/signalled models. Automatically attach the bounded completion watcher to
the actual runtime before returning launch success; qualify that attachment with
a discarded zero-update job. Pause changes cancel the watcher. No GPU job.

At the complete endpoint, reuse the exact previous offline/native metric code
and gates, including 2cm median/6cm p90 heel accuracy per stratum, velocity,
paired-effect error, ranking and >=70% confirmed predicted improvements. All
gates are required, with no tolerance adjustment. Re-predict saved observations;
do not repeat native physics. These are opened development tests. Even a pass
requires new, separately declared unseen action/contact validation before planning.
Preserve retained motor pins and unopened controller final tests. Later learned
motor commands must pass through the fly graph.

Roots: artifacts/dynamics/foot-predictor-20261105 and
artifacts/verification/foot-predictor-20261105. Review CPU2GiB, runtime180/outer210/
AIRA240 seconds. Save comparisons and inspect plots. No robust walking/recovery
claim follows from this predictor experiment.
