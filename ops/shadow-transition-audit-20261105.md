# Training-transition audit before a shadow dynamics model

The completed explicit-balance fit is rejected at 6/8 calm and 3/8 mild trials,
unchanged in aggregate from the preceding fit. Adding explicit mechanics to this
supervised method did not establish improved recovery. Finish its gallery before
launching another controller fit. This diagnostic does not resume either actor.

Follow item 4 of the completed RL research: first establish usable transitions
and prediction baselines. SuperMimic trains a policy through a learned dynamics
model, while TD-MPC2 plans in learned latent dynamics. Their results motivate a
test, not a compute/performance estimate for our muscle rig. Primary sources
rechecked 5 November: https://supermimic.github.io/ and
https://arxiv.org/abs/2310.16828. No reproduction is claimed.

Use exactly forty EXISTING training episodes: sixteen original teacher6s,
eight noisy teacher4s, eight calm student4s, eight pushed student sources with
their recorded fall tails. All use the pinned quaternion body and seeds20–35.
Do not include controller development40–47, final tests, takeover branches or
the failed post-pulse imitation-label dataset. Failed source trajectories can
describe actual dynamics even though their actions are not acceptable imitation
targets. This archive must never be treated as an admitted action-label bank.
No new simulation, actor/teacher inference, optimizer or GPU.

Freeze the model-validation seeds now:24,25,32, with every episode/family of
those seeds held out. Other seeds are model-fitting data. This is a new predictor
split within controller-training data, not a fresh controller final test. Store
all finite transitions, including post-fall flags; never cross episode boundaries.
Preserve qpos/qvel/activation, actual commands/excitations, applied external
forces/body IDs and times. Verify shapes, timestep, source hashes, force timing,
quaternion norms, control transform and recorded counts. Reuse existing state
conversion/physics qualifications; do not repeat native rollouts.

Using private kinematic data only, calculate actual heel-origin positions and
two simple baselines at20/100/200ms: frozen foot positions and integration of the
current generalized velocity with mj_integratePos. Also report constant root-
velocity error. Score only intervals whose target precedes first fall; retain
all other transitions with explicit censoring. Report fit/validation and calm,
motor-noise and post-pulse strata, counts, median/p90/max errors. Heel positions
are not loaded support and no contact-force/touchdown truth is invented.

Output artifacts/dynamics/transition-audit-20261105, entry
scripts.audit_shadow_transitions. CPU1GiB, one BLAS thread, runtime/outer/AIRA
240/270/300s. Expected seconds to a few minutes; measure actual. This is data
preparation, not a learned predictor or controller. A predictor fit must be
declared separately after the audit, with fixed episode splits, normalization
fit on training only, native proposal validation and no controller promotion.
Keep all later deployed muscle commands through the fly graph. A learned
model's imagined recovery cannot qualify physical recovery. Retained pins stay
unchanged; no new final tests opened. Preserve failures and do not relax checks.
