# Bounded 200 ms action-conditioned prediction pilot

Prerequisite: the forty-episode transition audit PASSED, 9952 finite transitions,
with seeds24/25/32 held out across families. Do not repeat collection, native
physics or the completed balance-fit review/gallery. Both controller fits remain
rejected. This trains an analysis-only predictor, not a motor policy.

The simple 200ms constant-generalized-velocity baseline has held-out median heel
errors 16.1–16.4cm across calm/motor-noise/post-pulse strata, and root-velocity
errors about0.43m/s. Test whether a small model predicts these quantities from
current physical state and the next ten ACTUALLY EXECUTED commands. Future
controls are explicit proposed-sequence inputs, not future state observations.
The caller must supply a candidate sequence at planning time. Recorded future
commands came from feedback controllers; their correlation with future state
can inflate offline performance. A later native proposal-ranking test is
mandatory before using this for planning or policy gradients.

Fixed method: three independent MLPs,2341 inputs, two256-unit SiLU layers and
nine outputs. Inputs are pelvis height, quaternion rotation as six matrix values,
79 remaining joint coordinates,85 native velocities,700 activations (871),
ten138-dimensional actual grouped excitations (1380), and ten external force
vectors at each of humerus_r/humerus_l/thoracic1 (90). No elapsed/reference time,
global rootXY, skill label, future state, contact-force label or teacher action
query. Predict two world-frame heel displacement vectors and root linear-velocity
change after200ms. Translation invariant; orientation remains world-frame.

Use only windows ending before first recorded fall, exactly ten transitions,
never cross an episode. The failed pushed-source trajectories supply real
transitions, not imitation labels. Exclude their teacher branches and all
controller development/final starts. Fit input/target mean and standard deviation
on fitting seeds only, std floor.01, no clipping. Preserve validation seeds from
the completed audit. Equal-width output standardization, MSE, Adam3e-4,
gradient-norm clip1, batch64, uniform fitting windows with replacement.
Each ensemble member has its own sampling RNG, seeds56001/56002/56003.

Exactly20000 ensemble iterations (60000 member optimizer updates), no intermediate
selection. CPU .venv, one Torch/BLAS thread,2GiB,noCUDA. Atomic checkpoints every
1024iterations. Per-segment learner/runtime/outer/AIRA900/960/990/1020s. Estimated
5–20 learner minutes is unmeasured until qualification/production reports.
Normal deadlines may continue only this endpoint with exact model/optimizer/RNG
restore; failed/signalled runs cannot use that path. No controller checkpoint
is used or changed. Signed-graph motor-path constraints remain for any later
deployed controller; an MLP dynamics predictor is not that actor.

Before production qualify exact16→32 optimizer/RNG restore (48 actual ensemble
iterations,144 member updates, discarded), episode/seed separation, feature
translation invariance, exact group expansion, no future-outcome input, unchanged
normalizers on resume and rejection of changed method/data. Exercise actual
zero-update CLI launch/resume and incomplete-review refusal. Source and data
hashes must pass before fresh production. Qualification3GiB/180/210/240s;
launcher2GiB/240/270s with child runtime90s, no outer compute-lock supervisor.

At the fixed endpoint, use ensemble-mean predictions on every held-out pre-fall
200ms window. For EACH calm/motor-noise/post-pulse stratum require median heel
error<=.02m, root-velocity error<=.2m/s, and >=20% median improvement over each
corresponding constant-velocity baseline; p90<=.06m and<=.5m/s respectively.
Report every stratum, seed, member spread, tails and counts. Also report sensitivity
to zeroing the future command sequence; this is not causal control authority.
No contact/touchdown truth exists here, so the full world-model research gate is
NOT met even if these prediction gates pass. No imagined physical recovery or
policy update. A pass permits only a separately declared native candidate-action
validation with force/contact evidence. Failure motivates model/data diagnosis,
not tuning this endpoint or selecting a checkpoint.

Root artifacts/dynamics/short-predictor-20261105; entry
scripts.train_short_predictor, review scripts.review_short_predictor.
Read the latest progress and both AIRA sections before any launch; do not duplicate.

The archived stratum name `post-pulse` means pulse-onset-or-later, including
active force intervals. It does not mean every window starts after force ends.
