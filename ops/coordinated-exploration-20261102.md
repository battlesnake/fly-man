# Prepared experiment: spatially coordinated exploration

The active numerical-terminal PPO pilot is unchanged. Only consider a new
learning endpoint after reading its physical result. This document currently
declares **offline preparation and probability checks**, not a launched policy.

The Lattice paper motivates correlated actuator perturbations for redundant
muscle control; its official implementation explicitly uses multivariate
Gaussian log-probabilities. Our proposed first test is simpler: a fixed spatial
covariance, independent between time steps, and an unchanged graph actor. It is
not a reproduction of Lattice's learned/state-dependent temporal exploration.
[Paper](https://arxiv.org/html/2305.20065),
[official distribution implementation](https://raw.githubusercontent.com/amathislab/lattice/main/src/models/distributions.py).

Prepare a basis using only the 1,126 fitting rows of the qualified impact dataset.
Compute teacher-minus-original-parent independent-command residuals on those
same states; do not use held-out label rows, development trials or new final tests
to choose directions. Take the leading 16 right singular vectors of the uncentred
residual matrix, weighted by singular values. Normalize each command's projected
row to unit norm, then set correlation C = 0.25 I + 0.75 B Bᵀ. Set covariance
Σ = 0.02² C, preserving every command's original marginal exploration variance
and the same expected squared noise norm. The diagonal component keeps full rank.
Refuse zero projected rows, invalid/poorly conditioned covariance or changed
source/checkpoint hashes; save the actual basis and covariance before any use.

The deterministic evaluation controller still sends every motor command through
the fly graph. The covariance only changes training exploration; there is no
teacher takeover or direct action residual at evaluation. Spatial correlations
do not guarantee useful whole-body movement or recovery.

Sampling, PPO likelihood ratios and mean-shift KL must all use the same fixed
full covariance. Test them against Torch's MultivariateNormal, including gradients,
empirical covariance, diagonal variance, conditioning and exact sampling-RNG
continuation. Never score these samples with the current independent Gaussian.
Do not introduce temporally held noise without deriving its conditional policy
and likelihood semantics separately. These preparations have not yet run at
declaration; no new learning endpoint, resource estimate or physical benefit is
claimed before their measured outcome.

## Measured preparation and next qualification

The offline preparation subsequently passed: all 1,126 training rows, 16 modes
capturing 50.45% of squared residual energy, covariance condition number 84.85,
every marginal std 0.02, total variance 0.0552. The covariance SHA256 is
`cb688218b04dd8fc2c0248771ff7e8ac1e0d42ad8e7d279b3c9bbcd46cf2a8e8`.
No development states or held-out label rows define this covariance.

The opt-in `--exploration-covariance` vector-trainer path now uses this same
Gaussian for sampling, rollout log probabilities, PPO ratios and mean-shift KL.
Its content hash enters resume configuration; each segment saves a copy. Default
independent sampling remains unchanged. Native evaluation remains deterministic.
Actual learning integration is not yet qualified at this entry.

Next engineering smoke: 4 worlds, rollout 64, batch 64, one epoch, no critic
warmup, 2 s horizon, seed 2993, 512 decisions then continuation to 768. Require
active force-cue updates, frozen original weights, ordinary and active-cue reload,
zero numerical failures, exact optimizer/RNG restore and covariance provenance.
Use the existing paced GPU supervisor under a 9 GB watchdog and a bounded job;
expect less than 1 GB device usage from prior identical simulator sizes, but
measure it. Smoke actors are never evaluated or selected. Only after this and
the new readout comparison should a full correlated learning endpoint be chosen.
