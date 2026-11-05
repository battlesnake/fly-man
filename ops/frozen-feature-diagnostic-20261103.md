# Frozen graph feature diagnostic

This is a read-only representation diagnostic, not actor fitting or checkpoint
selection. The current native learning endpoint remains unchanged.

Fit one fixed ridge regression from the pinned supervised graph's 512 output
features to 13 current mechanical quantities (COM velocity, net angular momentum,
pelvis angular velocity, uprightness, height and heading sine/cosine). Use all
pre-fall samples from the completed frozen exploration recordings, **training
starts 760–761 for fitting and 762–763 for the held-out diagnostic**. Include the
three recorded exploration branches and both calm/jab scenarios. These are all
training-pool states; no development or final-test trajectories are used.

Standardize features/targets using fitting rows only, clamp feature standard
deviations below 1e-5, and solve ridge with fixed coefficient **1e-3** on the
mean squared objective. No hyperparameter selection. Report held-out errors in
physical units, R² and the fitting-mean predictor, by episode as well as pooled.
Ignore recorded fall aftermath. Verify feature/observation alignment by
reconstructing the saved deterministic means before fitting; preserve source
hashes and all failed assertions.

The original frozen probe used unclipped raw commands, which differs from PPO
exploration. That limits its distributional match but does not invalidate these
recorded states for asking what the frozen representation contains. A positive
result would establish linear decodability on this small diagnostic only, not
that the motor readout knows a useful correction or that the body is robust.
A poor result would motivate examining sensory adaptation, rather than assuming
that more output-only optimization can recover discarded information.

CPU-only, at most two Torch/BLAS threads, bounded AIRA job, no GPU. Save a
standalone measured plot and the regression artifact, clearly marked as a
diagnostic decoder that is never connected to muscle control.
