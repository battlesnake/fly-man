# Force-cued input capacity audit

The 4,096-update supervised input fit reduced held-out command MSE only modestly.
Before declaring an architectural bottleneck, audit its frozen downstream graph
on eight predetermined teacher-training/label-validation rows: two evenly spaced
rows from each of the four curated families. No new physical evaluation and no
development/final-test selection is involved.

Differentiate the retained graph's 138 independent commands with respect to its
1,024 pre-tanh sensory-interface activations. Verify the local Jacobian with
central directional finite differences. Report rank/conditioning, teacher-error
projection into its local range, and the actual nonlinear command error after
regularized least-squares input changes with bounded per-coordinate amplitude
(0.01, 0.03, 0.1). These are diagnostic oracle offsets specific to each recorded
state; they are not a learned policy, physically validated actions, or a new
motor bypass. Every tested command still passes through the same signed graph.

Compare the completed supervised input fit on the same rows. Preserve the
initializer, dataset and fit hashes. This audit may motivate a longer or richer
state-conditioned input fit only after its result is read. It does not justify
changing a live endpoint, selecting intermediate checkpoints, or promoting an
actor without the physical gates.
