# Explicit foot feedback through the existing graph: transmission diagnostic

Declared after the completed causal-history audit: adding fixed20/80ms history
improved some held-out position quantities but worsened vertical toe velocity
RMSE (.412→.523 and .436→.461 m/s). Do not implement an actor-history branch on
the basis of that result. It does not disprove other memory models.

Test a distinct engineering hypothesis on the same eight saved training-only
recordings: can an explicit current-foot sensory channel survive the existing
signed graph and be read at its output neurons? This deliberately supplies the
quantities being decoded. It tests transmission through a proposed interface,
not discovery of missing information, prediction from independent variables,
controller learning, or evidence that sensors will improve recovery.

Use the eight previously verified current measurements in order right/left
toe gap, heel gap, toe world-X velocity, toe world-Z velocity. Scale each side
by [.1 m, .1 m, 2 m/s, 1 m/s], clip to±5. Add a fixed seeded projection to the
original1024 sensory-neuron logits before tanh and both graph propagation rounds.
Projection entries are normal with standard deviation .25/sqrt(8), seed27110401.
No projection amplitude/seed search. The motor baseline is not changed or run.
This diagnostic uses a temporary encoder hook; production would require an
explicit versioned interface and native/optimizer qualification, not that hook.

Use exactly the current-output audit's964 fitting frames (seed761) and699 check
frames (seed762), including adverse trajectories. Fit one fixed1e-3 ridge readout
on the new512 graph features, with fitting-only standardization. Compare to the
saved current-output predictions without refitting them. Verify all source hashes,
zero-channel exact mean-command parity on each recording, silence at the output
neurons, fixed projection and all frozen graph tensors. Save per-recording and
pooled predictions, projection provenance and errors, never a motor checkpoint
or regression weights. No development/final seeds or new physics.

This is one held-out starting seed; clear transmission would only support a
separate graph-mediated correction branch that preserves the old gait path.
The earlier balance-input actor changed the old motor path and failed; do not
resume that branch or conflate its result with this proposed separation.

CPU2GiB, two Torch/BLAS threads, bounded540/600 seconds under AIRA and the current
overnight cutoff. No GPU, optimizer, dynamics or learner experience. Keep partial
results explicit if interrupted; do not repeat any completed physical experiment.
