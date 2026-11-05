# Frozen coverage-fit audit — 5 November, 03:31

Run only after the fixed 16,384-update CPU endpoint and its native review are
complete. This is a read-only diagnosis, never intermediate model selection or
an additional learning stage. Do not change the active fit or its physical gates.

Measure the completed actor on the 4,800 original teacher rows and 4,800 admitted
noisy-state continuation rows. Also report the 64 first noisy-state corrections
separately from their 4,736 subsequent rows. Evaluate the 3,825 older student-
takeover rows as an excluded fitting distribution; these were not used in the
new fit, but are previously opened training data, not a new final test.

Reuse the previous audit's metric implementation and saved original-teacher
baseline. Evaluate the fresh initializer only on the new noisy-state rows for
their previously unmeasured baseline. Report weighted raw-action and excitation
MSE, leg/upper error, encoder saturation and mean tanh slope. Different batch
losses during training are not substituted for this complete-data measurement.
Check that parameters and input bytes remain unchanged. Zero native decisions,
teacher calls or optimizer updates. No diagnostic matrices become an actor.

This can show whether fitting errors or saturation remain, and whether new-data
fitting transfers to old corrections. It cannot prove why a body falls, identify
an irreducible error floor, or establish physical control authority. Interpret it
alongside the completed walking review and full-fall clips.

Script: `scripts.audit_coverage_fit --training <completed CPU segment>`.
Output: `artifacts/verification/coverage-fit-error-20261105`.
CPU 1 GiB, one thread, AIRA with 120/150/180-second runtime/outer/scope bounds.
Run after the native review, without overlapping training or other owned compute.
