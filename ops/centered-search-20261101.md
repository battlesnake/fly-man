# Mean-centred direction pilot, 1 November 2026

Declared after the original two-iteration pilot failed development and before
executing this follow-up. Keep the retained 300k checkpoint/anchor hashes, all
physical rewards, soft-pose weight, force configurations, horizons and acceptance
gates unchanged. No final-test seeds and no automatic promotion.

The offline audit of the original twelve positive parameter directions found
mean-shift energy fractions averaging 0.5681 on cached parent training states.
Replacing each direction's bias with minus its weight times the feature mean,
then recalibrating the same post-tanh RMS radius, reduced that average to 0.01973.
This only measures a direction property; it does not establish why the first
candidate regressed or that the alternative improves balance.

Run **one iteration with four antithetic directions**, seed 41, radius 0.001.
Draw both weight and bias noise as before, then replace the bias to zero the mean
preactivation shift on the cached parent feature distribution. This keeps the
random weight draws paired with the first four original directions. All 138 muscle
commands, including torso and arms, remain trainable through the graph readout.
There is no extra feedback controller or changed body/reference/input schema.

Reuse the original parent measurements on training 520–523 and acceptance 524–527
only after checking checkpoint/anchor identities, pinned assets/dependencies,
scenarios, unchanged simulation/controller sources, and exact repeated physical
reset checks for seeds 520 and 524 in all three conditions. These acceptance
starts are reused training data, not an unbiased holdout. Save cache provenance
and count only newly simulated intervals as this pilot's physical work.

Keep the fixed 0.5/1/2 radius ladder, cumulative parent-anchor RMS/max limits, and
single feasible-direction fallback. Preserve each prior calm survivor, calm
return, numerical validity, stability/velocity gates and aggregate forced-return
improvement on both sets. The original aggregate forced gate permits a tradeoff
between tiny and gentle; report each tier separately. Passing training gates is
insufficient. Any accepted actor gets the same six-start development screen
against cached retained 300k, with matched state/forcing/asset checks. A failure
stays rejected; a passing screen requires broader physical comparison before
changing the retained manifest.

For the expanded review, preserve the existing 31 October engineering criteria:
no invalid runs; calm survivor count at least the parent's and mean pre-fall time
within 0.25 s; strictly more gentle-sequence survivors and positive paired mean
pre-fall gain; each scenario's mean speed within 0.75–1.25 m/s and stable fraction
no more than 0.05 below the parent. Report all individual losses as well. These
criteria are specified before opening this pilot's expanded results.

Bound the CPU-only AIRA/runtime scope to at most two hours and always to the
08:25 local shutdown deadline. Aim to launch before 04:30, leaving evaluation and
shutdown margin. This is an additional bounded method experiment, not a restart
of the original search or a resumption of its rejected actor.
