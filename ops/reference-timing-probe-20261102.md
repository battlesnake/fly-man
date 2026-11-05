# Bounded reference-timing feasibility probe

This is an independent diagnostic while the predeclared vector PPO pilot runs,
not a replacement endpoint, learned adapter, or controller-selection exercise.
The fixed-rate reference may limit out-of-rhythm motion. AdaMimic motivates
checking coupled reference timing and tracking adaptation; its PD robot results
do not establish feasibility for this muscle model. See the primary-source
discussion in [the vector pilot](vector-recovery-20261102.md).

Use original retained 300k, native physics, training-only starts 780–781, 16 s
horizons with complete 1.5 s fall tails. Compare reference rates .75, 1 and 1.25
only during physical time 1.4–1.8 s, retaining the accumulated phase offset
afterward. Include matched calm, lateral shoulder 100 N for .1 s, and forward
back 20 N for .5 s conditions, both forces starting at 1.4 s. These 18 trials
test whether a bounded reference change is physically tolerated; two extra
unmodified calm recordings verify rate-one identity. No motion is imposed on
the body; all muscle actions still come from the retained fly graph.

Only reference conditioning changes. Current and five future poses, relative
key-body targets and the cyclic translation frame must agree. Future targets
project the current rate and must not announce the intervention before 1.4 s.
The actual integration clock, force schedule, current body state, normalizer and
weights remain unchanged. Global reference translation also changes with phase:
this is **not** an isolated foot-timing manipulation or a new 1 m/s command policy.
The upstream fixed-clock reward/pose-error target remains the baseline; record
the distinct conditioning target and clock explicitly. Physical outcomes and
matched contact timing, not that imitation reward, answer this diagnostic.

Check the complete regression suite, rate-one exact observations/actions/states,
unchanged physical state during observation adaptation, and all common prefixes
through 1.4 s. Record failures and numerical invalidity. Compare loaded touchdown
timing/placement with each rate's own matched calm counterpart. A rate-dependent
survivor is a scripted feasibility result, not learned recovery or an extra step.
Keep all runs; do not select rates on legacy final-test starts or promote this
scripted diagnostic into the retained manifest.
