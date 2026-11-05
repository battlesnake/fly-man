# Native feedback sensitivity, before further robustness claims

The user prioritizes stable task control under unpredictable disturbances. This
probe separates exact native replay from sensitivity to a small physical state
change. It does not tune a controller or establish general stability.

Use original retained 300k and the released teacher, training starts 700/701,
16 s horizon with the existing physical-fall criteria and 1.5 s fall aftermath.
For each pair record sham, repeated sham, and world-lateral COM velocity changes
of +1e-6, +0.05 and −0.05 m/s at 1.4 s. Change only the root lateral slide velocity;
verify the actual whole-body COM velocity change and unchanged net angular
momentum about COM. The action at injection uses the preceding observation, so
feedback sees the new state on the next control sample. No force cue is invented.
These are explicit simulator-state interventions, not measured force impulses.

Twenty native recordings total. Require exact sham repeatability and identical
pre-intervention prefixes. Save integration states, actions, current momenta and
task variables, with the injection's before/after state provenance. These traces
must not be replay-validated as force-only trajectories without applying that
state intervention. Save full selected falls; don't count aftermath as survival.

Report physical falls, valid pre-fall duration, velocity error, posture, net
angular momentum and final stable dwell. A phase or lateral-position offset can
be compatible with stable straight walking; identical trajectories are not the
task objective. Do not infer teacher overfitting solely from large raw joint
velocity differences. Check that the force-gated readout produces original
actions on the same unforced observations; its new adapter cannot correct a
disturbance it is structurally prevented from acting on.

Use a bounded CPU-only AIRA/runtime job, two Torch threads, 3 GiB host cap,
15-minute ceiling. No fresh final-test starts, fitting or intermediate candidate
selection. The separate native batch probe already passed exact serial/threaded
parity; its throughput does not establish control robustness.
