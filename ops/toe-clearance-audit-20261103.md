# Toe contact and delayed failure diagnostic

The user observed apparent toe-catching during recovery and delayed falls in
replays 114 and 111. In the current comparison these are the qualified supervised
readout's shoulder jab (114, fall 5.06 s) and back shove (111, fall 9.60 s).
The older controller survives the latter through 16 s. Diagnose the saved
trajectories before changing a reward or assuming teacher overfitting.

Use recorded native states and existing solver contacts, with no new simulation,
policy inference or fitting. Reconstruct toe/heel collision clearance and toe
velocity; verify current foot positions/clearance against aligned telemetry and
Jacobian velocity against a small kinematic finite difference. Keep contact
forces at their recorded solver timestamp (2 ms earlier than the pose). No
recomputed contact force is substituted for the actual recording.

Compare the two reported failures with their matched calm and original-controller
recordings, and all eight local-search recordings once their review passes.
Plot toe and heel clearance, forward/vertical toe velocity, toe load/friction,
COM velocity error and angular momentum. Report contact-onset neighborhoods and
every qualified touchdown, with per-step mechanics relative to calm. A screening
event means toe contact follows forward motion and a slowdown; ordinary landing
can satisfy this, so it is not a causal toe-catch classification. Save all events,
including those before the shove, and censor anything after first physical fall.

The user's hypothesis suggests coordinated hip/knee flexion and ankle/toe
orientation to clear the floor before a feasible landing. Extra lift is not a
universal objective: late recovery can require prompt support or another step.
Any later training objective must condition on actual swing/support state and
task urgency, preserve calm walking, and demonstrate sustained balance. This
audit does not change the already declared teaching fit or its acceptance gates.
