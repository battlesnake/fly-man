# End clearly collapsed training episodes before root-coordinate divergence

The readout/coordinated PPO pilot aborted at 53,248 optimized decisions. Preserve
it as incomplete; do not resume or evaluate that actor. The two saved pre-fault
worlds have pelvis heights 0.154/0.149 m and trunk upright cosines 0.088/−0.063.
Their root `pelvis_list` angles are −1.457/−1.560 rad, close to the singular
orientation of the released three-hinge root. The second fault reaches the
solver iteration limit (bit 512), not a contact-buffer limit. No change in buffer
size is justified by this evidence. These snapshots suggest collapse precedes
numerical divergence; they do not reconstruct the complete fault trajectory.

The existing physical-fall detector waits 0.24 s for low/tilted posture unless
pelvis/head contact is detected. During training that can allow a deeply
collapsed body to reach a problematic root orientation before termination.
Introduce a **separate opt-in training termination**, version
`low-tilted-training-collapse-v1`: current measured pelvis height <0.35 m AND
trunk upright cosine <0.5. Evaluate after each valid 20 ms control transition.
Require finite measurements. This is a task-specific early-termination heuristic,
not a claim that no human could recover from that pose or a simulator repair.
It may exclude unusual deep-crouch recoveries; arms/hands currently cannot catch
the floor. It must not be used to improve evaluation scores.

Keep every native recording, physical fall definition and development acceptance
gate unchanged. Log training collapses separately from physical falls and
numerical failures. They are true terminals (no bootstrap), with the existing
physical-terminal reward, and require an isolated reset. Overflow still aborts;
the three-event numerical-terminal cap is unchanged. Valid physics must precede
classification; never mask an already invalid interval with this new rule.

Before learning: unit-test threshold/direction/finite boundaries; apply the rule
to both saved pre-fault aligned states; scan the qualified teacher training and
label-validation recordings to report any exclusions (no development thresholds
are tuned). Verify actual four-world GPU wiring, terminal/GAE accounting and
isolated resets, and unchanged live trajectories when no collapse occurs. A
small PPO continuation smoke verifies the new configuration/count persistence.
Engineering probes and injected poses are not learned recovery demonstrations.

The first engineering probe passed all 128 tests, but independent GPU replay
was not bitwise identical: tiny first-step differences grew during two seconds
of live feedback. That failed probe is preserved in `training-collapse-20261102`;
it does not demonstrate a policy effect of the termination rule. The revised
`training-collapse-v2-20261102` check records both independent trajectories and
their difference without calling them exact. It verifies that the inactive rule
does not mutate each identical sampled state or change its terminal decision,
alongside explicit GPU injected-collapse/reset tests. Physics configuration and
native evaluation remain unchanged. No tolerance is fitted to hide the drift.
Independent GPU sensitivity is a separate limitation to investigate, and native
evaluation remains authoritative for controller improvement.

Conditional fixed learning endpoint: restart from qualified supervised readout
SHA `80bfffd9b69023f1169a429ea2a0fc16479a027704fd51be7cc359a5fa675b18`,
262,144 optimized decisions, all readout-reinforcement settings unchanged except
this explicit training-only termination. Sixteen worlds, seed 2711, spatial
covariance SHA `cb688218b04dd8fc2c0248771ff7e8ac1e0d42ad8e7d279b3c9bbcd46cf2a8e8`,
same reward, actor scope/rate and force distribution. Distinct root
`artifacts/recovery/readout-collapse-20261102`. Bounded checkpoint segments;
daytime 5/10 ms synchronized pacing and <10 GB aggregate VRAM, 3 GiB host cap.
Original aborted actor is not the initializer. No intermediate selection.

At the fixed endpoint use the unchanged original-baseline and supervised-
initializer comparisons. A termination change in stochastic training is not
evidence of improved physical recovery. Save successes, failures, resource costs
and complete selected native falls. If the declared guard aborts again, preserve
the new evidence and investigate rather than relaxing fault limits.
