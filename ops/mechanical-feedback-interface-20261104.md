# Reusable mechanical sensory interface: engineering qualification only

The dedicated sensory-pass diagnostic is separate from a deployable actor.
Implement its current-foot measurement and shared-graph computation without
runtime hooks in `human_fly/foot_feedback.py`. It must not change the retained
actor, existing sampler, reward, collector or training code. No new motor head,
checkpoint, learning method or controller promotion is part of this milestone.

Verify both graph backends against a temporary-hook reference on a small signed
graph, output-neuron silencing, removed-edge input isolation and malformed-input
refusal. Verify frozen graph weights and exact original motor outputs before/
after use. The dedicated pass takes43 explicitly scaled measured features;
there is no normalized-body-observation or direct muscle shortcut.

On actual native model geometry, restore only private MjData from the completed
action audit's12 zero branches at0/.10/.20/.40s (48 saved states). Recompute
private kinematics without stepping physics or touching the live environment.
Compare all8 measurements to saved toe/heel capsule gaps and toe Jacobian world
velocities, assert unchanged full integration state after sensing, and reject a
mismatched timestamp. Check43-feature scaling/clipping and the fixed projection
against the completed transmission diagnostic. Compare the explicit graph
function to its diagnostic hook on one already saved frame per recording.

This qualifies measurement/computation only. A future actor still needs a
versioned checkpoint format, native rollout parity, correct recorder/critic/
prefix/anchor inputs and real optimizer/resume checks before a declared learning
endpoint. Do not use diagnostic ridge weights as motor weights.

CPU2GiB, bounded540/600s under AIRA and the overnight cutoff, no new simulation
steps or GPU. Preserve the original physical recordings and report engineering
failures without changing their values or the controller acceptance gates.
