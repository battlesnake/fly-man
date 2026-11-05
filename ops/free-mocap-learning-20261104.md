# Quaternion-root, bounded-update public mocap pilot

The scalar-root v1 run ABORTED at48,128 optimized/48,281 returned decisions.
Its failed actor and intermediates remain excluded. The saved20ms command was
reproduced exactly at2ms resolution: root-list approaches−90deg, Jacobian
conditioning rises6.46→479.5, then physical angular speed explodes. The free-root
counterfactual preserves the initial Cartesian state and remains finite through
the same command (24.86rad/s final angular speed versus32,014.97rad/s). The
initial body was already tumbling. This is a numerical diagnostic, not recovery.

The separate free-root model preserves all700 muscles and qualified Cartesian
mechanics across21 states. All original assets/pins remain unchanged. Use the
hash-pinned model/data qualification. No old actor may be resumed with a new rig.
Reference conversion changes interpolation to Cartesian root position and
quaternion Slerp, with polynomial child-joint equalities and rate-correct native
velocity checks. No retargeting or source download is repeated.

Actor version:2,289 physical features (root height, two rotation-matrix columns,
child positions, world root velocity, child velocities, activation, muscle
length/velocity and key markers), plus15 skill/velocity/rate command values.
No Euler root angles/rates, teacher phase, clock or target poses in actor inputs.
Encoder weights for new orientation/angular-velocity channels start at zero;
compatible physical channels transfer from the untrained initializer, not a
failed fit. Critic receives privileged targets; later task-only training ends
reference rewards and the offline teacher anchor.

Fresh fixed endpoint:4,096 warmup updates plus65,536 optimized decisions, seed811,
same seven clips/rate Uniform(.9,1.1)/random phases. Encoder and full grouped
decoder train; all700 motor commands traverse the graph. Use the separately
qualified whole-batch actor update with analytic KL<=.02 and optimizer rollback;
critic retains three minibatch epochs. State/marker/velocity objectives retain
their weights, with root rotation compared geometrically instead of subtracting
Euler angles. This is a combined representation/optimizer hypothesis, not a
single-variable comparison. Do not attribute any gain solely to the root change.

Require converted data/derivative tests, quaternion-sign and teacher-clock
independence, actual native resets/steps, terminal accounting, graph-path checks
and method-specific optimizer/RNG continuation. Verify the actual launcher and
review use the correct qualification/model/normalizer. Record every episode and
the last64 states/commands on faults. Abort immediately on invalid physics or
native warnings; numerical guards are not weakened. All engineering actors are
discarded. Production starts fresh from the sealed initializer.

CPU-only bounded AIRA scopes,2GiB target (increase declared host cap only if
measured engineering memory requires it), two Torch threads. Ordinary timeouts
may continue only this fixed endpoint with optimizer/RNG restoration and fresh
episodes. Failure cannot resume. No GPU allocations or paid compute.

At completion scripts.review_free_mocap uses the same14 trained-clip/rate gates
against this variant's untrained initializer plus four held-out source diagnostics.
Require no invalid physics,12/14 complete motions, median relative-marker RMS
<15cm and improvement over initialization. Save complete falls and inspect the
32-run viewer. This gate does not promote the controller for long walking,
transitions, large disturbances or the game; those physical gates remain.
