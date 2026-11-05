# Root representation diagnostic, no learner or production rig change

Mocap v1 aborted48,128 optimized/48,281 returned decisions. Its saved pre-fault
pelvis is0.936m high, head below pelvis, world linear speed~9.3m/s and angular
speed~20rad/s. The last saved root-list angle is−72.4deg and its rate−17.7rad/s;
the next20ms interval could cross the three-hinge root's singular orientation.
This is a hypothesis, not established by the two endpoints. The after-state has
large physical angular velocity too; it is not just a harmless coordinate rate.
No actor from that failed run may resume or undergo physical selection.

Replay only that recorded20ms muscle command from the saved native state, with
2ms observations of root Jacobian conditioning. No actor or learning is involved.
If this localizes a coordinate problem, compare a separately constructed free-
joint quaternion root. The native representation is documented in
[MuJoCo's joint reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint).
Keep the original assets and all controller pins unchanged.

The experimental conversion must retain all700 muscles, child joints/equalities,
geometry, contacts, masses/inertias and simulation options. Compare actual
Cartesian body/geometry poses, velocities, muscle lengths/velocities, contact
geometry and kinetic energy at multiple source states. Transfer the six root
velocities via actual spatial Jacobians; do not assume angular-frame semantics.
Old scalar keyframes must be explicitly converted. Solver warm starts are reset
because acceleration coordinates change; don't claim exact trajectory parity.

This diagnostic can run on CPU in a bounded2GiB AIRA scope. It is not a new
controller, a silently replaced body, or evidence of learned recovery. A future
quaternion-root learning branch would require versioned observations/normalizer,
reference/state conversion, graph-path and optimizer qualification before any
declared endpoint. The distance-bounded optimizer remains separately qualified.

Completed evidence,4 November20:42: the substep replay matches the saved fault
exactly; root condition reaches479.5 near−89.761deg before world angular speed
explodes. The matched old-root zero-warmstart control has the same32,014.97rad/s
endpoint. The quaternion counterfactual remains finite at24.86rad/s. This rules
out merely clearing the solver warmstart as the explanation in this case.
21 Cartesian-state/muscle/energy comparisons passed; details and full fault
states are in artifacts/verification/free-root-20261104 and the v1 failure-audit.
A fresh combined quaternion-body/observation/bounded-optimizer method is declared
in ops/free-mocap-learning-20261104.md; no claim of recovery follows from this fix.
