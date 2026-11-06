# Reference-speed interface preparation — 6 November

The user resumed work with duty-cycled GPU permission. This first preparation
uses CPU only. It implements one part of the corrected Claude suggestion:
change the privileged teacher's reference progression before testing whether
the muscle body can slow down. Foot-placement IK is not implemented here.

Keep all old qualified teacher, body, observation and recorder sources unchanged.
The separate editor applies an integrated smooth speed pulse to the six reference
sample times. Rate is bounded .5–1.25, onset .2s, ramps .3s, hold .8s by default.
The final phase offset persists after returning to unit progression: no jump back
to the old position. Current and future poses and relative targets come from the
same trajectory query. Existing nominal CycleFrame translation stays unchanged.
Zero edit calls the original reference function exactly. Current physical state,
measurement caches, forces and student observation remain untouched. The archived
trajectory uses nearest-frame sampling; clock smoothness is not pose smoothness.

Qualification: four new focused unit tests plus two fitting-only snapshots
(sources20/21, indices183/209), zero integration. Compare original versus zero-edit
teacher actions and references exactly; check finite edited actions and unchanged
physical observation prefix/current integration state/measurement/student inputs.
Measure action changes at elapsed .0/.5/1.0/1.8 seconds by varying the editor origin
only, not the physical clock. This checks routing, not realizable trajectories.
At most20 teacher inferences, no optimizer, no new labels or validation/final rows.
Refuse an existing output directory and preserve failures. One thread, CPU3GiB,
180s worker/210s AIRA/600s queue+execution, CUDA hidden; scratch under
/home/mark/tmp/human-fly/reference-speed-interface-20261106.

A pass permits preparation of a separately declared bounded native acquisition
screen, not immediate learning, recovery claims or actor promotion. Actual slower
motion, loaded contacts, stable transitions and full falls must be measured.
Lateral target editing still needs its own geometry/limits/clearance checks.
Retained motor pins and unopened final tests remain unchanged.
