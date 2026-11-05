# Physically qualify longer corrections from current student states

The completed intrinsic-neuron fit is rejected at5/8 short calm trials. Average
original/noisy action MSE barely changes (.002866/.002865), while excluded old
takeover-state error remains .02687. One additional development walk finishes,
but two early falls become earlier. These measurements do not identify a cause.

Next test actual state coverage and longer feedback continuations. The earlier
noisy-expert data followed the teacher's perturbed trajectory distribution; its
pure branches lasted1.5s. Our fixed noise was not DART's optimized noise model.
DAgger motivates querying a supervisor on learner-visited states; DART instead
optimizes injected supervisor noise to approximate learner error. Neither paper
guarantees this graph/body outcome. This is a bounded, physically filtered data
aggregation diagnostic, not a faithful reproduction or a new trained controller.
[DAgger](https://proceedings.mlr.press/v15/ross11a.html),
[DART](https://goldberg.berkeley.edu/pubs/DART-CoRL17-cam-ready.pdf).

Use completed d21fef31… ONLY as a frozen training-state provider. It stays rejected;
no optimizer, resumed training, deployment, intermediate selection or next-learner
initialization from its weights. Any later learner starts fresh7d09 under a new
declaration. Never use development40–47 or final-test starts as training data.

Fixed scope:8 existing training seeds20,22,…34,source index100,calm,4s each.
The frozen actor runs without teacher queries and without new motor noise/pushes.
Capture complete native integration state AND qualified measurement caches at
.8,1.6,2.4,3.2s, only before a detected fall. Missing snapshots remain missing;
do not shift their times or substitute easier starts. Save complete source falls.

At each of at most32 saved states, restore the exact serialized packet and run
the qualified privileged feedback teacher for4s, with complete1.5s fall tails.
No pose writes after reset or root assistance. Reuse the existing exact packet,
measurement and teacher-adapter qualifications; do not repeat their physics.
Assert each branch's first observation and native state equal the source frame.
Numerical failures stop the diagnostic; chart refusals remain explicit invalids.

Only a pure teacher branch that passes the existing physical recorder's4s gate
(no fall/invalid, pelvis>=.65m,forward>=2.8m,absolute net lateral<=.75m) provides
its200 teacher-command rows. No noisy/student commands or held fall-tail actions
become labels. This is successful short walking evidence, not sustained physical
recovery. Require >=24/32 potential branches admitted, spanning>=6 source seeds,
and zero invalid source/branch trials before the data can support a new fit.
Do not lower these thresholds after seeing results. No learner endpoint is
declared yet; inspect data/coverage and all failures before choosing one.

Hard budget:8 source trials<=2200 decisions plus32 branches<=8800 decisions,
<=11000 total. Count student calls, teacher calls, native decisions, candidate
snapshots, missing snapshots and admitted rows separately. Record every seed,
source time, source/branch hash and pure-label provenance. Validate that the
actor's state dictionary is unchanged at completion.

Script scripts.collect_current_student_coverage; output
artifacts/teaching/current-student-coverage-20261105. CPU3GiB,one Torch/BLAS thread,
runtime/outer/AIRA360/390/420s,daytime WITHOUT --overnight; no CUDA. Estimated
1–3min native collection after admission, measured rather than promised. Launch
only after current intrinsic review/gallery work has completed. Inspect selected
source walks and teacher successes/failures in a software-rendered viewer.
Preserve both retained pins and all earlier datasets/failed actors. No sub-agents.
