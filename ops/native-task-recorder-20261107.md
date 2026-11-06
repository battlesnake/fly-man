# Native task recorder engineering qualification

Declared 7 November before execution. This is a new CPU-only interface check,
not an actor fit, acquisition trial or production replay collection. Reuse the
completed native body, group mapping, measurement and graph qualifications.
Closed predictor, teacher-bank and 27-model campaigns remain closed.

`human_fly/native_task_recording.py` saves current and actual next raw physical
input, command before/after, 138 sampled/executed commands, 700 controls, physical
reward components, force and mechanics timing, and separate terminal/truncation
flags. No auto-reset. A fall disables bootstrap; an external time limit retains
the actual successor and bootstrap. Full-fall tails are saved separately and
never added to task transitions. Invalid physics preserves evidence and refuses
further steps. Snapshot restoration includes integration/measurement state,
command, elapsed clock and fall-monitor history, with method and array hashes.

The versioned reward hypothesis uses whole-body COM horizontal velocity, upright,
height, excitation effort, fall cost and excess net angular momentum. It has no
pose/reference/style/teacher or individual limb-momentum term. The first 10
kg m²/s of net angular momentum is unpenalized. The action-rate term is absent
because previous action is not explicitly in this observation. Coefficients
reuse the earlier centroidal scales; this check does not validate their physical
usefulness. A fitting-scale audit and fixed training declaration are still needed.

Six new pure objective/boundary tests run first. Native checks use only fitting
sources 26/index271 and 27/index283, velocity commands (1,0) and (.7,.1), plus a
thorax force (0,15,0) from .04 through .10 seconds. Each receives eight prerecorded
group actions from verified bank episode00000, once directly and once through
the recorder, plus four steps from an actual disk snapshot saved after step4.
Total40 new engineering decisions. Compare exact actions, post-step inputs,
qpos, final integration state, reward/mechanics and force/load timing. Change the
next command at step4 to exercise reward-before/observation-after semantics.
Snapshot restore must include the active disturbance and monitor history.

One additional fitting start28/index293 uses zero group commands (not zero
excitation), up to150 decisions/3s until the first fall. If a fall occurs, retain
75 more held-command decisions/1.5s as a separate full-fall trace. Otherwise
report the terminal path unexercised, with no automatic budget extension. Total
cap265 new decisions. No old physical case is repeated outside these declared
engineering parity continuations. Inject one synthetic numerical fault before
integration to check fault exclusion and postfault refusal; explicitly distinguish
this expected injection from an actual numerical failure. No teacher inference,
reference query, optimizer, GPU or admitted learning rows. Block online teacher
entry points during the checks; physical reset provenance remains privileged.

Root `artifacts/verification/native-task-recorder-20261107`. Script
`scripts.qualify_native_task_recorder` refuses existing output. Preserve any
failure and partial costs; never silently retry native work. Require ordinary
scope exit plus actual report, sources, pins and artifacts before qualification.
CPU3GiB, one Torch/BLAS thread, CUDA hidden, internal150/worker180/AIRA210 seconds,
600 seconds including queue. Scratch `/home/mark/tmp/human-fly/native-task-recorder-20261107`.
Check both owned AIRA sections, actual time and pause/hold before admission.
No production learner follows automatically from a pass.
