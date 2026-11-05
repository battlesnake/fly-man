# Scheduling-only continuation after zero-work admission expiry

At23:39 the actual-runtime watcher check hit its600s AIRA admission limit.
The owned request exited before any runtime or training-watch-check directory
existed. Original console and failure receipt remain unchanged; verification is
artifacts/dynamics/transition-sequence-predictor-20261105/watch-check-admission-failure.json.
This is not an optimizer/model failure. The actual48-iteration qualification,
zero-update CLI resume/refusal and all67 sealed core sources remain qualified.

Use scripts.start_transition_sequence_predictor_admission. This is a new copy
of the sealed launcher with only three textual substitutions: admission600→1800s,
engineering segment training-watch-check→training-watch-check-admission, and
engineering scope/console suffix watch-check→watch-check-admission. Compare the
complete source to that exact transform and save hashes before launch. Never
edit or replace original files or the earlier failure record. The fresh retry
runs zero updates; no failed/engineering weights can seed production.

Only queue waiting changes. Same2GiB CPU reservation/cap, one Torch/BLAS thread,
zero-check runtime90/outer120/AIRA150s, production900/960/990/1020s bounds,
learner/reviewer/normal-deadline continuation and all acceptance gates stay fixed.
No CUDA, new data, model, optimizer, threshold or learning-source change. The
new launcher uses its own hash for production's engineering-receipt check.
Outer launcher timeout1920s covers admission1800s plus watcher verification.

Before fresh production, require the new actual zero-update runtime exit0 and
watcher verification service success, plus unchanged67-source qualification,
data/audit and retained-pin hashes. Then use the SAME new launcher for production
with automatic actual-runtime review. Explicitly record this operational source
and its receipt in addition to the existing learning qualification. Do not rerun
method qualification or CLI checks. Preserve both retained pins and final tests.

A lightweight same-thread alarm may monitor this bounded engineering launcher,
including queue wait, and review success/failure/exit. It must use exact host
PID/startticks, cancel on a new pause, and not launch compute itself. Check BOTH
AIRA scopes and queued requests before any action. No duplicate continuation or
sub-agent. CPU daytime/overnight authorization remains; no GPU capacity is added.
