# Current status — 6 November 2026

**Working:** pinned muscle-body simulation and teacher, a verified connectome
motor path, full-body actuation, physical push instrumentation, recordings and
Three.js viewers. The retained legacy recovery candidate has some successful
back-shove recoveries; strong lateral recovery is unsolved.

**Not solved:** robust phase-free locomotion under disturbances, movement
repertoire, command-conditioned turning/running, closed-loop vision/navigation,
swatter responses and gestures. The recent phase-free student and explicit-balance
fit each pass 6/8 short calm and 3/8 mild-push tests; both remain rejected under
their declared screens. No anatomical wiring advantage has been shown.

**Direction change:** stop the learned-dynamics predictor series. Its improvements
have not improved a motor controller. The final residual method was engineering-
qualified but never production-trained. Preserve all results; do not resume its
stale alarms. See [review and revised experiments](design-review-20261106.md).

**Completed:** saved-trial uncertainty/survival summaries and the current-body
serial/four-thread teacher benchmark: 104.44 versus 83.72 decisions/s, exact
trajectory parity, 8/8 short teacher cases per schedule. Four threads were slower.
Source-only Git baseline: `3416189`; artifacts and environments remain ignored.

**Also completed:** four separate worker processes reached 227.31 decisions/s
(2.18× serial), exact parity on eight cases, peak 5.82 GiB. The benchmark and its
watcher have exited; no training/GPU job is running. A same-thread review is queued
for the next collection/training milestone.
The1.6M-row bank and MLP/GRU/null-graph training are not launched yet. Check
[current handoff](../ops/next-review-request.md) before starting jobs.

**Next:** use the measured four-process collection backend; collect a larger diverse
teacher/student-state bank; compare phase-free MLP, GRU and graph fairly; run
paired 100+ case physical evaluations and native recovery-data search. Keep learned
motor commands through the fly graph in the main research track. The separate
[one-room slice](game-slice.md) makes game integration risks visible.

**Evidence:** [selected viewers](run-viewer.md), [raw chronological log](progress.md),
[measured resources](resources.md), [historical predictor comparison](mocap-learning-diagnostics.md).
Past ops/spec files remain at their original paths because reports reference
their hashes. They are historical evidence, not a list of jobs to launch.
