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

**Completed collection pilot:** 128 five-second teacher episodes; 32/32 calm,
29/32 wind, 32/32 single-jab and 32/32 paired-jab sequences admitted. Saved-data
checks passed; 31,250 new rows, no numerical failures. Failures/full falls remain
archived. This is expert-state coverage, not trained graph recovery or DAgger.

**Collected:** more than 721,000 accepted teacher rows, with zero numerical or
teacher-interface failures so far. The next collection segment is active.
An audit of the first 332,250 rows found 324,995 distinct input/action pairs and
no conflicting labels for identical inputs. Shared 16k/160k packs are complete.

**Trained:** the first matched graph, MLP and recurrent models on the same 160k
data and 16,384-update budget. Unpaced fitting took 214 / 107 / 142 seconds;
whole-device VRAM peaked at 1.33 GB for the graph run. A sequential GPU batch
continues the fixed 18-run comparison across two doses and three training seeds;
nine endpoints were complete at 03:16.

**Physical evaluation active:** the three models face identical 500-case
comparisons—100 each of calm, wind, lateral jabs, sustained shoves and mixed
pushes. Each trial has a 30-second horizon and records full falls. The recorder
passed native parity, recurrent reset, force/timing and full-fall checks.
The first segments saved 218 / 255 / 325 cases. A graph segment-report directory
error was audited and repaired without repeating trials. The comparisons remain
incomplete; no controller improvement or promotion yet.
Bounded completion reviews are armed for collection, fitting and evaluation.
Check the [current handoff](../ops/next-review-request.md) before launching jobs.

**Next:** complete matched fresh phase-free MLP/GRU/graph fits and the declared
30-second physical comparisons, followed by null controls,
student-state aggregation and larger paired physical evaluation. All main
learned motor commands stay through the graph. The [one-room slice](game-slice.md)
is an explicitly separate integration prototype.

**Evidence:** [selected viewers](run-viewer.md), [raw chronological log](progress.md),
[measured resources](resources.md), [historical predictor comparison](mocap-learning-diagnostics.md).
Past ops/spec files remain at their original paths because reports reference
their hashes. They are historical evidence, not a list of jobs to launch.
