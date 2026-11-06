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

**Collected:** more than 1.71 million accepted teacher rows; zero numerical
failures and two teacher-interface failures, excluded from fitting. The current
four-process collection continuation is active toward the larger bank. This is teacher-state
coverage, not student-state DAgger. Shared 16k/160k packs are complete.

**Trained:** all 18 matched fresh fits are COMPLETE: graph/MLP/GRU × 16k/160k rows
× three seeds, each 16,384 updates and 1,967,150 target-frame exposures. GPU work
finished normally at 03:51; peak monitored whole-device VRAM was 1.33 GB, unpaced.
Qualified sources and both retained checkpoint hashes are unchanged.

**First physical comparison complete:** 500 cases each for graph/MLP/GRU at
160k rows, seed 61106111. Zero numerical invalids; **zero 30-second survivors**.
Calm mean failure-free time: 4.02 / 3.55 / 1.91 seconds. Graph and MLP disturbed
survival is similar, around 3 seconds. Many runs fall before the first push.
These remain weak fresh walkers; no recovery, wiring advantage or motor promotion
is established. Other training seeds/data doses are being reviewed in two
bounded, disjoint CPU lanes. All tests remain development comparisons.

**View:** the [15 matched full-fall replays](../artifacts/repertoire/common-students-20261106/comparisons/160000-61106111-v2/index.html)
include all-case survival/progress plots, paired uncertainty and recorded mechanics.
All 15 clips passed ordinary/final-frame, camera, playback, force and timeline
checks with a verified software renderer. Selected full-fall images and plots
were inspected. Earlier browser startup failures remain preserved.
The two disjoint CPU review continuations and collection have active or queued
bounded jobs; check the handoff for actual ownership. All have
bounded service lifetimes and completion reviews. Larger-dose packing has five
passing selection/file tests and exact old-dose selection checks; the balanced 1.6M
data are now available and packing is queued.
Seven complete model reviews now cover 3,500 trials, with no 30-second survivors.
The first seed's paired 16k→160k comparison gives mixed results: graph calm
survival is 0.79 s shorter; MLP/GRU gain tenths of a second. Other seeds remain
pending; this does not establish a general data-dose effect or recovery.
The [16k first-seed replay comparison](../artifacts/repertoire/common-students-20261106/comparisons/16000-61106111/index.html)
also passes all 15 software-browser/full-fall checks and visual inspection.
The separate nine-fit 1.6M extension has verified routing but awaits completion of its balanced
data pack; no additional fit has launched.
All remaining jobs have bounded completion reviews. Check the
[current handoff](../ops/next-review-request.md) before launching anything.

**Next:** complete the remaining declared 30-second physical comparisons, followed by null controls,
student-state aggregation and larger paired physical evaluation. All main
learned motor commands stay through the graph. The [one-room slice](game-slice.md)
is an explicitly separate integration prototype.

**Evidence:** [selected viewers](run-viewer.md), [raw chronological log](progress.md),
[measured resources](resources.md), [historical predictor comparison](mocap-learning-diagnostics.md).
Past ops/spec files remain at their original paths because reports reference
their hashes. They are historical evidence, not a list of jobs to launch.
