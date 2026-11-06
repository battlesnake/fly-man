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

**Collected:** 1,920,250 accepted teacher rows from 7,927 episodes, with zero
numerical failures and two excluded teacher-interface failures. Collection is
closed after meeting its target; 8,000 was a maximum. A balanced 1.6M-row pack is
complete, nested with the 16k/160k packs and sharing their normalization. These
are expert-state sequences, not current-student DAgger or independent trajectories.

**Trained:** all **27 matched fixed fits are complete**: graph/MLP/GRU ×
16k/160k/1.6M teacher rows × three seeds, each 16,384 updates and 1,967,150 target
frames. Training finished at07:19:52 and GPU compute allocations were released.
The interrupted graph run remains excluded; its one audited fresh replacement
completed from the original initialization. No failed checkpoint was resumed.

All nine larger-data models have finished their500 physical cases each, with no
30-second survivors or numerical invalids. First-seed calm means are
4.41/3.43/1.95s for graph/MLP/GRU; second-seed means5.20/3.34/1.77s. Remaining
CPU reviews and matched teacher baseline continue under bounded supervision.
More expert-state coverage has not solved walking at this fixed training budget.

**First physical comparison complete:** 500 cases each for graph/MLP/GRU at
160k rows, seed 61106111. Zero numerical invalids; **zero 30-second survivors**.
Calm mean failure-free time: 4.02 / 3.55 / 1.91 seconds. Graph and MLP disturbed
survival is similar, around 3 seconds. Many runs fall before the first push.
These remain weak fresh walkers; no recovery, wiring advantage or motor promotion
is established. Other training seeds/data doses are being reviewed in two
bounded, disjoint CPU lanes. All tests remain development comparisons.

The 160k comparison is complete across all three training seeds. Mean calm
survival spans **4.02–5.43 s for the graph**, **3.39–3.88 s for MLP**, and
**1.91–2.18 s for GRU**. This recurrent configuration did not solve the failure.
These descriptive seed ranges do not establish a connectome wiring advantage;
null-graph controls are still needed. A code/data inspection also found that only
0.4% of training windows begin supervised prediction with no past hidden-state
context, while each physical evaluation starts with reset memory. This is a
possible limitation of the tested GRU recipe, not a demonstrated cause of falls.

**View:** the [15 matched full-fall replays](../artifacts/repertoire/common-students-20261106/comparisons/160000-61106111-v2/index.html)
include all-case survival/progress plots, paired uncertainty and recorded mechanics.
All 15 clips passed ordinary/final-frame, camera, playback, force and timeline
checks with a verified software renderer. Selected full-fall images and plots
were inspected. Earlier browser startup failures remain preserved.
Twenty-six complete model reviews cover 13,000 trials, with no 30-second survivors
and no numerical invalids. The final original-dose GRU review continues; all other student physical reviews
are complete. The privileged teacher baseline remains incomplete.
The first seed's paired 16k→160k comparison gives mixed results: graph calm
survival is0.79s shorter; MLP/GRU gain tenths of a second. Other paired seed
contrasts remain pending. The second seed’s graph calm survival instead improves
by 1.48 seconds, with MLP/GRU gaining about 0.36 seconds. Graph COM velocity error
rises slightly despite longer survival. These seed differences preclude a general
data-dose or recovery conclusion.
The [16k first-seed replay comparison](../artifacts/repertoire/common-students-20261106/comparisons/16000-61106111/index.html)
also passes all 15 software-browser/full-fall checks and visual inspection.
The [second-seed 160k comparison](../artifacts/repertoire/common-students-20261106/comparisons/160000-61106112/index.html)
is also visually verified. Its longest selected calm graph run falls at26.92s;
mean calm survival is5.43s, so the long example is not typical or a success.
The second-seed 16k gallery also passes all 15 software-browser and selected
full-fall visual checks. All active jobs have bounded completion reviews. Check the
[current handoff](../ops/next-review-request.md) before launching anything.

The [third-seed 160k gallery](../artifacts/repertoire/common-students-20261106/comparisons/160000-61106113/index.html)
also passed all15 software-browser/full-fall checks and visual inspection. Its
selected14.08-second graph calm fall is longer than the5.28-second mean.

The [first-seed 1.6M gallery](../artifacts/repertoire/common-students-20261106/large-dose/comparisons/1600000-61106111/index.html)
is now visually verified. The [paired larger-data analysis](../artifacts/repertoire/common-students-20261106/large-dose/comparisons/data-dose-61106111/data-dose-differences.png)
finds a small graph survival increase: 0.38 seconds calm and 0.17–0.25 seconds
under disturbances compared with 160k rows. MLP/GRU show no consistent benefit.
These are exploratory pointwise intervals from one training seed, with the same
optimizer exposure. None survive 30 seconds; no recovery or convergence claim.

The [second-seed 1.6M gallery](../artifacts/repertoire/common-students-20261106/large-dose/comparisons/1600000-61106112/index.html)
is also visually verified. Its paired 160k→1.6M comparison finds graph calm survival
−0.22 seconds (95% source-cluster interval −0.99 to +0.54), versus +0.38 seconds
in the first seed. Graph disturbed changes are small and uncertain. MLP shows
no consistent gain; this GRU configuration worsens. The larger expert-state bank
has not solved walking at the fixed training exposure. Student-state aggregation
has not yet been added to this common bank. The third graph seed also completed:
calm survival changes by −0.74 seconds. Across the three seeds, the 10× larger
bank gives no consistent calm gain at this fixed optimizer exposure.

A separate matched 30-second privileged-teacher baseline passed its recorder
qualification and is recording the same 500 cases. A missing summary directory
stopped its first segment after 58 complete cases; an artifact audit preserved
them and the original failure. Its recovered review has now saved 290/500 cases,
including two teacher-interface failures and zero numerical invalids; the next
bounded segment skips all saved cases. This checks teacher capability
on the same body/cases and does not add labels or change student methods.

**Next:** complete the remaining declared 30-second physical comparisons, followed by null controls,
student-state aggregation and larger paired physical evaluation. All main
learned motor commands stay through the graph. The [one-room slice](game-slice.md)
is an explicitly separate integration prototype.

**Evidence:** [selected viewers](run-viewer.md), [raw chronological log](progress.md),
[measured resources](resources.md), [historical predictor comparison](mocap-learning-diagnostics.md).
Past ops/spec files remain at their original paths because reports reference
their hashes. They are historical evidence, not a list of jobs to launch.
