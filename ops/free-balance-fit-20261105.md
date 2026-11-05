# Explicit balance inputs: fixed fresh fit

The previous student-state fit is rejected: 6/8 six-second calm, 3/8 mild-pulse
trials. Matched training controls also expose a disturbance deficit (6/8 calm,
1/8 pushed). Its commands change without consistently stabilizing momentum.
The late-takeover data collection failed admission and is excluded from fitting.

Test one representation change: append sixteen standardized current-state
balance features to the existing 2304 physical/command inputs. The completed
archive aligns 16000 previously qualified training rows and passes twelve
translation/time/load invariance and nonmutation checks. Read
free-balance-archive-20261105.md. This adds explicitly computed functions of the
existing state, not privileged information or an external motor controller.
No actor reference, phase, teacher clock or applied-load signal is introduced.

Fresh 7d09 initialization only. The extra sixteen encoder columns start at zero.
A split matrix product preserves the old 2304-dimensional calculation exactly;
all new signals enter through the same fly graph. Signed wiring remains fixed;
encoder, decoder, neuron gains and biases learn. No pose writes or root help.
Keep the same data, sampler, optimizer and dose as the rejected student-state
fit: exactly 16384 supervised updates, first 2048 original128, then original64 /
qualified noisy32 / qualified calm-student32. Adam3e-5, gradient clipping1, equal
leg/upper weighting, existing action plus excitation loss. No new label collection
or rejected disturbed-data rows. Teacher information is confined to pretraining
labels; later task-only learning must end teacher/reference losses.

Before production, qualify this changed interface on CPU: exact initial actions,
online/archive row alignment at twelve training states, nonmutation, two matched
twenty-decision native prefixes (calm20 and small pushed21, four branches total,
80 decisions), graph-only transmission, and actual 8-to-16 optimizer/RNG restores
in both original and mixed phases. Synthetic placement at2048 is engineering
only. Forty-eight actual updates total, all discarded. Check fixed graph buffers,
learning of new columns, checkpoint reload, changed-data/layout refusal and
full/compiled agreement. No repeated old qualification or development physics.
Then exercise actual zero-update CLI launch/resume and incomplete-review refusal.

Root artifacts/repertoire/free-balance-fit-20261105; qualification
artifacts/verification/free-balance-fit-20261105. Version
free-body-explicit-balance-cpu-v1. Entry scripts.train_free_balance_fit.
Qualification CPU3GiB, runtime/outer/AIRA240/270/300s; launcher CPU2GiB,
outer/AIRA240/270s with child runtime90s. Production CPU2GiB, one Torch/BLAS thread,
learner/runtime/outer/AIRA1500/1560/1590/1620s, noCUDA and no daytime --overnight.
Estimated 45–60 learner minutes based on the previous fit, to be measured.
Launch only after actual qualification and launcher reports plus hashes pass.
Fresh production cannot use engineering, rejected or interrupted weights.
Normal deadlines may continue only this endpoint with exact optimizer/RNG
restoration; signalled/failed runs cannot use normal-deadline handling. No
intermediate selection. Bind each watcher to actual owned host PID/start ticks.

At complete endpoint, scripts.review_free_balance_fit uses the new observation
and split encoder with unchanged gates: calm6s >=6/8 and zero invalids; only then
mild6s >=6/8 and zero invalids; only then calm30s >=6/8 and zero invalids. All
required for admission. Use seeds40–47 as before, save full falls and compare with
saved student-state results without rerunning the baseline. Build/check a physical
viewer and inspect successes/failures. Admission is not robust strong recovery,
transitions or a learned movement repertoire. Preserve retained pins and final
tests. If rejected, keep the result and investigate instead of modifying this run.
