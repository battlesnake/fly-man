# Frozen load-model fitting and event-duration audit

The completed load-supervised predictor is rejected. Action ranking .765 and
33/42 confirmation (78.57%) now pass, but heel medians2.25/1.81/4.32cm fail calm/
pulse accuracy, and load-onset F1.656 fails. Do not resume or initialize another
model from its weights. This is a frozen analysis-only diagnostic.

Re-predict all10317 fitting windows using the completed958716f1… endpoint; no
optimizer, actor call, physics or candidate selection. Report200ms heel/root-
velocity median/p90 for original rows and modified rows by existing amplitude.
For3048 labelled intervention rows report the SAME fixed.5 load-state and40ms
onset metrics. Original missing labels stay masked. Compare with saved opened
native96 modified outcomes and original offline1791 forecasts; do not rerun them.
Parameter tensors and checkpoint hash must be unchanged after inference.

Using saved native load predictions/targets, tabulate observed onsets by their
following loaded duration: exactly one complete20ms sample, two or more complete
samples, or right-censored (still loaded at last sample). Match with the original
chronological40ms rule and explicitly count missing/spurious/left censoring.
Do not smooth labels, retune probability/force thresholds, discard events or
recalculate admission with relaxed definitions. Duration analysis is descriptive,
not proof of simulator jitter, causal failure attribution or geometric touchdown.

Data versus capacity decision: if fitting onset F1>=.9 and fitting modified.05
heel median<=1cm while native errors remain outside gates, broader fitting-state
coverage is a justified next hypothesis (not proven cause). If these fitting
checks fail, inspect representation/optimization before adding more similar data.
Any new experiment requires its own fresh declaration and qualifications.

Save arrays, source/checkpoint/review/spec hashes and two diagnostic plots under
artifacts/dynamics/load-sequence-predictor-20261105/fit-gap. CPU2GiB, one thread,
noCUDA, runtime180/outer210/AIRA240. Existing gates, both motor pins and unopened
final tests remain unchanged. No new model admission or recovery claim.
