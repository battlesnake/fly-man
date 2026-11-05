# Separate force-cued teacher-correction fit

Declared before fitting this branch. The separately declared 131,072-decision PPO pilot
keeps its original endpoint and settings. This is an independent test of useful
teacher supervision through the same qualified force-cued sensory interface,
initialized from its zero extension of retained 300k, never from a failed actor.

The previous supervised balance-input fit improved initial tiny-force survival
but changed calm trajectories. The new causal gate removes that specific failure
mechanism by construction. Broaden supervision beyond its two fitting starts by
combining already qualified early teacher takeovers with the earlier qualified
teacher impulse recordings. Do not collect development labels or promote a
checkpoint because its label loss falls.

Use all nine qualified early-correction episodes, preserving their recorded
correction-window masks. Fit starts 640/641; reserve 643 for label reporting.
Also use all ten qualified, non-calm pure-teacher impulse episodes: fit starts
440/441; reserve 442/443 for label reporting. For pure-teacher data select actual
pre-action times from 1.3 through 3.4 s. Reconstruct each entire causal load trace
from actual recorded external wrenches and valid physical intervals before
cropping. Keep only positive-cue rows. The 35 features must match aligned native
pre-action measurements; never substitute scheduled force or a future recovery
label in the input. Qualification uses future outcomes only to select training
demonstrations. Preserve original datasets, split membership and hashes.

Require both sources in fitting and validation, at least four fitting starts,
and at least 400 positive-cue fitting rows. Check the stored original feature
block where available, teacher-query provenance and exact independent muscle
group consistency. Before fitting, save a curated archive and row-level source
indices. Validation episodes are for reporting only, never checkpoint selection.

CPU fit: only 35,840 balance-encoder weights, Adam 1e-5, gradient norm cap 1,
seed 2914, exactly **4,096 updates**. Each update samples sixteen rows from each
source with equal probability within that source. Minimize independent-command
MSE plus sigmoid-excitation MSE, with the same formula used by the previous
supervised fit. Original weights remain bit-identical. Report/checkpoint every
512 updates; original 300k imitation updates remain separate provenance.

Before the endpoint, run a 20-update smoke with finite gradients, nonzero new
weight changes, all original tensors fixed, and exact checkpoint reload on
positive-cue observations. Verify zero-cue actions against original 300k across
batch layouts and the complete original calm archive. Bound CPU jobs and verify
zero GPU use. If continuation is needed, prove exact same-device optimizer/RNG
restoration before resuming; preserve the incomplete segment.

Evaluate only update 4,096. Use the unchanged native twelve-trial screen plus
the separately predeclared force-cue admission and strong-recovery criteria in
[the impact pilot](impact-recovery-20261102.md). Expand to all fifty comparisons
only if admitted. Keep both legacy and force-cued verdicts. No final-test seeds,
intermediate selection, automatic promotion or strong-recovery claims without
physical evidence. A fit that fails these gates is preserved and rejected.
