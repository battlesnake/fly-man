# Supervised balance-input correction, fixed endpoint

**Completed and rejected, 2 November 02:22:** the fixed 4,096-update endpoint
preserves every old gait state tensor but loses calm survival (5/6→4/6). Tiny
sequence survival improves (4/6→5/6), with stability-through-horizon 1/6→4/6.
The calm gate fails; do not expand evaluation, resume the failed endpoint or
choose an intermediate checkpoint. Retained 300k remains selected. CPU optimizer
resume/reload and complete physical force/measurement checks passed; no new
final-test starts were used. See progress and the saved physical report.

The two completed learning branches separate two limitations: brief balance-input
PPO did not improve physical walking, while supervised correction changed the old
gait interface and lost wider recovery performance. Test their remaining distinct
combination: fit teacher correction labels through the already verified new
35-input projection, while freezing every old gait parameter. This is a bounded
hypothesis, not a reason to resume either rejected endpoint.

Initialize the zero-converted retained 300k checkpoint (SHA256
`2b04b5d6ae095c88a0375b4275bbd766b04ad108611333c2197241cc611fe444`).
Use the same qualified correction windows already collected: fitting starts
640/641, held-out reporting start 643, with all 3,636 recorded inputs retained.
Do not collect new development labels or infer labels from unsuccessful falls.
Preserve initializer actions using the verified 4,006-row balance-aware training
archive. Native conversion/recorder parity is already complete; do not repeat it.

Only the 35,840 balance-encoder weights are trainable. Every command must still
pass through the fixed fly graph and frozen grouped muscle readout. Fit equal
independent-command MSE plus transformed-excitation MSE on 16 correction rows per
update, with 10 times the same loss on 32 randomly sampled initializer-anchor
rows. Adam 1e-5, norm clipping 1, seed 914, **4,096 updates**, reports/checkpoints
every 512. The old 300k update count is provenance, not part of this fit's count.
This changes optimizer supervision, not the architecture or measured features.

Before GPU fitting, run 20 CPU updates and verify finite gradients, exact frozen
state preservation, checkpoint reload/action parity and the original data split,
hashes, observation version and independent command grouping. The smoke is not
a selectable candidate. Use the existing allocator and aggregate/time guard;
night mode is unpaced. Resume only a matching trainer/optimizer state if needed.
If monitoring fails, preserve results and do not relax the guard.

The CPU 20-update prerequisite passed. The GPU attempt saved update 512, then
stopped on a 3-second telemetry timeout with last observed whole-device usage
below 0.76 GB. Continue this same optimizer/RNG state on CPU after an actual
10+10 versus uninterrupted-20 CPU identity test. Preserve the original GPU
checkpoint/log. The declared endpoint and gates remain unchanged; mixed CPU/GPU
arithmetic is not claimed identical to an uninterrupted GPU fit.

Evaluate only the declared 4,096-update endpoint with the unchanged twelve-trial
calm/tiny screen. If it passes, run all fifty expanded development trials and
their full force/physical-measurement checks. Retain 300k unless all declared
physical gates pass; no intermediate selection, final-test starts, or changed
acceptance thresholds. Label-error improvement and small action drift are not
physical recovery. If this also fails, prioritize broader training diversity and
validated throughput/phase experiments over another small fit on these examples.
